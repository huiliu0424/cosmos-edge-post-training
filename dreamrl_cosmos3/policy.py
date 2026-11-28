# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Current Cosmos3 action-policy bridge used by RLinf."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import pathlib
import sys
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from functools import wraps
from importlib import resources
from types import ModuleType
from typing import Any, Iterator, Literal

import torch

from dreamrl_cosmos3.critic import pool_clean_vision_features
from torch import nn

from dreamrl_cosmos3.action_codec import cosmos_action_to_libero
from dreamrl_cosmos3.constants import (
    LIBERO_SPATIAL_TASK4_INSTRUCTION,
    libero_descriptions_from_language_ids,
    libero_language_ids,
    validate_libero_descriptions,
)
from dreamrl_cosmos3.flow_sde import (
    flow_ode_step,
    flow_sde_mean_std,
    gaussian_log_prob,
    wam_g2_flow_schedule,
)

_TRAINABLE_PARAMETER_MARKERS = (
    "moe_gen",
    "time_embedder",
    "vae2llm",
    "llm2vae",
    "action2llm",
    "llm2action",
    "action_modality_embed",
    "k_norm_und_for_gen",
)
_ACTION_POLICY_EXPERIMENTS = {
    "nano": "action_policy_libero_nano",
    "edge": "action_policy_libero_edge_inference",
}
_CAMERA_LAYOUT_DESCRIPTION = (
    "The left half shows the third-person view; the right half shows the "
    "wrist-mounted camera."
)
_TRAIN_RNG_IDENTITY_FIELDS = (
    "task_id",
    "init_state_id",
    "chunk_index",
    "trajectory_slot",
    "episode_index",
)
_EVAL_RNG_IDENTITY_FIELDS = (
    "task_id",
    "init_state_id",
    "chunk_index",
)
_TASK4_NOISE08_BIT_REPRO_TRAINING_SEED = 7477753405335566924
_DETERMINISTIC_ATTENTION_BACKWARD_ENV = (
    "DREAMRL_COSMOS3_DETERMINISTIC_ATTENTION_BACKWARD"
)
_DETERMINISTIC_VAE_ENCODE_ENV = "DREAMRL_COSMOS3_DETERMINISTIC_VAE_ENCODE"
_TASK4_NOISE08_BIT_REPRO_SHA256_BY_SLOT = {
    0: "77d7867d1c1b02e467e4e72255ba3d152f94a21324c1b9bb09c8ebd804141c06",
    8: "c4ef4550cfe969c439ace11b75c133fbf650095fb487054736829c7a89b0917e",
    16: "b9e22cdf89d6e5bc8b3f0dfe7639a9052e1a713b1821bcec964b0501178fa649",
    24: "0b14f9ca3500a676acabe9a6425131cda2a6d6f3f93e4acb2830d5109d69c677",
    32: "02efdeb914b52d17991b57270d2904433530ad5343d059a8f4686ab7585193d7",
    40: "676df8bcc50bdc536ce4a2664f53ce11d2fcb74fbf7f33dcb440bd41c26c07ea",
    48: "0c2540f435e8b3c879c9b2d0693fbbfd6268d97865d8bdc441b667b552be838f",
    56: "ccca2bb1bc2e441c87cfe660c962c95677861d2f6f02c6fb431eda387e9aeaf8",
}


def _install_deterministic_attention_backward() -> bool:
    """Use one deterministic Cosmos attention mode in rollout and replay."""
    value = os.getenv(_DETERMINISTIC_ATTENTION_BACKWARD_ENV, "")
    if value not in {"", "0", "1"}:
        raise ValueError(
            f"{_DETERMINISTIC_ATTENTION_BACKWARD_ENV} must be unset, 0, or 1"
        )
    if value != "1":
        return False

    attention_module = importlib.import_module(
        "cosmos_framework.model.generator.mot.attention"
    )
    current = getattr(attention_module, "attention", None)
    if not callable(current):
        raise RuntimeError("Cosmos3 attention frontend is not callable")
    if bool(
        getattr(
            current,
            "_dreamrl_deterministic_attention_backward",
            False,
        )
    ):
        return True

    @wraps(current)
    def deterministic_attention(*args: Any, **kwargs: Any) -> Any:
        kwargs["deterministic"] = True
        return current(*args, **kwargs)

    deterministic_attention._dreamrl_deterministic_attention_backward = True
    attention_module.attention = deterministic_attention
    return True


def _binary_env_gate(name: str) -> bool:
    value = os.getenv(name, "")
    if value not in {"", "0", "1"}:
        raise ValueError(f"{name} must be unset, 0, or 1")
    return value == "1"


@contextmanager
def _deterministic_vae_encode(enabled: bool) -> Iterator[None]:
    """Select deterministic cuDNN kernels only while encoding vision latents."""
    if not enabled:
        yield
        return

    original_benchmark = bool(torch.backends.cudnn.benchmark)
    original_deterministic = bool(torch.backends.cudnn.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        yield
    finally:
        torch.backends.cudnn.benchmark = original_benchmark
        torch.backends.cudnn.deterministic = original_deterministic


def _derive_trajectory_sample_seed(
    base_seed: int,
    *,
    mode: Literal["train", "eval"],
    task_id: int,
    init_state_id: int,
    chunk_index: int,
    trajectory_slot: int | None = None,
    episode_index: int | None = None,
    replica_id: int | None = None,
) -> int:
    """Match DreamRL's stateless per-trajectory action RNG identity."""

    if mode not in {"train", "eval"}:
        raise ValueError(f"unsupported trajectory RNG mode: {mode!r}")
    required = (base_seed, task_id, init_state_id, chunk_index)
    if any(type(value) is not int or value < 0 for value in required):
        raise ValueError("trajectory RNG identity values must be nonnegative integers")
    fields = ["n2-joint-action-v1", mode, *map(str, required)]
    if mode == "train":
        if (
            type(trajectory_slot) is not int
            or trajectory_slot < 0
            or type(episode_index) is not int
            or episode_index < 0
        ):
            raise ValueError(
                "training trajectory RNG requires nonnegative trajectory and episode IDs"
            )
        fields.extend((str(trajectory_slot), str(episode_index)))
    elif replica_id is not None:
        if type(replica_id) is not int or replica_id < 0:
            raise ValueError("evaluation trajectory RNG replica ID must be nonnegative")
        fields.append(str(replica_id))
    payload = ":".join(fields).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _derive_rng_substream_seed(sample_seed: int, stream: str) -> int:
    payload = f"cosmos3-trajectory-rng-v1:{sample_seed}:{stream}".encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _cosmos_framework_seed(sample_seed: int) -> int:
    """Adapt a DreamRL int63 identity to Cosmos3's NumPy RandomState boundary."""

    if type(sample_seed) is not int or sample_seed < 0:
        raise ValueError("Cosmos3 framework seed source must be a nonnegative integer")
    return sample_seed & ((1 << 32) - 1)


@contextmanager
def _checkpoint_credential_path(checkpoint_path: str) -> Iterator[str | None]:
    if not checkpoint_path.startswith("s3://"):
        yield None
        return

    env_names = {
        "aws_access_key_id": "AWS_ACCESS_KEY_ID",
        "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
        "endpoint_url": "AWS_ENDPOINT_URL",
        "region_name": "AWS_DEFAULT_REGION",
    }
    missing = [env_name for env_name in env_names.values() if not os.getenv(env_name)]
    if missing:
        raise RuntimeError(
            f"Cosmos3 S3 checkpoint credentials are missing: {sorted(missing)}"
        )
    credentials = {
        key: os.environ[env_name] for key, env_name in env_names.items()
    }
    descriptor, raw_path = tempfile.mkstemp(
        prefix="cosmos3-s3-credentials-",
        suffix=".json",
    )
    path = pathlib.Path(raw_path)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(credentials, output, sort_keys=True)
            output.write("\n")
        yield str(path)
    finally:
        path.unlink(missing_ok=True)


def _format_json_prompt(
    prompt: str,
    *,
    video: torch.Tensor,
    image_size: torch.Tensor,
    fps: int,
    action_chunk_size: int,
    max_action_dim: int,
) -> str:
    """Apply the current LIBERO SFT recipe's prompt formatter exactly."""

    from cosmos_framework.data.generator.action.json_formatter import (
        ActionPromptJsonFormatter,
    )

    data = {
        "ai_caption": prompt,
        "viewpoint": "concat_view",
        "additional_view_description": _CAMERA_LAYOUT_DESCRIPTION,
        "video": video,
        "image_size": image_size,
        "conditioning_fps": torch.tensor(fps, dtype=torch.long),
        "mode": "policy",
        "action": torch.zeros((action_chunk_size, max_action_dim), dtype=torch.float32),
        "idle_frames": torch.tensor(0, dtype=torch.long),
    }
    formatted = ActionPromptJsonFormatter(caption_key="ai_caption")(data)["ai_caption"]
    if not isinstance(formatted, dict):
        raise TypeError("Cosmos3 LIBERO JSON formatter did not return a dictionary")
    return json.dumps(formatted)


def _format_plain_prompt(
    prompt: str,
    *,
    video_length: int,
    fps: int,
    height: int,
    width: int,
) -> str:
    """Apply the native iter-1000 evaluation prompt formatter exactly."""

    caption = prompt.rstrip()
    separator = " " if caption.endswith(".") else ". "
    return (
        f"{caption}{separator}The video is {video_length / fps:.1f} seconds "
        f"long and is of {fps} FPS. This video is of {height}x{width} resolution."
    )


class Cosmos3ActionPolicy(nn.Module):
    """Thin action and PPO adapter around the current ``OmniMoTModel``."""

    _no_split_modules = ["MoTDecoderLayer"]
    _no_split_names: list[str] = []

    def __init__(
        self,
        model: nn.Module,
        *,
        task_prompt: str = LIBERO_SPATIAL_TASK4_INSTRUCTION,
        action_chunk_size: int = 16,
        raw_action_dim: int = 10,
        max_action_dim: int = 64,
        image_size: int = 256,
        fps: int = 20,
        eval_num_steps: int = 30,
        eval_seed: int = 42,
        eval_sampler: Literal[
            "canonical", "deterministic_flow", "train_aligned"
        ] = "canonical",
        train_num_steps: int = 4,
        stochastic_denoise_steps: int = 3,
        flow_shift: float = 5.0,
        noise_level: float = 0.5,
        denoise_step_order: Sequence[int] = (2, 1, 0),
        format_prompt_as_json: bool = True,
        action_normalization: str | None = "quantile_rot",
        binarize_gripper: bool = False,
        stateless_trajectory_rng: bool = False,
        trajectory_rng_diagnostic: bool = False,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if action_chunk_size != 16 or raw_action_dim != 10 or max_action_dim != 64:
            raise ValueError(
                "the current LIBERO recipe requires action shape [16, 10] padded to 64"
            )
        if image_size != 256 or fps != 20:
            raise ValueError(
                "the current LIBERO recipe requires 256px observations at 20 FPS"
            )
        if train_num_steps not in (4, 20):
            raise ValueError(
                "Cosmos3 G2 train_num_steps must be 4 or canonical 20"
            )
        if stochastic_denoise_steps != 3:
            raise ValueError(
                "DreamRL G2 requires exactly three stochastic transitions"
            )
        if (
            isinstance(eval_num_steps, bool)
            or not isinstance(eval_num_steps, int)
            or eval_num_steps <= 0
        ):
            raise ValueError("Cosmos3 eval_num_steps must be a positive integer")
        if eval_sampler not in {
            "canonical",
            "deterministic_flow",
            "train_aligned",
        }:
            raise ValueError(
                "eval_sampler must be 'canonical' or 'deterministic_flow'"
            )
        if eval_sampler == "train_aligned":
            # Keep old configs readable while making the transition-noise-free
            # contract explicit in manifests and diagnostics.
            eval_sampler = "deterministic_flow"
        if flow_shift != 5.0:
            raise ValueError("the Spatial protocol requires flow_shift=5")
        if (
            isinstance(noise_level, bool)
            or not isinstance(noise_level, (int, float))
            or not math.isfinite(float(noise_level))
            or float(noise_level) <= 0
        ):
            raise ValueError("noise_level must be a finite positive number")
        noise_level = float(noise_level)
        if tuple(denoise_step_order) != (2, 1, 0):
            raise ValueError("DreamRL PPO requires denoise_step_order=(2, 1, 0)")
        if isinstance(eval_seed, bool) or not isinstance(eval_seed, int) or eval_seed < 0:
            raise ValueError("Cosmos3 eval_seed must be a nonnegative integer")
        if not isinstance(format_prompt_as_json, bool):
            raise TypeError("format_prompt_as_json must be a boolean")
        if action_normalization not in (None, "quantile_rot"):
            raise ValueError(
                "action_normalization must be None or 'quantile_rot'"
            )
        if not isinstance(binarize_gripper, bool):
            raise TypeError("binarize_gripper must be a boolean")
        if not isinstance(stateless_trajectory_rng, bool):
            raise TypeError("stateless_trajectory_rng must be a boolean")
        if eval_sampler == "deterministic_flow":
            if eval_num_steps != train_num_steps:
                raise ValueError(
                    "deterministic flow evaluation requires identical eval and "
                    "train steps"
                )
            if not stateless_trajectory_rng:
                raise ValueError(
                    "deterministic flow evaluation requires "
                    "stateless_trajectory_rng"
                )
        if not isinstance(trajectory_rng_diagnostic, bool):
            raise TypeError("trajectory_rng_diagnostic must be a boolean")
        if trajectory_rng_diagnostic and not stateless_trajectory_rng:
            raise ValueError(
                "trajectory_rng_diagnostic requires stateless_trajectory_rng"
            )
        validate_libero_descriptions([task_prompt])

        self.model = model
        self.task_prompt = task_prompt
        self.action_chunk_size = action_chunk_size
        self.raw_action_dim = raw_action_dim
        self.max_action_dim = max_action_dim
        self.image_size = image_size
        self.fps = fps
        self.eval_num_steps = eval_num_steps
        self.eval_seed = eval_seed
        self.eval_sampler = eval_sampler
        self.train_num_steps = train_num_steps
        self.stochastic_denoise_steps = stochastic_denoise_steps
        self.flow_shift = flow_shift
        self.noise_level = noise_level
        self.denoise_step_order = tuple(denoise_step_order)
        self.format_prompt_as_json = format_prompt_as_json
        self.action_normalization = action_normalization
        self.binarize_gripper = binarize_gripper
        self.stateless_trajectory_rng = stateless_trajectory_rng
        self.trajectory_rng_diagnostic = trajectory_rng_diagnostic
        self.deterministic_attention_backward = (
            _install_deterministic_attention_backward()
        )
        self.deterministic_vae_encode = _binary_env_gate(
            _DETERMINISTIC_VAE_ENCODE_ENV
        )
        self.seed = seed
        self._evaluation_seed = eval_seed
        self._training_seed: int | None = None
        self._training_generator: torch.Generator | None = None
        self._training_generator_device: torch.device | None = None
        self._stateless_training_generators: dict[str, list[torch.Generator]] = {}
        self._trajectory_rng_diagnostic_emitted = False
        self._gradient_checkpointing_enabled = False
        self.global_step = 0
        self.register_buffer("_action_q01", torch.empty(0), persistent=False)
        self.register_buffer("_action_q99", torch.empty(0), persistent=False)

        self._configure_trainable_parameters()
        self._disable_dropout()

    def _action_quantiles(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._action_q01.numel() == 0:
            stats_file = resources.files(
                "cosmos_framework.data.generator.action"
            ).joinpath("normalizer_stats/libero_native_frame_wise_relative_rot6d.json")
            payload = json.loads(stats_file.read_text(encoding="utf-8"))["global_raw"]
            device = self._model_device()
            self._action_q01 = torch.tensor(
                payload["q01"], dtype=torch.float32, device=device
            )
            self._action_q99 = torch.tensor(
                payload["q99"], dtype=torch.float32, device=device
            )
        return self._action_q01, self._action_q99

    def _to_libero_action(self, model_action: torch.Tensor) -> torch.Tensor:
        q01: torch.Tensor | None = None
        q99: torch.Tensor | None = None
        if self.action_normalization == "quantile_rot":
            q01, q99 = self._action_quantiles()
        return cosmos_action_to_libero(
            model_action,
            q01=q01,
            q99=q99,
            action_normalization=self.action_normalization,
            binarize_gripper=self.binarize_gripper,
        )

    def _configure_trainable_parameters(self) -> None:
        trainable = []
        for name, parameter in self.model.named_parameters():
            selected = any(marker in name for marker in _TRAINABLE_PARAMETER_MARKERS)
            parameter.requires_grad_(selected)
            if selected:
                trainable.append(name)
        if not trainable:
            raise RuntimeError(
                "Cosmos3 checkpoint exposed no generation/action parameters"
            )
        self.trainable_parameter_names = tuple(trainable)

    def _disable_dropout(self) -> None:
        dropout_types = (
            nn.Dropout,
            nn.Dropout1d,
            nn.Dropout2d,
            nn.Dropout3d,
            nn.AlphaDropout,
        )
        for module in self.model.modules():
            if isinstance(module, dropout_types):
                module.p = 0.0

    def train(self, mode: bool = True) -> Cosmos3ActionPolicy:
        super().train(mode)
        self.model.eval()
        return self

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        """Enable Cosmos3's native selective activation checkpointing."""

        options = dict(gradient_checkpointing_kwargs or {})
        if set(options) - {"use_reentrant"}:
            raise ValueError(
                "Cosmos3 gradient checkpointing only accepts use_reentrant"
            )
        if "use_reentrant" in options and options["use_reentrant"] is not False:
            raise ValueError("Cosmos3 activation checkpointing is non-reentrant")
        if self._gradient_checkpointing_enabled:
            return

        config = getattr(self.model, "config", None)
        activation_config = getattr(config, "activation_checkpointing", None)
        network = getattr(self.model, "net", None)
        language_model = getattr(network, "language_model", None)
        if activation_config is None or language_model is None:
            raise RuntimeError(
                "Cosmos3 model does not expose its activation-checkpointing contract"
            )
        if activation_config.mode != "none":
            raise RuntimeError(
                "Cosmos3 inference loader must return with checkpointing disabled"
            )

        from cosmos_framework.model.generator.mot.parallelize_unified_mot import (
            apply_ac,
        )

        activation_config.mode = "selective"
        apply_ac(language_model, activation_config)
        self._gradient_checkpointing_enabled = True

    def set_global_step(self, global_step: int) -> None:
        self.global_step = int(global_step)

    def set_training_seed(self, seed: int) -> None:
        """Reset the stochastic DreamRL rollout stream."""

        seed = int(seed)
        if seed < 0:
            raise ValueError("Cosmos3 training seed must be nonnegative")
        self._training_seed = seed
        self._training_generator = None
        self._training_generator_device = None

    def set_evaluation_seed(self, seed: int) -> None:
        """Reset only the stochastic evaluation stream."""

        seed = int(seed)
        if seed < 0:
            raise ValueError("Cosmos3 evaluation seed must be nonnegative")
        self._evaluation_seed = seed

    def _get_training_generator(self, device: torch.device) -> torch.Generator | None:
        if self._training_seed is None:
            return None
        device = torch.device(device)
        if (
            self._training_generator is None
            or self._training_generator_device != device
        ):
            self._training_generator = torch.Generator(device=device)
            self._training_generator.manual_seed(self._training_seed)
            self._training_generator_device = device
        return self._training_generator

    @staticmethod
    def _rng_identity_values(
        rng_identity: Mapping[str, torch.Tensor],
        key: str,
        batch_size: int,
    ) -> list[int]:
        value = rng_identity.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"stateless trajectory RNG requires tensor {key!r}")
        flat = value.detach().cpu().reshape(-1)
        if flat.numel() != batch_size:
            raise ValueError(
                f"stateless trajectory RNG field {key!r} has "
                f"{flat.numel()} values for batch {batch_size}"
            )
        values = flat.tolist()
        if any(type(item) is not int or item < 0 for item in values):
            raise ValueError(
                f"stateless trajectory RNG field {key!r} must be nonnegative int64"
            )
        return values

    def _trajectory_sample_seeds(
        self,
        rng_identity: Mapping[str, torch.Tensor] | None,
        *,
        mode: Literal["train", "eval"],
        batch_size: int,
    ) -> list[int]:
        if rng_identity is None:
            raise ValueError(f"stateless trajectory RNG requires {mode} identity")
        base_seed = self._training_seed if mode == "train" else self._evaluation_seed
        if base_seed is None:
            raise RuntimeError(f"stateless trajectory RNG requires a {mode} seed")
        fields = (
            _TRAIN_RNG_IDENTITY_FIELDS if mode == "train" else _EVAL_RNG_IDENTITY_FIELDS
        )
        values = {
            field: self._rng_identity_values(rng_identity, field, batch_size)
            for field in fields
        }
        replica_ids = (
            self._rng_identity_values(rng_identity, "replica_id", batch_size)
            if mode == "eval" and "replica_id" in rng_identity
            else [None] * batch_size
        )
        trajectory_slots = (
            values["trajectory_slot"] if mode == "train" else [None] * batch_size
        )
        episode_indices = (
            values["episode_index"] if mode == "train" else [None] * batch_size
        )
        return [
            _derive_trajectory_sample_seed(
                int(base_seed),
                mode=mode,
                task_id=task_id,
                init_state_id=init_state_id,
                chunk_index=chunk_index,
                trajectory_slot=trajectory_slot,
                episode_index=episode_index,
                replica_id=replica_id,
            )
            for (
                task_id,
                init_state_id,
                chunk_index,
                trajectory_slot,
                episode_index,
                replica_id,
            ) in zip(
                values["task_id"],
                values["init_state_id"],
                values["chunk_index"],
                trajectory_slots,
                episode_indices,
                replica_ids,
                strict=True,
            )
        ]

    def _stateless_transition_noise(
        self,
        sample_seeds: Sequence[int],
        *,
        draw_count: int,
        sample_shape: torch.Size,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        device = torch.device(device)
        device_key = str(device)
        if device.type == "cuda" and device.index is None:
            device_key = f"cuda:{torch.cuda.current_device()}"
        generators = self._stateless_training_generators.setdefault(device_key, [])
        while len(generators) < len(sample_seeds):
            generators.append(torch.Generator(device=device_key))
        samples = []
        active_generators = generators[: len(sample_seeds)]
        for generator, sample_seed in zip(
            active_generators, sample_seeds, strict=True
        ):
            generator.manual_seed(_derive_rng_substream_seed(sample_seed, "sde"))
            samples.append(
                torch.randn(
                    (draw_count, *sample_shape),
                    dtype=dtype,
                    device=device,
                    generator=generator,
                )
            )
        return torch.stack(samples, dim=0)

    @staticmethod
    def _sample_tensor_sha256(value: torch.Tensor) -> list[str]:
        samples = value.detach().float().cpu().contiguous()
        return [
            hashlib.sha256(sample.numpy().tobytes()).hexdigest()
            for sample in samples
        ]

    @classmethod
    def _bit_stage_manifest(
        cls,
        stages: Mapping[str, torch.Tensor],
    ) -> dict[str, dict[str, Any]]:
        manifest = {}
        for name, value in stages.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Cosmos3 bit diagnostic stage names must be nonempty")
            if not isinstance(value, torch.Tensor) or value.ndim < 1:
                raise TypeError(
                    f"Cosmos3 bit diagnostic stage {name!r} must be a batched tensor"
                )
            manifest[name] = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "sha256": cls._sample_tensor_sha256(value),
            }
        return manifest

    @staticmethod
    def _runtime_determinism_manifest(device: torch.device) -> dict[str, Any]:
        cuda_backend = getattr(torch.backends, "cuda", None)
        matmul_backend = getattr(cuda_backend, "matmul", None)
        return {
            "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
            "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
            "cuda_matmul_allow_tf32": (
                bool(matmul_backend.allow_tf32)
                if matmul_backend is not None
                else None
            ),
            "deterministic_algorithms": (
                torch.are_deterministic_algorithms_enabled()
            ),
            "deterministic_algorithms_warn_only": (
                torch.is_deterministic_algorithms_warn_only_enabled()
            ),
            "device": str(device),
            "device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
        }

    def _bit_repro_gate(
        self,
        *,
        bit_stage_manifest: Mapping[str, Any],
        identities: Sequence[Mapping[str, int]],
        sample_seeds: Sequence[int],
    ) -> dict[str, Any]:
        contract = {
            "bit_stage_manifest": bit_stage_manifest,
            "identities": identities,
            "noise_level": self.noise_level,
            "sample_seeds": list(sample_seeds),
            "training_seed": self._training_seed,
        }
        encoded = json.dumps(
            contract,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode()
        observed = hashlib.sha256(encoded).hexdigest()
        required = (
            self._training_seed == _TASK4_NOISE08_BIT_REPRO_TRAINING_SEED
            and self.noise_level == 0.8
            and len(identities) == 8
            and not self.deterministic_vae_encode
        )
        slot_start = (
            identities[0].get("trajectory_slot") if identities else None
        )
        expected = (
            _TASK4_NOISE08_BIT_REPRO_SHA256_BY_SLOT.get(slot_start)
            if required
            else None
        )
        return {
            "accepted": observed == expected if required else None,
            "expected_sha256": expected,
            "observed_sha256": observed,
            "required": required,
            "slot_start": slot_start,
        }

    @staticmethod
    def _sample_diversity_metrics(
        value: torch.Tensor, *, prefix: str
    ) -> dict[str, float]:
        samples = value.detach().float().cpu().reshape(value.shape[0], -1)
        centered = samples - samples.mean(dim=0, keepdim=True)
        batch_rms_std = centered.square().mean().sqrt()
        pairwise_l2 = torch.pdist(samples)
        if pairwise_l2.numel() == 0:
            pairwise_l2 = torch.zeros(1)
        pairwise_rms = pairwise_l2 / math.sqrt(samples.shape[1])
        return {
            f"{prefix}_batch_rms_std": float(batch_rms_std),
            f"{prefix}_pairwise_l2_max": float(pairwise_l2.max()),
            f"{prefix}_pairwise_l2_mean": float(pairwise_l2.mean()),
            f"{prefix}_pairwise_l2_min": float(pairwise_l2.min()),
            f"{prefix}_pairwise_rms_mean": float(pairwise_rms.mean()),
        }

    def _emit_trajectory_rng_diagnostic(
        self,
        *,
        sample_seeds: Sequence[int],
        rng_identity: Mapping[str, torch.Tensor],
        initial_action: torch.Tensor,
        env_action: torch.Tensor,
        bit_stages: Mapping[str, torch.Tensor],
    ) -> None:
        if self._trajectory_rng_diagnostic_emitted:
            return
        batch_size = len(sample_seeds)
        identity_values = {
            field: self._rng_identity_values(rng_identity, field, batch_size)
            for field in _TRAIN_RNG_IDENTITY_FIELDS
        }
        identities = [
            {field: identity_values[field][index] for field in identity_values}
            for index in range(batch_size)
        ]
        initial_hashes = self._sample_tensor_sha256(initial_action)
        action_hashes = self._sample_tensor_sha256(env_action)
        if len(set(sample_seeds)) != batch_size:
            raise RuntimeError("Cosmos3 trajectory RNG produced duplicate sample seeds")
        if len(set(initial_hashes)) != batch_size:
            raise RuntimeError(
                "Cosmos3 trajectory RNG produced duplicate initial action hashes"
            )
        bit_stage_manifest = self._bit_stage_manifest(bit_stages)
        bit_repro_gate = self._bit_repro_gate(
            bit_stage_manifest=bit_stage_manifest,
            identities=identities,
            sample_seeds=sample_seeds,
        )
        payload = {
            "event": "cosmos3_trajectory_rng_diagnostic",
            "process_id": os.getpid(),
            "training_seed": self._training_seed,
            "noise_level": self.noise_level,
            "sample_count": batch_size,
            "sample_seeds": list(sample_seeds),
            "identities": identities,
            "initial_action_sha256": initial_hashes,
            "action_sha256": action_hashes,
            "unique_initial_action_sha256": len(set(initial_hashes)),
            "unique_action_sha256": len(set(action_hashes)),
            "bit_repro_gate": bit_repro_gate,
            "bit_stage_manifest": bit_stage_manifest,
            "deterministic_attention_backward": (
                self.deterministic_attention_backward
            ),
            "deterministic_vae_encode": self.deterministic_vae_encode,
            "runtime_determinism": self._runtime_determinism_manifest(
                env_action.device
            ),
            **self._sample_diversity_metrics(
                initial_action, prefix="initial_action"
            ),
            **self._sample_diversity_metrics(env_action, prefix="env_action"),
        }
        print(
            json.dumps(payload, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
        if bit_repro_gate["required"] and not bit_repro_gate["accepted"]:
            raise RuntimeError(
                "Cosmos3 pre-update bit reproduction gate failed: "
                f"{bit_repro_gate}"
            )
        self._trajectory_rng_diagnostic_emitted = True

    def stochastic_denoise_step_count(self) -> int:
        return self.stochastic_denoise_steps

    def _model_device(self) -> torch.device:
        tensor_kwargs = getattr(self.model, "tensor_kwargs", None)
        if isinstance(tensor_kwargs, Mapping) and "device" in tensor_kwargs:
            return torch.device(tensor_kwargs["device"])
        return next(self.model.parameters()).device

    @staticmethod
    def _validate_images(images: torch.Tensor, name: str, image_size: int) -> None:
        if not isinstance(images, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if images.ndim != 4 or tuple(images.shape[1:]) != (image_size, image_size, 3):
            raise ValueError(
                f"{name} must have shape [B,{image_size},{image_size},3], got {tuple(images.shape)}"
            )
        if images.dtype != torch.uint8:
            raise ValueError(f"{name} must be uint8, got {images.dtype}")

    def _build_batch(
        self,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        task_descriptions: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        from cosmos_framework.data.generator.action.action_processing import (
            ActionProcessingRecord,
            make_batched_action_processing_fields,
        )
        from cosmos_framework.data.generator.action.domain_utils import get_domain_id
        from cosmos_framework.data.generator.action.transforms import (
            build_sequence_plan_from_mode,
            find_closest_target_size,
            reflection_pad_to_target,
        )
        from cosmos_framework.utils.generator.data_utils import (
            get_vision_data_resolution,
        )

        self._validate_images(main_images, "main_images", self.image_size)
        self._validate_images(wrist_images, "wrist_images", self.image_size)
        if main_images.shape[0] != wrist_images.shape[0]:
            raise ValueError(
                "main_images and wrist_images must have the same batch size"
            )
        batch_size = int(main_images.shape[0])
        descriptions = (
            [self.task_prompt] * batch_size
            if task_descriptions is None
            else list(task_descriptions)
        )
        if len(descriptions) != batch_size:
            raise ValueError("task_descriptions must have one entry per observation")
        validate_libero_descriptions(descriptions)

        concat = torch.cat((main_images, wrist_images), dim=2)
        raw_video = (
            concat.permute(0, 3, 1, 2)
            .unsqueeze(2)
            .repeat(1, 1, self.action_chunk_size + 1, 1, 1)
        )
        raw_height, raw_width = raw_video.shape[-2:]
        resolution = get_vision_data_resolution((raw_height, raw_width))
        target_width, target_height = find_closest_target_size(
            raw_height, raw_width, resolution
        )
        videos = []
        image_sizes = []
        for sample in raw_video:
            prepared = {"video": sample}
            reflection_pad_to_target(
                prepared,
                ["video"],
                True,
                target_width,
                target_height,
            )
            videos.append(prepared["video"])
            image_sizes.append(prepared["image_size"])
        video = torch.stack(videos)
        image_sizes = torch.stack(image_sizes).to(self._model_device())
        if self.format_prompt_as_json:
            prompts = [
                _format_json_prompt(
                    description,
                    video=video[index],
                    image_size=image_sizes[index],
                    fps=self.fps,
                    action_chunk_size=self.action_chunk_size,
                    max_action_dim=self.max_action_dim,
                )
                for index, description in enumerate(descriptions)
            ]
        else:
            prompts = [
                _format_plain_prompt(
                    description,
                    video_length=self.action_chunk_size + 1,
                    fps=self.fps,
                    height=int(raw_height),
                    width=int(raw_width),
                )
                for description in descriptions
            ]
        action = torch.zeros(
            (self.action_chunk_size, self.max_action_dim), dtype=torch.float32
        )
        record = ActionProcessingRecord(
            raw_action_dim=self.raw_action_dim,
            action_normalizer=None,
        )
        input_video_key = getattr(self.model, "input_video_key", None)
        if input_video_key is None:
            input_video_key = self.model.config.input_video_key

        return {
            input_video_key: [[sample] for sample in video],
            **make_batched_action_processing_fields(record, batch_size=batch_size),
            "action": [[action] for _ in range(batch_size)],
            "mode": ["policy"] * batch_size,
            "ai_caption": prompts,
            "prompt": prompts,
            "conditioning_fps": [
                torch.tensor(self.fps, dtype=torch.long) for _ in range(batch_size)
            ],
            "image_size": image_sizes,
            "domain_id": [
                torch.tensor(get_domain_id("libero"), dtype=torch.long)
                for _ in range(batch_size)
            ],
            "sequence_plan": [
                build_sequence_plan_from_mode(
                    mode="policy",
                    video_length=self.action_chunk_size + 1,
                    action_length=self.action_chunk_size,
                    has_text=True,
                )
                for _ in range(batch_size)
            ],
        }

    def _prepare(
        self,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        task_descriptions: Sequence[str] | None = None,
        *,
        sample_seeds: Sequence[int] | None = None,
    ) -> tuple[dict[str, Any], tuple[Any, ...]]:
        batch = self._build_batch(main_images, wrist_images, task_descriptions)
        batch_size = int(main_images.shape[0])
        seeds = [self.seed] * batch_size if sample_seeds is None else list(sample_seeds)
        if len(seeds) != batch_size or any(
            type(value) is not int or value < 0 for value in seeds
        ):
            raise ValueError(
                "Cosmos3 preparation requires one nonnegative seed per sample"
            )
        framework_seeds = [_cosmos_framework_seed(value) for value in seeds]
        with torch.no_grad(), _deterministic_vae_encode(
            self.deterministic_vae_encode
        ):
            prepared = self.model._prepare_inference_data(
                batch,
                framework_seeds,
                has_negative_prompt=False,
            )
        return batch, prepared

    def _schedule(self, device: torch.device) -> torch.Tensor:
        return wam_g2_flow_schedule(
            num_steps=self.train_num_steps,
            device=device,
        )

    def _native_flow_grid(
        self,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return WAM G2's native first-order flow grid without UniPC.

        WAM G2 uses the linear noise-fraction grid ``1, 3/4, 1/2, 1/4, 0``
        for four action steps. Cosmos receives the corresponding
        ``sigma * 1000`` integer model timesteps, while the sampler advances
        only with the copied first-order WAM transition.
        """
        sampler_config = getattr(getattr(self.model, "sampler", None), "cfg", None)
        if sampler_config is None:
            raise RuntimeError("Cosmos3 model does not expose its native flow config")
        num_train_timesteps = getattr(
            sampler_config, "num_train_timesteps", None
        )
        base_shift = getattr(sampler_config, "shift", None)
        use_dynamic_shifting = getattr(
            sampler_config, "use_dynamic_shifting", None
        )
        if (
            num_train_timesteps != 1000
            or base_shift != 1
            or use_dynamic_shifting is not False
        ):
            raise RuntimeError(
                "Cosmos3 G2 requires native flow config "
                "num_train_timesteps=1000, shift=1, use_dynamic_shifting=false"
            )
        schedule = self._schedule(device).float()
        native_timesteps = (schedule[:-1] * float(num_train_timesteps)).to(
            device=device,
            dtype=torch.int64,
        )
        if native_timesteps.numel() != self.train_num_steps:
            raise RuntimeError("Cosmos3 native flow grid has an unexpected length")
        return schedule, native_timesteps

    def _action_block(
        self,
        flat_values: list[torch.Tensor],
        gen_data_clean: Any,
    ) -> tuple[torch.Tensor, int]:
        if gen_data_clean.x0_tokens_action is None:
            raise RuntimeError(
                "Cosmos3 inference preparation produced no action tokens"
            )
        expected_shape = (self.action_chunk_size, self.max_action_dim)
        if any(
            tuple(value.shape) != expected_shape
            for value in gen_data_clean.x0_tokens_action
        ):
            shapes = [tuple(value.shape) for value in gen_data_clean.x0_tokens_action]
            raise ValueError(f"unexpected Cosmos3 action token shapes: {shapes}")
        action_numel = self.action_chunk_size * self.max_action_dim
        lengths = {int(value.numel()) for value in flat_values}
        if len(lengths) != 1:
            raise ValueError("Cosmos3 PPO requires a fixed joint latent width")
        joint_numel = lengths.pop()
        if joint_numel <= action_numel:
            raise ValueError("joint latent does not contain vision and action blocks")
        offset = joint_numel - action_numel
        action_values = torch.stack(
            [value[offset:].reshape(expected_shape) for value in flat_values], dim=0
        )
        return action_values, offset

    def _replace_action_block(
        self,
        flat_values: list[torch.Tensor],
        action_values: torch.Tensor,
        *,
        offset: int,
    ) -> list[torch.Tensor]:
        expected_shape = (
            len(flat_values),
            self.action_chunk_size,
            self.max_action_dim,
        )
        if tuple(action_values.shape) != expected_shape:
            raise ValueError(
                "cached Cosmos3 action chain has invalid shape "
                f"{tuple(action_values.shape)}; expected {expected_shape}"
            )
        replaced = []
        for latent, action in zip(flat_values, action_values, strict=True):
            value = latent.clone()
            value[offset:] = action.reshape(-1).to(value.dtype)
            replaced.append(value)
        return replaced

    def _velocity(
        self,
        latents: list[torch.Tensor],
        native_timesteps: torch.Tensor,
        *,
        sequence_plans: Any,
        gen_data_clean: Any,
        cond_tokens: Any,
    ) -> list[torch.Tensor]:
        return self.model._get_velocity(
            net=self.model.net,
            noise_x=latents,
            timestep=native_timesteps.reshape(-1, 1).to(torch.int64),
            text_tokens=cond_tokens,
            sequence_plans=sequence_plans,
            gen_data_clean=gen_data_clean,
            skip_text_tokens=False,
        )

    def _sample_native_flow_sde(
        self,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        descriptions: Sequence[str],
        *,
        sample_seeds: Sequence[int] | None,
        retain_rollout: bool,
        deterministic_transitions: bool,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run the WAM G2 first-order action flow-SDE on padded 64D actions.

        The model and joint vision latent are advanced with one native Euler
        flow step.  For each nonterminal action transition we then construct the
        WAM G2 drift-corrected Gaussian directly from the *current* 64D action
        latent and action velocity, sample all 64 coordinates, and replace the
        complete padded action block.  Only after that sampling is complete do
        we trim to the 10 policy coordinates for PPO and action decoding.

        Formal evaluation follows the same native grid and fixed-seed initial
        diffusion latent, but takes the deterministic transition mean and never
        draws transition noise.  ``noise_level`` remains the validated training
        value and is not mutated to express deterministic evaluation.
        """
        batch_size = int(main_images.shape[0])
        _, prepared = self._prepare(
            main_images,
            wrist_images,
            descriptions,
            sample_seeds=sample_seeds,
        )
        (
            sequence_plans,
            gen_data_clean,
            cond_tokens,
            _uncond_tokens,
            initial_noise,
            _condition_reference,
            _condition_mask,
        ) = prepared
        if len(initial_noise) != batch_size:
            raise RuntimeError("Cosmos3 prepared batch size changed unexpectedly")
        latent_dtypes = {value.dtype for value in initial_noise}
        if len(latent_dtypes) != 1:
            raise RuntimeError("Cosmos3 prepared batch has mixed latent dtypes")
        if not initial_noise[0].is_floating_point():
            raise RuntimeError("Cosmos3 prepared latents must be floating point")
        device = initial_noise[0].device
        critic_features = (
            pool_clean_vision_features(
                gen_data_clean,
                expected_batch_size=batch_size,
            )
            if retain_rollout
            else None
        )
        schedule, native_timesteps = self._native_flow_grid(device=device)
        latents = [value.float().clone() for value in initial_noise]
        action_chain: list[torch.Tensor] = []
        joint_latent_chain: list[torch.Tensor] = []
        flow_velocity_chain: list[torch.Tensor] = []
        transition_logprobs: list[torch.Tensor] = []
        transition_noise = None

        for step in range(self.train_num_steps):
            action_t, action_offset = self._action_block(latents, gen_data_clean)
            if retain_rollout:
                action_chain.append(action_t.clone())
                if step < self.stochastic_denoise_step_count():
                    joint_latent_chain.append(torch.stack(latents).clone())
            timestep = native_timesteps[step].expand(batch_size)
            velocity = [
                value.float()
                for value in self._velocity(
                    latents,
                    timestep,
                    sequence_plans=sequence_plans,
                    gen_data_clean=gen_data_clean,
                    cond_tokens=cond_tokens,
                )
            ]
            if retain_rollout and step < self.stochastic_denoise_step_count():
                flow_velocity_chain.append(torch.stack(velocity).clone())
            next_latents = list(
                flow_ode_step(
                    torch.stack(latents),
                    torch.stack(velocity),
                    schedule[step],
                    schedule[step + 1],
                ).unbind()
            )
            if step < self.stochastic_denoise_step_count():
                action_velocity, _ = self._action_block(
                    velocity,
                    gen_data_clean,
                )
                if deterministic_transitions:
                    # WAM G2's independent eval branch sets the transition SDE
                    # coefficient to zero. This removes both the random draw
                    # and its drift correction, leaving the native first-order
                    # ODE mean. The validated training noise remains 0.5.
                    sampled, _ = self._action_block(
                        next_latents,
                        gen_data_clean,
                    )
                else:
                    mean, std = flow_sde_mean_std(
                        action_t,
                        # WAM/N2 predicts clean-noise; Cosmos predicts
                        # noise-clean (its native scheduler reconstructs clean
                        # as ``sample - sigma * model_output``).
                        -action_velocity,
                        schedule[step],
                        schedule[step + 1],
                        noise_level=self.noise_level,
                    )
                    if sample_seeds is not None:
                        if transition_noise is None:
                            transition_noise = self._stateless_transition_noise(
                                sample_seeds,
                                draw_count=self.stochastic_denoise_step_count(),
                                sample_shape=mean.shape[1:],
                                device=mean.device,
                                dtype=mean.dtype,
                            )
                        noise = transition_noise[:, step]
                    else:
                        noise = torch.randn(
                            mean.shape,
                            dtype=mean.dtype,
                            device=mean.device,
                            generator=self._get_training_generator(mean.device),
                        )
                    sampled = mean + std * noise
                if retain_rollout:
                    if deterministic_transitions:
                        # Retained deterministic rollouts are diagnostic-only.
                        # Compute the training distribution solely to preserve
                        # the rollout tensor contract; formal eval retains none.
                        mean, std = flow_sde_mean_std(
                            action_t,
                            -action_velocity,
                            schedule[step],
                            schedule[step + 1],
                            noise_level=self.noise_level,
                        )
                    transition_logprobs.append(
                        gaussian_log_prob(
                            sampled[..., : self.raw_action_dim],
                            mean[..., : self.raw_action_dim],
                            std,
                        ).float()
                    )
                next_latents = self._replace_action_block(
                    next_latents,
                    sampled,
                    offset=action_offset,
                )
            latents = next_latents

        final_action, _ = self._action_block(latents, gen_data_clean)
        if final_action.shape[-1] != self.max_action_dim:
            raise RuntimeError("Cosmos3 flow sampler lost its padded 64D action")
        # Match WAM G2: pad -> sample full latent -> trim policy coordinates.
        model_action = final_action[..., : self.raw_action_dim]
        env_action = self._to_libero_action(model_action)
        if not retain_rollout:
            return env_action, None

        action_chain.append(final_action.clone())
        if len(action_chain) != self.train_num_steps + 1 or len(
            transition_logprobs
        ) != self.stochastic_denoise_step_count() or len(
            joint_latent_chain
        ) != self.stochastic_denoise_step_count() or len(
            flow_velocity_chain
        ) != self.stochastic_denoise_step_count():
            raise RuntimeError(
                "Cosmos3 rollout did not retain its complete action chain"
            )
        if critic_features is None:
            raise RuntimeError("Cosmos3 critic features are missing from a retained rollout")
        return env_action, {
            "prev_logprobs": torch.stack(transition_logprobs, dim=1),
            "critic_features": critic_features,
            "joint_latent_chain": torch.stack(joint_latent_chain, dim=1),
            "flow_velocity_chain": torch.stack(flow_velocity_chain, dim=1),
            "action_chain": torch.stack(action_chain, dim=1),
            "denoise_inds": torch.zeros(
                (batch_size, 1), dtype=torch.long, device=device
            ),
            "language_cache_ids": torch.tensor(
                libero_language_ids(descriptions),
                dtype=torch.int64,
                device=env_action.device,
            ),
        }

    @torch.no_grad()
    def predict_eval(
        self,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        task_descriptions: Sequence[str] | None = None,
        *,
        rng_identity: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = int(main_images.shape[0])
        seeds = (
            self._trajectory_sample_seeds(
                rng_identity,
                mode="eval",
                batch_size=batch_size,
            )
            if self.stateless_trajectory_rng
            else [self._evaluation_seed] * batch_size
        )
        if self.eval_sampler == "deterministic_flow":
            descriptions = (
                [self.task_prompt] * batch_size
                if task_descriptions is None
                else list(task_descriptions)
            )
            actions, rollout = self._sample_native_flow_sde(
                main_images,
                wrist_images,
                descriptions,
                sample_seeds=seeds,
                retain_rollout=False,
                deterministic_transitions=True,
            )
            if rollout is not None:
                raise RuntimeError("Cosmos3 evaluation retained training tensors")
            return actions

        batch = self._build_batch(main_images, wrist_images, task_descriptions)
        framework_seeds = [_cosmos_framework_seed(value) for value in seeds]
        samples = self.model.generate_samples_from_batch(
            batch,
            guidance=1.0,
            seed=framework_seeds,
            num_steps=self.eval_num_steps,
            shift=self.flow_shift,
            has_negative_prompt=False,
        )
        model_actions = torch.stack(
            [sample.float().squeeze(0) for sample in samples["action"]], dim=0
        )
        if tuple(model_actions.shape[1:]) != (
            self.action_chunk_size,
            self.raw_action_dim,
        ):
            raise ValueError(
                f"unexpected generated action shape {tuple(model_actions.shape)}"
            )
        return self._to_libero_action(model_actions)

    @torch.no_grad()
    def predict_train(
        self,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        task_descriptions: Sequence[str] | None = None,
        *,
        rng_identity: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = int(main_images.shape[0])
        descriptions = (
            [self.task_prompt] * batch_size
            if task_descriptions is None
            else list(task_descriptions)
        )
        sample_seeds = (
            self._trajectory_sample_seeds(
                rng_identity,
                mode="train",
                batch_size=batch_size,
            )
            if self.stateless_trajectory_rng
            else None
        )
        env_action, rollout = self._sample_native_flow_sde(
            main_images,
            wrist_images,
            descriptions,
            sample_seeds=sample_seeds,
            retain_rollout=True,
            deterministic_transitions=False,
        )
        if rollout is None:
            raise RuntimeError("Cosmos3 training did not retain replay tensors")
        if self.trajectory_rng_diagnostic:
            if sample_seeds is None or rng_identity is None:
                raise RuntimeError(
                    "Cosmos3 trajectory RNG diagnostic requires stateless identity"
                )
            bit_stages = {
                "main_images": main_images,
                "wrist_images": wrist_images,
                "initial_joint_latent": rollout["joint_latent_chain"][:, 0],
                "initial_action": rollout["action_chain"][:, 0],
                "final_model_action": rollout["action_chain"][:, -1],
                "env_action": env_action,
            }
            for step in range(self.stochastic_denoise_step_count()):
                bit_stages[f"velocity_step_{step}"] = rollout[
                    "flow_velocity_chain"
                ][:, step]
                bit_stages[f"action_chain_step_{step + 1}"] = rollout[
                    "action_chain"
                ][:, step + 1]
            self._emit_trajectory_rng_diagnostic(
                sample_seeds=sample_seeds,
                rng_identity=rng_identity,
                initial_action=rollout["action_chain"][:, 0],
                env_action=env_action,
                bit_stages=bit_stages,
            )
        return env_action, rollout

    def replay(
        self,
        *,
        main_images: torch.Tensor,
        wrist_images: torch.Tensor,
        joint_latent_chain: torch.Tensor,
        flow_velocity_chain: torch.Tensor,
        action_chain: torch.Tensor,
        denoise_inds: torch.Tensor,
        language_cache_ids: torch.Tensor,
        selected_denoise_step: int | torch.Tensor,
        replay_prefix_mode: str = "detached",
    ) -> torch.Tensor:
        batch_size = int(joint_latent_chain.shape[0])
        if (
            not isinstance(language_cache_ids, torch.Tensor)
            or language_cache_ids.dtype != torch.int64
            or language_cache_ids.shape != (batch_size,)
        ):
            raise ValueError("language_cache_ids must have shape [B] and dtype int64")
        task_descriptions = libero_descriptions_from_language_ids(
            language_cache_ids.detach().cpu().tolist()
        )
        _, prepared = self._prepare(
            main_images,
            wrist_images,
            task_descriptions,
        )
        (
            sequence_plans,
            gen_data_clean,
            cond_tokens,
            _uncond_tokens,
            _initial_noise,
            _condition_reference,
            _condition_mask,
        ) = prepared
        if denoise_inds.shape != (batch_size, 1):
            raise ValueError(
                f"denoise_inds must have shape [B,1], got {tuple(denoise_inds.shape)}"
            )
        if torch.any(denoise_inds != 0):
            raise ValueError("joint Cosmos3 rollout denoise_inds must be zero")
        steps = torch.as_tensor(
            selected_denoise_step,
            device=joint_latent_chain.device,
            dtype=torch.long,
        ).reshape(-1)
        if steps.numel() == 1:
            steps = steps.expand(batch_size)
        elif steps.numel() != batch_size:
            raise ValueError(
                "selected_denoise_step must be scalar or contain one value per sample"
            )
        if torch.any(steps < 0) or torch.any(
            steps >= self.stochastic_denoise_step_count()
        ):
            raise ValueError(
                "selected_denoise_step contains a deterministic or out-of-range step"
            )
        if replay_prefix_mode not in {"full", "detached"}:
            raise ValueError(
                "replay_prefix_mode must be either 'full' or 'detached'"
            )
        expected_action_chain_shape = (
            batch_size,
            self.train_num_steps + 1,
            self.action_chunk_size,
            self.max_action_dim,
        )
        if tuple(action_chain.shape) != expected_action_chain_shape:
            raise ValueError(
                "action_chain has invalid shape "
                f"{tuple(action_chain.shape)}; expected {expected_action_chain_shape}"
            )
        stochastic_step_count = self.stochastic_denoise_step_count()
        if (
            joint_latent_chain.ndim != 3
            or joint_latent_chain.shape[:2]
            != (batch_size, stochastic_step_count)
        ):
            raise ValueError(
                "joint_latent_chain must have shape [B,K,N] for all stochastic steps"
            )
        if flow_velocity_chain.shape != joint_latent_chain.shape:
            raise ValueError(
                "flow_velocity_chain must match joint_latent_chain shape"
            )

        schedule, native_timesteps = self._native_flow_grid(
            device=joint_latent_chain.device
        )
        selected_logprobs = torch.zeros(
            (
                batch_size,
                self.action_chunk_size,
                self.raw_action_dim,
            ),
            device=joint_latent_chain.device,
            dtype=torch.float32,
        )
        max_selected_step = int(steps.max().item())
        if replay_prefix_mode == "detached":
            # WAM G2 routes one randomly/stratifiably selected denoise step per
            # sample and evaluates the resulting mixed-timestep batch in one
            # actor call.  The cached prefix is detached; no earlier transition
            # is recomputed for this first-order PPO ratio.
            rows = torch.arange(batch_size, device=joint_latent_chain.device)
            selected_joint = joint_latent_chain[rows, steps].detach()
            latents = list(selected_joint.unbind())
            velocity = [
                value.float()
                for value in self._velocity(
                    latents,
                    native_timesteps[steps],
                    sequence_plans=sequence_plans,
                    gen_data_clean=gen_data_clean,
                    cond_tokens=cond_tokens,
                )
            ]
            action_t, _ = self._action_block(latents, gen_data_clean)
            action_velocity, _ = self._action_block(velocity, gen_data_clean)
            mean, std = flow_sde_mean_std(
                action_t,
                -action_velocity,
                schedule[steps],
                schedule[steps + 1],
                noise_level=self.noise_level,
            )
            selected_action = action_chain[rows, steps + 1]
            return gaussian_log_prob(
                selected_action[..., : self.raw_action_dim],
                mean[..., : self.raw_action_dim],
                std,
            ).float()

        # All 64 padded action coordinates are sampled and therefore form the
        # fixed replay prefix.  PPO observes only the first 10 coordinates.
        latents = [
            value.detach() for value in joint_latent_chain[:, 0].unbind()
        ]
        for step in range(max_selected_step + 1):
            selected = steps == step
            timestep = native_timesteps[step].expand(batch_size)
            velocity = [
                value.float()
                for value in self._velocity(
                    latents,
                    timestep,
                    sequence_plans=sequence_plans,
                    gen_data_clean=gen_data_clean,
                    cond_tokens=cond_tokens,
                )
            ]
            action_t, action_offset = self._action_block(
                latents,
                gen_data_clean,
            )
            action_velocity, _ = self._action_block(
                velocity,
                gen_data_clean,
            )
            mean, std = flow_sde_mean_std(
                action_t,
                -action_velocity,
                schedule[step],
                schedule[step + 1],
                noise_level=self.noise_level,
            )
            behavior_action = action_chain[:, step + 1].detach()
            replay_logprobs = gaussian_log_prob(
                behavior_action[..., : self.raw_action_dim],
                mean[..., : self.raw_action_dim],
                std,
            ).float()
            selected_logprobs = torch.where(
                selected[:, None, None],
                replay_logprobs,
                selected_logprobs,
            )
            if step == max_selected_step:
                continue
            next_latents = list(
                flow_ode_step(
                    torch.stack(latents),
                    torch.stack(velocity),
                    schedule[step],
                    schedule[step + 1],
                ).unbind()
            )
            prefix_continues = (steps > step)[:, None, None]
            next_action, _ = self._action_block(next_latents, gen_data_clean)
            replay_action = torch.where(
                prefix_continues,
                behavior_action.to(next_action.dtype),
                next_action,
            )
            latents = self._replace_action_block(
                next_latents,
                replay_action,
                offset=action_offset,
            )
        return selected_logprobs


def load_cosmos3_action_policy(
    checkpoint_path: str,
    *,
    vae_path: str,
    tokenizer_path: str,
    model_variant: str = "nano",
    task_prompt: str = LIBERO_SPATIAL_TASK4_INSTRUCTION,
    seed: int = 0,
    policy_options: Mapping[str, Any] | None = None,
) -> Cosmos3ActionPolicy:
    """Load a current Cosmos3 LIBERO DCP with its regular inference weights."""

    if not checkpoint_path:
        raise ValueError("checkpoint_path is required")
    if not vae_path:
        raise ValueError("vae_path is required")
    if not tokenizer_path:
        raise ValueError("tokenizer_path is required")
    if model_variant not in _ACTION_POLICY_EXPERIMENTS:
        raise ValueError(
            f"model_variant must be one of {sorted(_ACTION_POLICY_EXPERIMENTS)}"
        )
    from dreamrl_cosmos3.torch_hf_storage_compat import (
        install_torch_hf_storage_compat,
    )

    install_torch_hf_storage_compat()
    os.environ.setdefault("LIBERO_ROOT", "/tmp/cosmos3-libero-config-unused")
    os.environ["COSMOS3_PROCESSOR_PATH"] = tokenizer_path

    if not hasattr(pathlib, "__path__") and "pathlib._local" not in sys.modules:
        # Python 3.13 DCP metadata names PosixPath from pathlib._local.
        pathlib_local = ModuleType("pathlib._local")
        pathlib_local.PosixPath = pathlib.PosixPath
        sys.modules["pathlib._local"] = pathlib_local

    from cosmos_framework.utils.generator.model_loader import load_model_from_checkpoint

    edge_reasoner_config = None
    if model_variant == "edge":
        import cosmos_framework

        framework_file = getattr(cosmos_framework, "__file__", None)
        if not framework_file:
            raise RuntimeError("cosmos_framework package path is unavailable")
        edge_reasoner_config = (
            pathlib.Path(framework_file).resolve().parent
            / "model/generator/reasoner/nemotron_3_dense_vl/configs"
            / "Nemotron-2B-Dense-VL.json"
        ).resolve(strict=True)
        if not edge_reasoner_config.is_file():
            raise FileNotFoundError(
                f"Cosmos3-Edge reasoner config is not a file: "
                f"{edge_reasoner_config}"
            )

    experiment_opts = [f"model.config.tokenizer.vae_path={vae_path}"]
    if model_variant == "nano":
        experiment_opts.append(
            f"model.config.vlm_config.tokenizer.pretrained_model_name={tokenizer_path}"
        )
    else:
        experiment_opts.append(
            "model.config.vlm_config.model_instance.config.base_config.json_file="
            f"{edge_reasoner_config}"
        )

    options = dict(policy_options or {})
    weight_source = options.pop("weight_source", "regular")
    if weight_source != "regular":
        raise ValueError("Cosmos3 RL initialization requires weight_source='regular'")

    with _checkpoint_credential_path(checkpoint_path) as credential_path:
        model, _config = load_model_from_checkpoint(
            experiment_name=_ACTION_POLICY_EXPERIMENTS[model_variant],
            config_file=(
                "dreamrl_cosmos3/inference_config.py"
                if model_variant == "edge"
                else "cosmos_framework/configs/base/config.py"
            ),
            checkpoint_path=checkpoint_path,
            credential_path=credential_path,
            load_ema_to_reg=False,
            parallelism_config={
                "enable_inference_mode": True,
                "data_parallel_shard_degree": 1,
                "context_parallel_shard_degree": 1,
                "cfg_parallel_shard_degree": 1,
            },
            compile_config={"enabled": False},
            seed=seed,
            experiment_opts=experiment_opts,
            use_cache_checkpoint=False,
        )
    return Cosmos3ActionPolicy(
        model,
        task_prompt=task_prompt,
        seed=seed,
        **options,
    )
