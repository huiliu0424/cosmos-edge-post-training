# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Flow-matching RL action head for the GR00T-N2 (``GrootN2``) world model.

This is the N2 analogue of
``rlinf/models/embodiment/gr00t/gr00t_n1d6/gr00t_action_model.py``'s
``FlowMatchingActionHeadForRLActionPrediction``. It exposes the same
flow-SDE log-prob machinery and an RL-100-compatible CPS transition kernel
(per-denoise-step Gaussian ``(mu, sigma)``, chain caching, joint log-prob), but
drives the denoise loop through the stateless N2 hooks instead of an in-tree
action head:

- ``model.encode_action_conditioning(inputs)`` -> ``{vl_embeds, state_embeds, cond}``
- ``model.action_velocity(x_t, t, cond)`` -> per-step velocity ``v = x0_clean - noise``
- ``model.action_flow_sigmas(num_steps)`` -> the action scheduler's NATIVE per-step
  sigma grid (``sigma = 1 - t`` on the action ``t``-grid). The flow-SDE noise std
  schedule is derived from this hook (see ``_sde_sigma_grid``) so the RL rollout
  denoises on N2's native grid and the rollout-vs-eval distribution shift is minimal.

The value head pools ``vl_embeds`` (mean over tokens) and concatenates the
flattened ``state_embeds``, then runs the shared
``rlinf.models.embodiment.modules.value_head.ValueHead``.

Correctness gate: log-probs accumulated during rollout (``get_rl_action``,
``prev_logprobs``) must equal log-probs recomputed during training replay
(``replay``, ``logprobs``) at the same denoise indices. This holds because both
passes share the same deterministic sigma grid, the same deterministic velocity
(``action_velocity`` is grad-enabled but stateless/deterministic given its
inputs), and replay re-reads the SAME cached ``chains`` instead of re-sampling
the SDE noise.
"""

import hashlib
import logging
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal, Optional

import torch
from groot.core.training.models.n2.model import GrootN2
from torch import nn
from transformers import AutoConfig

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.models.embodiment.modules.value_head import ValueHead
from rlinf.models.embodiment.n2._constants import (
    YAM_DOJO_ABSOLUTE_ACTION_KEYS,
    YAM_DOJO_EMBODIMENT_TAG,
)
from rlinf.models.embodiment.n2.language_cache import N2LanguageCache
from rlinf.utils.n2_eval_protocol import (
    assert_canonical_groot_imports,
    assert_language_cache_manifest,
    load_n2_parity_manifest,
    reverify_n2_parity_artifacts,
    verify_checkpoint_files,
)
from rlinf.utils.n2_logprob_contract import n2_stochastic_denoise_step_count

logger = logging.getLogger(__name__)

#: Max number of times to re-run the SDE rollout when it produces non-finite
#: actions / log-probs / values. The N2 train rollout intermittently emits bf16
#: NaNs from a transient kernel issue; re-sampling the denoise noise almost
#: always recovers on the next attempt. Override with ``N2_ROLLOUT_NAN_RETRIES``.
_ROLLOUT_NAN_RETRIES = int(os.environ.get("N2_ROLLOUT_NAN_RETRIES", "3"))

#: Default local paths to the FROZEN external encoders the N2 world model needs.
#: These are NOT part of the trainable action checkpoint — the Wan video VAE is a
#: frozen pretrained component and the cosmos25 text encoder ships separately. The
#: action checkpoint *does* archive copies of both (the VAE under legacy ``vae.*``
#: keys, the text encoder under the Qwen2.5-VL 4.51.3 layout), but under
#: ``transformers >= 5`` ``from_pretrained`` no longer applies GrootN2's key remap
#: so those keys silently fail to match and the live params are left zeroed. We
#: restore them from these explicit paths so the load works in ANY environment,
#: independent of an MSC profile or the checkpoint's archived copy. Mirrors the
#: canonical groot loader (``setup.py`` ``vae_pretrained_path`` /
#: ``CosmosTextEncoder(text_encoder_pretrained_path=...)``). Override per-model via
#: the ``wan_vae_path`` / ``text_encoder_path`` cfg fields (see ``gr00t_n2.yaml``).
_DEFAULT_WAN_VAE_PATH = "/mnt/amlfs-02/shared/ckpts/Wan2.1-I2V-14B-480P/Wan2.1_VAE.pth"
_DEFAULT_TEXT_ENCODER_PATH = "/mnt/amlfs-02/shared/ckpts/cosmos25/cosmos_reason1"

_FORMAL_MODEL_SHAPE_OVERRIDES = (
    "model_size",
    "max_n_cameras",
    "action_horizon",
    "max_action_dim",
    "max_state_dim",
    "num_embodiments",
)
_PREUPDATE_PREFIX = "__preupdate_"
_ACTION_RNG_PREFIX = "__n2_action_rng_"
_ACTION_RNG_TASK_ID = f"{_ACTION_RNG_PREFIX}task_id"
_ACTION_RNG_INIT_STATE_ID = f"{_ACTION_RNG_PREFIX}init_state_id"
_ACTION_RNG_CHUNK_INDEX = f"{_ACTION_RNG_PREFIX}chunk_index"
_ACTION_RNG_TRAJECTORY_SLOT = f"{_ACTION_RNG_PREFIX}trajectory_slot"
_ACTION_RNG_EPISODE_INDEX = f"{_ACTION_RNG_PREFIX}episode_index"
_ACTION_RNG_REPLICA_ID = f"{_ACTION_RNG_PREFIX}replica_id"
_ACTION_RNG_INPUT_KEYS = (
    _ACTION_RNG_TASK_ID,
    _ACTION_RNG_INIT_STATE_ID,
    _ACTION_RNG_CHUNK_INDEX,
    _ACTION_RNG_TRAJECTORY_SLOT,
    _ACTION_RNG_EPISODE_INDEX,
)
_JOINT_ACTION_SAMPLE_SEEDS = "joint_action_sample_seeds"


def _derive_joint_action_sample_seed(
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
    """Derive one behavior-sample seed without consulting mutable RNG state."""
    if mode not in {"train", "eval"}:
        raise ValueError(f"unsupported action RNG mode: {mode!r}")
    required = (base_seed, task_id, init_state_id, chunk_index)
    if any(type(value) is not int or value < 0 for value in required):
        raise ValueError("action RNG identity values must be nonnegative integers")
    fields = ["n2-joint-action-v1", mode, *map(str, required)]
    if mode == "train":
        if (
            type(trajectory_slot) is not int
            or trajectory_slot < 0
            or type(episode_index) is not int
            or episode_index < 0
        ):
            raise ValueError(
                "training action RNG requires nonnegative trajectory and episode IDs"
            )
        fields.extend((str(trajectory_slot), str(episode_index)))
    elif replica_id is not None:
        if type(replica_id) is not int or replica_id < 0:
            raise ValueError("evaluation action RNG replica ID must be nonnegative")
        fields.append(str(replica_id))
    payload = ":".join(fields).encode("ascii")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def _preupdate_tensor_summary(value: torch.Tensor) -> torch.Tensor:
    if value.ndim == 0 or value.shape[0] == 0:
        raise ValueError("preupdate tensor summary requires a non-empty batch axis")
    flat = value.detach().float().reshape(value.shape[0], -1)
    return (
        torch.stack(
            (
                flat.mean(1),
                flat.abs().mean(1),
                flat.abs().amax(1),
                flat.square().mean(1).sqrt(),
                flat[:, 0],
            ),
            dim=1,
        )
        .cpu()
        .contiguous()
    )


def _replay_encoder_inputs(
    forward_inputs: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in forward_inputs.items()
        if key
        not in (
            "chains",
            "denoise_inds",
            "joint_video_seeds",
            _JOINT_ACTION_SAMPLE_SEEDS,
        )
        and not key.startswith(_ACTION_RNG_PREFIX)
        and not key.startswith(_PREUPDATE_PREFIX)
    }


def _assert_formal_loading_info(loading_info: dict[str, Any]) -> None:
    """Reject any missing/mismatched formal checkpoint tensor."""
    missing = loading_info.get("missing_keys", [])
    if missing:
        raise RuntimeError(f"missing checkpoint tensor: {missing[0]}")
    mismatched = loading_info.get("mismatched_keys", [])
    if mismatched:
        raise RuntimeError(f"mismatched checkpoint tensor: {mismatched[0]}")
    unexpected = [
        key
        for key in loading_info.get("unexpected_keys", [])
        if not key.startswith("text_encoder.")
    ]
    if unexpected:
        raise RuntimeError(f"unexpected checkpoint tensor: {unexpected[0]}")


def _env_bool(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "y", "on"):
        return True
    if val in ("0", "false", "no", "n", "off"):
        return False
    raise ValueError(f"{name}={raw!r} is not a boolean")


def _env_int(name: str, *, default: int) -> int:
    raw = os.environ.get(name)
    return default if raw is None else int(raw)


def _env_float(name: str, *, default: float) -> float:
    raw = os.environ.get(name)
    return default if raw is None else float(raw)


def _config_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _assert_groot_import_provenance(config: Any) -> None:
    """Require every Groot import to come from one commit-stamped package."""
    expected_commit = _config_get(config, "groot_expected_commit")
    if not expected_commit:
        return
    package = sys.modules.get("groot")
    package_file = getattr(package, "__file__", None)
    if package_file is None:
        raise RuntimeError("no file-backed Groot package was imported")
    package_dir = Path(package_file).resolve().parent
    marker_path = package_dir / "DREAMRL_SOURCE_COMMIT"
    if not marker_path.is_file():
        raise RuntimeError(f"Groot source commit marker is missing: {marker_path}")
    actual_commit = marker_path.read_text(encoding="utf-8").strip()
    if actual_commit != str(expected_commit):
        raise RuntimeError(
            f"Groot source commit {actual_commit!r} != {str(expected_commit)!r}"
        )
    imported: list[Path] = []
    for name, module in tuple(sys.modules.items()):
        if name != "groot" and not name.startswith("groot."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        path = Path(module_file).resolve()
        if not path.is_relative_to(package_dir):
            raise RuntimeError(
                f"Groot import {name} resolved to {path}, outside {package_dir}"
            )
        imported.append(path)
    if not imported:
        raise RuntimeError("no file-backed Groot module was imported")
    logger.info(
        "GROOT_IMPORT_PROVENANCE root=%s commit=%s modules=%d",
        package_dir,
        actual_commit,
        len(imported),
    )


def _configure_inductor_max_autotune(config: Any) -> None:
    enabled = _config_get(config, "inductor_max_autotune")
    if enabled is None:
        return
    if not isinstance(enabled, bool):
        raise ValueError("inductor_max_autotune must be a boolean")

    value = "1" if enabled else "0"
    os.environ["TORCHINDUCTOR_MAX_AUTOTUNE"] = value
    torch._inductor.config.max_autotune = enabled
    logger.info("Configured process-local TorchInductor max_autotune=%s", enabled)


def _configure_transformer_trainability(model: nn.Module, config: Any) -> None:
    freeze_backbone = _config_get(config, "freeze_backbone", False)
    trainable_blocks = _config_get(config, "trainable_transformer_blocks")
    if trainable_blocks is None:
        if freeze_backbone:
            model.transformer.requires_grad_(False)
        return

    if freeze_backbone:
        raise ValueError(
            "trainable_transformer_blocks cannot be combined with freeze_backbone"
        )
    if isinstance(trainable_blocks, bool) or not isinstance(trainable_blocks, int):
        raise ValueError("trainable_transformer_blocks must be an integer")

    blocks = getattr(model.transformer, "transformer_blocks", None)
    if not isinstance(blocks, nn.ModuleList):
        raise ValueError("N2 transformer does not expose transformer_blocks")
    if not 1 <= trainable_blocks <= len(blocks):
        raise ValueError(
            f"trainable_transformer_blocks must be between 1 and {len(blocks)}"
        )

    model.transformer.requires_grad_(False)
    for block in blocks[-trainable_blocks:]:
        block.requires_grad_(True)
    model.transformer.norm_out.requires_grad_(True)
    logger.info(
        "Enabled policy gradients for the final %d/%d DiT blocks and norm_out",
        trainable_blocks,
        len(blocks),
    )


def get_logprob_norm(
    sample: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
) -> torch.Tensor:
    """Elementwise Gaussian log-prob of ``sample`` under ``Normal(mu, sigma)``.

    Mirrors ``gr00t_n1d6/gr00t_action_model.py``: where ``sigma == 0`` (a
    deterministic step) the log-prob contributes 0 rather than ``-inf``. All
    math is done in the dtype of the inputs (the caller passes float32).
    """
    mask = sigma == 0
    sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
    constant_term = -torch.log(sigma_safe) - 0.5 * torch.log(
        2 * torch.pi * torch.ones_like(sample)
    )
    exponent_term = -0.5 * torch.pow((sample - mu) / sigma_safe, 2)
    log_prob = constant_term + exponent_term
    log_prob = torch.where(mask, torch.zeros_like(log_prob), log_prob)
    return log_prob


class FlowMatchingActionHeadForN2RL(nn.Module):
    """Flow-matching RL action head driving the ``GrootN2`` action denoiser.

    Args:
        config: the ``GrootN2Config`` (read for ``action_cfg`` dims).
        rl_head_config: RL knobs. Recognized keys (defaults in parens):
            ``noise_method`` ("flow_sde"), ``noise_level`` (0.5),
            ``clip_std_min`` (0.0), ``clip_std_max`` (None),
            with CPS defaults of 0.7, 0.0067, and 0.1 respectively,
            ``joint_logprob`` (True), ``num_inference_timesteps`` (4),
            ``add_value_head`` (True), ``value_vlm_mode`` ("mean_token"),
            ``detach_critic_input`` (False), ``value_use_video_tokens`` (False).
            Joint rollout and eval share ``joint_video_seed`` (42).
            ``joint_fixed_action_seed`` (False) makes joint rollout use the
            canonical per-sample action initialization.
            ``joint_stateless_chunk_rng`` (False) keys action and SDE noise by
            trajectory identity instead of consuming a worker-local RNG stream.
            ``joint_eval_replica_rng`` (False) additionally keys eval sampling by
            an explicit replica ID, allowing independent actions for repeated
            rollouts from one task/init state without mutable RNG state.
            ``joint_eval_noise_level`` (None) optionally overrides only the
            joint action-SDE evaluation noise while preserving training noise.
        value_input_dim: width of the value-head input (pooled ``vl_embeds``
            width + flattened ``state_embeds`` width). Required when
            ``add_value_head`` is set.
        value_text_dim: width of pooled task features. Required when
            ``value_use_video_tokens`` is set.
        value_video_dim: width of N2's existing video tokens. Required when
            ``value_use_video_tokens`` is set.
    """

    def __init__(
        self,
        config: Any,
        rl_head_config: dict[str, Any],
        value_input_dim: Optional[int] = None,
        value_text_dim: Optional[int] = None,
        value_video_dim: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        self.rl_config = dict(rl_head_config)
        noise_method = self.rl_config.setdefault("noise_method", "flow_sde")
        if noise_method == "cps":
            self.rl_config.setdefault("noise_level", 0.7)
            self.rl_config.setdefault("cps_logprob_mode", "gaussian")
            self.rl_config.setdefault("clip_std_min", 0.0067)
            self.rl_config.setdefault("clip_std_max", 0.1)
        else:
            self.rl_config.setdefault("noise_level", 0.5)
            self.rl_config.setdefault("clip_std_min", 0.0)
            self.rl_config.setdefault("clip_std_max", None)
        self.rl_config.setdefault("joint_logprob", True)
        self.rl_config.setdefault("disable_dropout", True)
        self.rl_config.setdefault("value_vlm_mode", "mean_token")
        self.rl_config.setdefault("detach_critic_input", False)
        self.rl_config.setdefault("value_use_video_tokens", False)
        self.rl_config.setdefault("joint_denoise_rollout", False)
        self.rl_config.setdefault("joint_num_video_steps", 2)
        self.rl_config.setdefault("joint_video_shift", 5.0)
        self.rl_config.setdefault("joint_video_seed", 42)
        self.rl_config.setdefault("joint_fixed_action_seed", False)
        self.rl_config.setdefault("joint_stateless_chunk_rng", False)
        self.rl_config.setdefault("joint_eval_replica_rng", False)
        self.rl_config.setdefault("joint_eval_noise_level", None)
        self.rl_config.setdefault("uncached_interleaved_replay", False)

        noise_method = self.rl_config["noise_method"]
        if noise_method not in {"flow_sde", "cps"}:
            raise ValueError(
                f"N2 noise_method must be 'flow_sde' or 'cps', got {noise_method!r}"
            )
        clip_std_min = float(self.rl_config["clip_std_min"])
        clip_std_max = self.rl_config["clip_std_max"]
        if clip_std_min < 0:
            raise ValueError("clip_std_min must be nonnegative")
        if clip_std_max is not None and float(clip_std_max) < clip_std_min:
            raise ValueError("clip_std_max must be >= clip_std_min")
        if noise_method == "cps" and not 0 <= float(self.rl_config["noise_level"]) <= 1:
            raise ValueError("CPS noise_level must be in [0, 1]")

        uncached_interleaved_replay = self.rl_config["uncached_interleaved_replay"]
        if not isinstance(uncached_interleaved_replay, bool):
            raise ValueError("uncached_interleaved_replay must be a boolean")
        if uncached_interleaved_replay and not self.rl_config["joint_denoise_rollout"]:
            raise ValueError(
                "uncached_interleaved_replay requires joint_denoise_rollout=true"
            )

        if self.rl_config["joint_denoise_rollout"]:
            if noise_method != "flow_sde":
                raise ValueError("joint denoise rollout currently requires flow_sde")
            if not self.rl_config["joint_logprob"]:
                raise ValueError("joint denoise rollout requires joint_logprob=true")
            num_video_steps = self.rl_config["joint_num_video_steps"]
            if isinstance(num_video_steps, bool) or not isinstance(
                num_video_steps, int
            ):
                raise ValueError("joint_num_video_steps must be an integer")
            if num_video_steps <= 0:
                raise ValueError("joint_num_video_steps must be positive")
            video_shift = float(self.rl_config["joint_video_shift"])
            if not math.isfinite(video_shift) or video_shift <= 0:
                raise ValueError("joint_video_shift must be finite and positive")
            video_seed = self.rl_config["joint_video_seed"]
            if (
                isinstance(video_seed, bool)
                or not isinstance(video_seed, int)
                or video_seed < 0
            ):
                raise ValueError("joint_video_seed must be a nonnegative integer")
            if not isinstance(self.rl_config["joint_fixed_action_seed"], bool):
                raise ValueError("joint_fixed_action_seed must be a boolean")
            if not isinstance(self.rl_config["joint_stateless_chunk_rng"], bool):
                raise ValueError("joint_stateless_chunk_rng must be a boolean")
            if not isinstance(self.rl_config["joint_eval_replica_rng"], bool):
                raise ValueError("joint_eval_replica_rng must be a boolean")
            if (
                self.rl_config["joint_eval_replica_rng"]
                and not self.rl_config["joint_stateless_chunk_rng"]
            ):
                raise ValueError(
                    "joint_eval_replica_rng requires joint_stateless_chunk_rng=true"
                )
            eval_noise_level = self.rl_config["joint_eval_noise_level"]
            if eval_noise_level is not None and (
                not math.isfinite(float(eval_noise_level))
                or float(eval_noise_level) < 0
            ):
                raise ValueError(
                    "joint_eval_noise_level must be null or a nonnegative finite float"
                )

        action_cfg = getattr(config, "action_cfg", None) or {}
        self.action_horizon = action_cfg.get("action_horizon", 16)
        self.action_dim = action_cfg.get("max_action_dim", 7)
        self.num_inference_timesteps = self.rl_config.get("num_inference_timesteps", 4)
        if (
            self.rl_config["joint_denoise_rollout"]
            and self.num_inference_timesteps % self.rl_config["joint_num_video_steps"]
            != 0
        ):
            raise ValueError(
                "num_inference_timesteps must be divisible by joint_num_video_steps"
            )
        self._training_seed: Optional[int] = None
        self._training_generator: Optional[torch.Generator] = None
        self._training_generator_device: Optional[torch.device] = None
        self._evaluation_seed: Optional[int] = None
        self._evaluation_generator: Optional[torch.Generator] = None
        self._evaluation_generator_device: Optional[torch.device] = None
        self._stateless_action_generators: dict[str, list[torch.Generator]] = {}

        if noise_method == "cps":
            if self.rl_config["cps_logprob_mode"] != "gaussian":
                raise ValueError("N2 CPS requires cps_logprob_mode=gaussian")
            cps_noise_level = float(self.rl_config["noise_level"])
            if not 0.0 <= cps_noise_level <= 1.0:
                raise ValueError("N2 CPS noise_level must be in [0, 1]")
            clip_std_min = float(self.rl_config["clip_std_min"])
            clip_std_max = self.rl_config["clip_std_max"]
            if clip_std_min <= 0.0:
                raise ValueError("N2 CPS clip_std_min must be positive")
            if clip_std_max is not None and float(clip_std_max) < clip_std_min:
                raise ValueError("N2 CPS clip_std_max must be at least clip_std_min")

        if self.rl_config.get("add_value_head", True):
            if value_input_dim is None:
                raise ValueError(
                    "value_input_dim is required when add_value_head is set"
                )
            value_head_input_dim = value_input_dim
            if self.rl_config["value_use_video_tokens"]:
                if value_text_dim is None or value_video_dim is None:
                    raise ValueError(
                        "visual value input requires text and video feature dimensions"
                    )
                self.value_head_video_query = nn.Linear(
                    value_text_dim, value_video_dim, bias=False
                )
                value_head_input_dim += value_video_dim
            self.value_head = ValueHead(
                input_dim=value_head_input_dim,
                hidden_sizes=(1024, 512, 256),
                output_dim=1,
                activation="relu",
                bias_last=True,
            )
            # A random initial value baseline can dominate GAE before the critic fits.
            nn.init.zeros_(self.value_head.mlp[-1].weight)
            nn.init.zeros_(self.value_head.mlp[-1].bias)

    def set_training_seed(self, seed: int) -> None:
        seed = int(seed)
        if seed < 0:
            raise ValueError("N2 training seed must be nonnegative")
        self._training_seed = seed
        self._training_generator = None
        self._training_generator_device = None

    def _get_training_generator(
        self, device: torch.device
    ) -> Optional[torch.Generator]:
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

    def stochastic_denoise_step_count(self) -> int:
        """Return denoise transitions with nonzero rollout density."""
        return n2_stochastic_denoise_step_count(
            int(self.num_inference_timesteps),
            self.rl_config.get("noise_method"),
        )

    def set_evaluation_seed(self, seed: int) -> None:
        seed = int(seed)
        if seed < 0:
            raise ValueError("N2 evaluation seed must be nonnegative")
        self._evaluation_seed = seed
        self._evaluation_generator = None
        self._evaluation_generator_device = None

    def _get_evaluation_generator(
        self, device: torch.device
    ) -> Optional[torch.Generator]:
        if self._evaluation_seed is None:
            return None
        device = torch.device(device)
        if (
            self._evaluation_generator is None
            or self._evaluation_generator_device != device
        ):
            self._evaluation_generator = torch.Generator(device=device)
            self._evaluation_generator.manual_seed(self._evaluation_seed)
            self._evaluation_generator_device = device
        return self._evaluation_generator

    @staticmethod
    def _action_rng_identity_values(
        data: dict[str, Any], key: str, batch_size: int
    ) -> list[int]:
        value = data.get(key)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"stateless joint action RNG requires tensor {key!r}")
        flat = value.detach().cpu().reshape(-1)
        if flat.numel() != batch_size:
            raise ValueError(
                f"stateless joint action RNG field {key!r} has "
                f"{flat.numel()} values for batch {batch_size}"
            )
        values = flat.tolist()
        if any(type(item) is not int or item < 0 for item in values):
            raise ValueError(
                f"stateless joint action RNG field {key!r} must be nonnegative int64"
            )
        return values

    def _joint_action_sample_seeds(
        self, inputs: dict[str, Any], *, mode: Literal["train", "eval"]
    ) -> list[int]:
        data = inputs.data if hasattr(inputs, "data") else inputs
        if "inputs" in data:
            data = data["inputs"]
        batch_size = int(data["images"].shape[0])
        base_seed = self._training_seed if mode == "train" else self._evaluation_seed
        if base_seed is None:
            raise RuntimeError(f"stateless joint action RNG requires a {mode} seed")

        task_ids = self._action_rng_identity_values(
            data, _ACTION_RNG_TASK_ID, batch_size
        )
        init_state_ids = self._action_rng_identity_values(
            data, _ACTION_RNG_INIT_STATE_ID, batch_size
        )
        chunk_indices = self._action_rng_identity_values(
            data, _ACTION_RNG_CHUNK_INDEX, batch_size
        )
        if mode == "train":
            trajectory_slots = self._action_rng_identity_values(
                data, _ACTION_RNG_TRAJECTORY_SLOT, batch_size
            )
            episode_indices = self._action_rng_identity_values(
                data, _ACTION_RNG_EPISODE_INDEX, batch_size
            )
            replica_ids = [None] * batch_size
        else:
            trajectory_slots = [None] * batch_size
            episode_indices = [None] * batch_size
            replica_ids = (
                self._action_rng_identity_values(
                    data, _ACTION_RNG_REPLICA_ID, batch_size
                )
                if self.rl_config["joint_eval_replica_rng"]
                else [None] * batch_size
            )

        return [
            _derive_joint_action_sample_seed(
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
                task_ids,
                init_state_ids,
                chunk_indices,
                trajectory_slots,
                episode_indices,
                replica_ids,
                strict=True,
            )
        ]

    def _stateless_action_noise(
        self,
        sample_seeds: list[int],
        *,
        draw_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        device = torch.device(device)
        device_key = str(device)
        if device.type == "cuda" and device.index is None:
            device_key = f"cuda:{torch.cuda.current_device()}"
        generators = self._stateless_action_generators.setdefault(device_key, [])
        while len(generators) < len(sample_seeds):
            generators.append(torch.Generator(device=device_key))
        samples = []
        for generator, sample_seed in zip(generators, sample_seeds, strict=False):
            generator.manual_seed(sample_seed)
            samples.append(
                torch.randn(
                    draw_count,
                    self.action_horizon,
                    self.action_dim,
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
            )
        return torch.stack(samples, dim=0)

    # ─── Per-step Gaussian (mu, sigma) ────────────────────────────────────────

    def stochastic_denoise_step_count(self) -> int:
        return n2_stochastic_denoise_step_count(
            int(self.num_inference_timesteps),
            self.rl_config.get("noise_method"),
        )

    def _sde_sigma_grid(
        self, model, num_steps: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        """flow-SDE per-step noise std grid on N2's NATIVE action sigma grid.

        Consumes ``model.action_flow_sigmas(num_steps)`` -- the action scheduler's
        per-step ``sigma = 1 - t`` values, in denoise order (decreasing toward the
        clean endpoint) -- instead of the gr00t-style ``sqrt((1 - t) / t)`` heuristic.
        Denoising on the native grid keeps the RL rollout's per-step noise schedule
        aligned with the deterministic eval denoiser, reducing distribution shift.

        The std is ``noise_level * sigma_native``; the FINAL step's std is forced to
        ``0`` so the last transition is deterministic (it lands exactly on the clean
        endpoint, matching eval). ``get_logprob_norm`` then contributes 0 there.
        Returned in float32 (the log-prob compute dtype) regardless of ``dtype``.
        """
        noise_level = float(self.rl_config.get("noise_level", 0.5))
        native = model.action_flow_sigmas(num_steps).to(device=device, dtype=dtype)
        sde_sigmas = noise_level * native
        sde_sigmas[-1] = 0.0  # final clean step is deterministic
        return sde_sigmas

    def _cps_mean_std(
        self,
        model,
        x_t: torch.Tensor,
        v_t: torch.Tensor,
        idx: torch.Tensor,
        num_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """RL-100 CPS Gaussian adapted to N2's ``clean - noise`` velocity.

        RL-100's CPS kernel assumes ``m = noise - clean``. N2 predicts the
        opposite velocity ``v = clean - noise``, so the endpoint equations are
        written directly in N2's convention. The terminal sigma is appended to
        N2's native action grid, and the configured std floor keeps the final
        transition a valid Gaussian density during PPO rollout/replay.
        """
        device = x_t.device
        dtype = x_t.dtype
        native = model.action_flow_sigmas(num_steps).to(device=device, dtype=dtype)
        if native.numel() != num_steps:
            raise ValueError(
                "N2 CPS requires one native sigma per denoise step, "
                f"got {native.numel()} for {num_steps} steps"
            )
        sigmas = torch.cat((native, native.new_zeros(1)))
        sigma = sigmas[idx][:, None, None].expand_as(x_t)
        sigma_next = sigmas[idx + 1][:, None, None].expand_as(x_t)

        clean_pred = x_t + sigma * v_t
        noise_pred = x_t - (1 - sigma) * v_t

        noise_level = torch.as_tensor(
            float(self.rl_config["noise_level"]), device=device, dtype=dtype
        )
        std = sigma_next * torch.sin(noise_level * torch.pi / 2)
        clip_std_min = float(self.rl_config["clip_std_min"])
        clip_std_max = self.rl_config["clip_std_max"]
        std = std.clamp_min(clip_std_min)
        if clip_std_max is not None:
            std = std.clamp_max(float(clip_std_max))

        noise_weight = torch.sqrt((sigma_next.square() - std.square()).clamp_min(0))
        mean = clean_pred * (1 - sigma_next) + noise_pred * noise_weight
        return mean, std

    def _step_mean_std(
        self,
        model,
        x_t: torch.Tensor,
        idx: torch.Tensor,
        cond: dict,
        num_steps: int,
        mode: str,
    ):
        """Gaussian ``(mu, sigma)`` of the denoise transition ``x_idx -> x_{idx+1}``.

        ``idx`` is a per-sample LongTensor ``[B]``. The velocity is queried via the
        N2 hook ``model.action_velocity(x_t, t, cond)`` where ``t`` is the
        clean-fraction time (``t = idx / num_steps``). The mean/std construction is
        either the flow-SDE kernel mirrored from the gr00t head or the
        sign-reconciled RL-100 CPS kernel.
        """
        device = x_t.device
        dtype = x_t.dtype

        timesteps = torch.linspace(0, 1, num_steps + 1, device=device, dtype=dtype)
        t_scalar = timesteps[idx]  # [B], clean-fraction time at this step

        # N2 velocity hook (deterministic given (x_t, t, cond)). Run it in the
        # model's compute dtype, then bring the velocity back to float32 for the
        # log-prob math so rollout and replay are bit-stable.
        v_t = model.action_velocity(x_t, t_scalar, cond).to(dtype)
        if getattr(model, "preupdate_diagnostics_enabled", False) and mode == "train":
            self._preupdate_action_velocity_summary = _preupdate_tensor_summary(v_t)

        t_input = t_scalar[:, None, None].expand_as(x_t)
        delta = (timesteps[idx + 1] - timesteps[idx])[:, None, None].expand_as(x_t)

        x0_pred = x_t - v_t * t_input  # noise endpoint
        x1_pred = x_t + v_t * (1 - t_input)  # clean endpoint

        noise_method = self.rl_config.get("noise_method")
        if mode == "eval":
            x0_weight = 1 - (t_input + delta)
            x1_weight = t_input + delta
            x_t_std = torch.zeros_like(t_input)
        elif noise_method == "cps":
            return self._cps_mean_std(model, x_t, v_t, idx, num_steps)
        elif noise_method == "flow_sde":
            sde_sigmas = self._sde_sigma_grid(model, num_steps, device, dtype)
            sigma_i = sde_sigmas[idx][:, None, None].expand_as(x_t)
            x0_weight = (
                torch.ones_like(t_input)
                - (t_input + delta)
                - sigma_i**2 * delta / (2 * (1 - t_input))
            )
            x1_weight = t_input + delta
            x_t_std = torch.sqrt(delta) * sigma_i
        else:  # guarded in __init__; keep the failure local if config mutates later
            raise ValueError(f"unsupported N2 noise_method={noise_method!r}")

        x_t_mean = x0_pred * x0_weight + x1_pred * x1_weight
        return x_t_mean, x_t_std

    def _joint_step_mean_std_from_velocity(
        self,
        model,
        x_t: torch.Tensor,
        velocity: torch.Tensor,
        step: int,
        *,
        noise_level: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build the action SDE transition on the canonical joint action grid."""
        num_steps = self.num_inference_timesteps
        if not 0 <= step < num_steps:
            raise ValueError(f"joint action step must be in [0, {num_steps})")

        x_t = x_t.float()
        velocity = velocity.float()
        native = model.action_flow_sigmas(num_steps).to(
            device=x_t.device, dtype=x_t.dtype
        )
        if native.numel() != num_steps:
            raise ValueError("joint denoise requires one native action sigma per step")
        sigmas = torch.cat((native, native.new_zeros(1)))
        sigma = sigmas[step]
        sigma_next = sigmas[step + 1]
        t = 1.0 - sigma
        t_next = 1.0 - sigma_next
        delta = t_next - t
        if delta <= 0:
            raise ValueError("joint action scheduler must advance toward clean data")

        x0_pred = x_t - velocity * t
        x1_pred = x_t + velocity * (1.0 - t)
        effective_noise_level = (
            float(self.rl_config["noise_level"])
            if noise_level is None
            else float(noise_level)
        )
        sde_sigma = effective_noise_level * sigma
        if step == num_steps - 1:
            sde_sigma = torch.zeros_like(sde_sigma)
        x0_weight = 1.0 - t_next - sde_sigma.square() * delta / (2.0 * (1.0 - t))
        mean = x0_pred * x0_weight + x1_pred * t_next
        std = torch.sqrt(delta) * sde_sigma
        return mean, std.reshape(1, 1, 1)

    # ─── Value ────────────────────────────────────────────────────────────────

    def _pool_value_input(
        self,
        vl_embeds: torch.Tensor,
        state_embeds: torch.Tensor,
        video_tokens: Optional[torch.Tensor] = None,
        video_token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build critic features from task, state, and optional video."""
        bsize = vl_embeds.shape[0]
        mode = self.rl_config.get("value_vlm_mode", "mean_token")
        if mode == "last_token":
            vl_pooled = vl_embeds[:, -1, :]
        elif mode == "first_token":
            vl_pooled = vl_embeds[:, 0, :]
        else:  # mean_token
            vl_pooled = vl_embeds.mean(dim=1)
        state_flat = state_embeds.reshape(bsize, -1)
        if self.rl_config.get("detach_critic_input", False):
            vl_pooled = vl_pooled.detach()
            state_flat = state_flat.detach()

        features = [vl_pooled, state_flat]
        if self.rl_config["value_use_video_tokens"]:
            if video_tokens is None:
                raise ValueError("visual value input requires video tokens")
            if video_tokens.ndim != 3 or video_tokens.shape[0] != bsize:
                raise ValueError("video tokens must have shape [batch, tokens, dim]")
            if self.rl_config.get("detach_critic_input", False):
                video_tokens = video_tokens.detach()
            query = self.value_head_video_query(vl_pooled)
            scores = torch.einsum(
                "bld,bd->bl", video_tokens.float(), query.float()
            ) / math.sqrt(video_tokens.shape[-1])
            if video_token_mask is not None:
                if video_token_mask.shape != video_tokens.shape[:2]:
                    raise ValueError("video token mask must match [batch, tokens]")
                scores = scores.masked_fill(
                    ~video_token_mask.bool(), torch.finfo(scores.dtype).min
                )
            weights = torch.softmax(scores, dim=-1).to(video_tokens.dtype)
            video_pooled = torch.einsum("bl,bld->bd", weights, video_tokens)
            features.append(video_pooled)
        return torch.cat(features, dim=1)

    def _value_video_inputs(
        self, cond: dict
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.rl_config["value_use_video_tokens"]:
            return None, None
        static_inputs = cond["static_inputs"]
        video_tokens = static_inputs["video_tokens"]
        token_mask = static_inputs.get("token_valid_mask")
        if token_mask is not None:
            token_mask = token_mask[:, : video_tokens.shape[1]]
        else:
            token_mask = static_inputs.get("video_cond_token_mask")
        return video_tokens, token_mask

    def get_value(
        self,
        vl_embeds: torch.Tensor,
        state_embeds: torch.Tensor,
        video_tokens: Optional[torch.Tensor] = None,
        video_token_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Keep the feature dtype. Nested FSDP exposes FP32 master parameters
        # outside forward even though its compute parameters are BF16.
        value_in = self._pool_value_input(
            vl_embeds,
            state_embeds,
            video_tokens=video_tokens,
            video_token_mask=video_token_mask,
        )
        return self.value_head(value_in)[:, 0]

    # ─── Rollout ────────────────────────────────────────────────────────────────

    def get_rl_action(
        self,
        model,
        inputs: dict,
        mode: str = "train",
        compute_values: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Run the action denoise loop, returning the action + RL bookkeeping.

        Returns ``(action[B, T, A], rl)`` where ``rl`` carries:
            ``chains``       [B, K+1, T, A] : the cached sample trajectory
                             (``x_0noise`` through the final ``x_clean``),
            ``denoise_inds`` [B, 1]         : leading replay index (joint -> 0),
            ``prev_logprobs``[B, K(+1), T, A]: per-step Gaussian log-probs,
            ``prev_values``  [B, 1]         : value estimate.
        """
        if self.rl_config["joint_denoise_rollout"]:
            return self._get_joint_rl_action(
                model, inputs, mode=mode, compute_values=compute_values
            )

        cond_out = model.encode_action_conditioning(inputs)
        vl_embeds = cond_out["vl_embeds"]
        state_embeds = cond_out["state_embeds"]
        cond = cond_out["cond"]

        device = vl_embeds.device
        # Log-prob math is done in float32 for bit-stability across rollout/replay.
        compute_dtype = torch.float32
        bsize = vl_embeds.shape[0]
        T = self.action_horizon
        A = self.action_dim
        num_steps = self.num_inference_timesteps
        generator = (
            self._get_training_generator(device)
            if mode == "train"
            else self._get_evaluation_generator(device)
        )
        self._preupdate_action_velocity_summary = None

        x_t = torch.randn(
            bsize,
            T,
            A,
            device=device,
            dtype=compute_dtype,
            generator=generator,
        )

        chains = [x_t]
        log_probs = []

        joint = self.rl_config.get("joint_logprob", True)
        if joint:
            initial_log_prob = get_logprob_norm(
                x_t, torch.zeros_like(x_t), torch.ones_like(x_t)
            )
            log_probs.append(initial_log_prob)
        if mode == "train":
            if joint:
                denoise_inds = torch.arange(num_steps, device=device)
            else:
                sel = int(
                    torch.randint(
                        0,
                        self.stochastic_denoise_step_count(),
                        (1,),
                        device=device,
                        generator=generator,
                    ).item()
                )
                denoise_inds = torch.full(
                    (num_steps,), sel, device=device, dtype=torch.long
                )
        else:
            denoise_inds = torch.full((num_steps,), -1, device=device, dtype=torch.long)
        denoise_inds = denoise_inds[None].repeat(bsize, 1)

        for idx in range(num_steps):
            idx_b = torch.full((bsize,), idx, device=device, dtype=torch.long)
            step_mode = (
                "train"
                if idx < self.stochastic_denoise_step_count()
                and idx == int(denoise_inds[0, idx].item())
                else "eval"
            )
            x_t_mean, x_t_std = self._step_mean_std(
                model, x_t, idx_b, cond, num_steps, mode=step_mode
            )
            noise = torch.randn(
                x_t.shape,
                device=x_t.device,
                dtype=x_t.dtype,
                generator=generator,
            )
            x_t = x_t_mean + noise * x_t_std
            log_prob = get_logprob_norm(x_t, x_t_mean, x_t_std)
            chains.append(x_t)
            log_probs.append(log_prob)

        action = x_t
        chains = torch.stack(chains, dim=1)
        log_probs = torch.stack(log_probs, dim=1)

        if compute_values and hasattr(self, "value_head"):
            video_tokens, video_token_mask = self._value_video_inputs(cond)
            values = self.get_value(
                vl_embeds,
                state_embeds,
                video_tokens=video_tokens,
                video_token_mask=video_token_mask,
            )[:, None]
        else:
            values = torch.zeros((bsize, 1), device=device, dtype=compute_dtype)

        result = {
            "chains": chains,
            "denoise_inds": denoise_inds[:, :1],
            "prev_logprobs": log_probs,
            "prev_values": values,
        }
        if getattr(model, "preupdate_diagnostics_enabled", False):
            summaries = dict(cond_out.get("preupdate_summaries", {}))
            if self._preupdate_action_velocity_summary is not None:
                summaries["action_velocity"] = self._preupdate_action_velocity_summary
            result["preupdate_summaries"] = summaries
        return action, result

    def _get_joint_rl_action(
        self,
        model,
        inputs: dict,
        *,
        mode: str,
        compute_values: bool,
    ) -> tuple[torch.Tensor, dict]:
        """Run joint video-action denoising with stochastic action transitions."""
        data = inputs.data if hasattr(inputs, "data") else inputs
        if "inputs" in data:
            data = data["inputs"]
        batch_size = int(data["images"].shape[0])
        device = model.device
        generator = (
            self._get_training_generator(device)
            if mode == "train"
            else self._get_evaluation_generator(device)
        )
        stateless_chunk_rng = self.rl_config["joint_stateless_chunk_rng"]
        action_sample_seeds = None
        stateless_noise = None
        transition_noise_offset = 0
        if stateless_chunk_rng:
            action_sample_seeds = self._joint_action_sample_seeds(inputs, mode=mode)
            transition_noise_offset = (
                0 if self.rl_config["joint_fixed_action_seed"] else 1
            )
            stateless_noise = self._stateless_action_noise(
                action_sample_seeds,
                draw_count=self.num_inference_timesteps + transition_noise_offset,
                device=device,
                dtype=torch.float32,
            )

        video_seeds = torch.full(
            (batch_size,),
            int(self.rl_config["joint_video_seed"]),
            device=device,
            dtype=torch.int64,
        )
        if self.rl_config["joint_fixed_action_seed"]:
            action_initial = None
            chains = []
            log_probs = []
        else:
            if stateless_noise is None:
                action_initial = torch.randn(
                    batch_size,
                    self.action_horizon,
                    self.action_dim,
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )
            else:
                action_initial = stateless_noise[:, 0]
            # Canonical joint inference materializes its initial action latent in bf16.
            action_initial = action_initial.to(torch.bfloat16).float()
            chains = [action_initial]
            log_probs = [
                get_logprob_norm(
                    action_initial,
                    torch.zeros_like(action_initial),
                    torch.ones_like(action_initial),
                )
            ]
        self._preupdate_action_velocity_summary = None
        eval_noise_level = (
            self.rl_config["joint_eval_noise_level"] if mode == "eval" else None
        )

        def transition(
            action_latents: torch.Tensor,
            action_velocity: torch.Tensor,
            action_step: int,
        ) -> torch.Tensor:
            if not chains:
                if action_step != 0:
                    raise RuntimeError(
                        "joint action initialization arrived out of order"
                    )
                initial = action_latents.float()
                chains.append(initial)
                log_probs.append(
                    get_logprob_norm(
                        initial,
                        torch.zeros_like(initial),
                        torch.ones_like(initial),
                    )
                )
            if action_step != len(chains) - 1:
                raise RuntimeError("joint action transitions arrived out of order")
            mean, std = self._joint_step_mean_std_from_velocity(
                model,
                action_latents,
                action_velocity,
                action_step,
                noise_level=eval_noise_level,
            )
            if stateless_noise is None:
                noise = torch.randn(
                    mean.shape,
                    device=mean.device,
                    dtype=mean.dtype,
                    generator=generator,
                )
            else:
                noise = stateless_noise[:, action_step + transition_noise_offset].to(
                    dtype=mean.dtype
                )
            action_next = (mean + noise * std).to(action_latents.dtype)
            actual_action_next = action_next.float()
            chains.append(actual_action_next)
            log_probs.append(get_logprob_norm(actual_action_next, mean, std))
            if (
                getattr(model, "preupdate_diagnostics_enabled", False)
                and self._preupdate_action_velocity_summary is None
            ):
                self._preupdate_action_velocity_summary = _preupdate_tensor_summary(
                    action_velocity
                )
            return action_next

        action, cond_out = model.joint_denoise_action_policy(
            inputs,
            action_initial=action_initial,
            video_seeds=video_seeds,
            num_video_steps=self.rl_config["joint_num_video_steps"],
            num_action_steps=self.num_inference_timesteps,
            video_shift=float(self.rl_config["joint_video_shift"]),
            action_transition_callback=transition,
            train_conditioning=False,
            uncached_interleaved=False,
        )
        if len(chains) != self.num_inference_timesteps + 1:
            raise RuntimeError("joint denoise did not execute every action step")

        if compute_values and hasattr(self, "value_head"):
            video_tokens, video_token_mask = self._value_video_inputs(cond_out["cond"])
            values = self.get_value(
                cond_out["vl_embeds"],
                cond_out["state_embeds"],
                video_tokens=video_tokens,
                video_token_mask=video_token_mask,
            )[:, None]
        else:
            values = torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

        result = {
            "chains": torch.stack(chains, dim=1),
            "denoise_inds": torch.zeros(
                (batch_size, 1), device=device, dtype=torch.long
            ),
            "joint_video_seeds": video_seeds[:, None],
            "prev_logprobs": torch.stack(log_probs, dim=1),
            "prev_values": values,
        }
        if action_sample_seeds is not None:
            result[_JOINT_ACTION_SAMPLE_SEEDS] = torch.tensor(
                action_sample_seeds, device=device, dtype=torch.int64
            )[:, None]
        if getattr(model, "preupdate_diagnostics_enabled", False):
            summaries = {}
            if self._preupdate_action_velocity_summary is not None:
                summaries["action_velocity"] = self._preupdate_action_velocity_summary
            result["preupdate_summaries"] = summaries
        return action.float(), result

    # ─── Training replay ─────────────────────────────────────────────────────────

    def replay(
        self,
        model,
        inputs: dict,
        chains: torch.Tensor,
        denoise_inds: torch.Tensor,
        joint_video_seeds: Optional[torch.Tensor] = None,
        selected_denoise_inds: Optional[torch.Tensor] = None,
        stochastic_steps_only: bool = False,
        compute_values: bool = True,
        compute_entropy: bool = False,
    ) -> dict:
        """Recompute log-probs by replaying the cached ``chains`` at the same steps.

        Must match ``get_rl_action``'s ``prev_logprobs``: the per-step Gaussian
        ``(mu, sigma)`` is recomputed from the SAME cached ``chains[:, idx]`` input,
        and the sample is the SAME cached ``chains[:, idx+1]`` — no noise is
        re-sampled here.

        Memory / gradient: ``encode_action_conditioning(train_conditioning=True)``
        runs the FROZEN Wan VAE (``video_tokenizer.vae``) and FROZEN cosmos25 text
        encoder (``text_encoder``) — both ``requires_grad_(False)`` in ``GrootN2``
        — under an inner ``no_grad`` so their multi-GiB autograd graph (the
        dominant actor-backward allocation; without it the FSDP replay backward
        OOMs ~16 GiB on the 2B model) is dropped. The TRAINABLE conditioning runs
        WITH grad: the ``state_encoder`` (``state_embeds`` / ``cond.state_tokens``)
        and ``video_tokenizer.patchify`` (``cond.video_tokens`` /
        ``video_extra_pos_emb``). So we must NOT blanket-detach ``cond`` /
        ``state_embeds`` — doing so was the P1-1 bug that starved ``state_encoder``
        + ``patchify`` of gradient. ``vl_embeds`` is the frozen text-encoder
        output (a constant); it is detached so the value head's pooled-``vl_embeds``
        branch stays frozen. By default its ``state_embeds`` branch still reaches
        ``state_encoder``; ``detach_critic_input`` cuts only that value branch.
        The policy's trainable DiT path through ``cond`` remains grad-enabled.
        """
        if self.rl_config["joint_denoise_rollout"]:
            if joint_video_seeds is None:
                raise ValueError("joint denoise replay requires joint_video_seeds")
            return self._replay_joint(
                model,
                inputs,
                chains=chains,
                video_seeds=joint_video_seeds,
                selected_denoise_inds=selected_denoise_inds,
                stochastic_steps_only=stochastic_steps_only,
                compute_values=compute_values,
                compute_entropy=compute_entropy,
            )

        cond_out = model.encode_action_conditioning(inputs, train_conditioning=True)
        self._preupdate_action_velocity_summary = None
        # ``vl_embeds`` comes from the frozen text encoder (constant); detach so the
        # value head's vl-branch does not pretend to backprop into a frozen graph.
        # ``state_embeds`` / ``cond`` carry the TRAINABLE state_encoder + patchify
        # graph. Policy conditioning always keeps grad; get_value optionally
        # detaches only the critic input.
        vl_embeds = cond_out["vl_embeds"].detach()
        state_embeds = cond_out["state_embeds"]
        cond = cond_out["cond"]

        device = vl_embeds.device
        bsize = chains.shape[0]
        num_steps = self.num_inference_timesteps
        chains = chains.float()

        log_probs = []
        entropies = []
        selected_entropy = None

        joint = self.rl_config.get("joint_logprob", True)
        if selected_denoise_inds is not None:
            log_probs, selected_entropy = self._replay_selected_steps(
                model,
                chains,
                cond,
                selected_denoise_inds[:, 0],
                compute_entropy=compute_entropy,
            )
        elif joint:
            if stochastic_steps_only:
                replay_steps = range(self.stochastic_denoise_step_count())
            else:
                x0 = chains[:, 0]
                initial_log_prob = get_logprob_norm(
                    x0, torch.zeros_like(x0), torch.ones_like(x0)
                )
                log_probs.append(initial_log_prob)
                if compute_entropy:
                    entropies.append(self._entropy(torch.ones_like(x0)))
                replay_steps = range(num_steps)
        else:
            log_probs, selected_entropy = self._replay_selected_steps(
                model,
                chains,
                cond,
                denoise_inds[:, 0],
                compute_entropy=compute_entropy,
            )

        if isinstance(log_probs, list):
            for idx in replay_steps:
                idx_b = torch.full((bsize,), idx, device=device, dtype=torch.long)
                x_t_pre = chains[torch.arange(bsize, device=device), idx_b]
                x_t_next = chains[torch.arange(bsize, device=device), idx_b + 1]
                x_t_mean, x_t_std = self._step_mean_std(
                    model, x_t_pre, idx_b, cond, num_steps, mode="train"
                )
                log_probs.append(get_logprob_norm(x_t_next, x_t_mean, x_t_std))
                if compute_entropy:
                    entropies.append(self._entropy(x_t_std))
            log_probs = torch.stack(log_probs, dim=1)

        if compute_values and hasattr(self, "value_head"):
            video_tokens, video_token_mask = self._value_video_inputs(cond)
            values = self.get_value(
                vl_embeds,
                state_embeds,
                video_tokens=video_tokens,
                video_token_mask=video_token_mask,
            )[:, None]
        else:
            values = torch.zeros((bsize, 1), device=device, dtype=log_probs.dtype)

        if selected_entropy is not None:
            entropy = selected_entropy.mean(dim=1)
        elif compute_entropy:
            entropy = torch.stack(entropies, dim=1).mean(dim=1)
        else:
            entropy = torch.zeros_like(log_probs[:, 0])

        result = {"logprobs": log_probs, "values": values, "entropy": entropy}
        if getattr(model, "preupdate_diagnostics_enabled", False):
            summaries = dict(cond_out.get("preupdate_summaries", {}))
            if self._preupdate_action_velocity_summary is not None:
                summaries["action_velocity"] = self._preupdate_action_velocity_summary
            result["preupdate_summaries"] = summaries
        return result

    def _replay_joint(
        self,
        model,
        inputs: dict,
        *,
        chains: torch.Tensor,
        video_seeds: torch.Tensor,
        selected_denoise_inds: Optional[torch.Tensor],
        stochastic_steps_only: bool,
        compute_values: bool,
        compute_entropy: bool,
    ) -> dict:
        """Replay an action chain through the same joint video trajectory."""
        chains = chains.float()
        batch_size = int(chains.shape[0])
        if chains.shape[1] != self.num_inference_timesteps + 1:
            raise ValueError("joint action chain has an unexpected step count")
        video_seeds = video_seeds.reshape(batch_size)

        log_probs = [
            get_logprob_norm(
                chains[:, 0],
                torch.zeros_like(chains[:, 0]),
                torch.ones_like(chains[:, 0]),
            )
        ]
        entropies = [self._entropy(torch.ones_like(chains[:, 0]))]
        self._preupdate_action_velocity_summary = None

        selected_steps = None
        replay_action_step = None
        if selected_denoise_inds is not None:
            selected_steps = selected_denoise_inds[:, 0].to(
                device=chains.device, dtype=torch.long
            )
            stochastic_steps = self.stochastic_denoise_step_count()
            if torch.any((selected_steps < 0) | (selected_steps >= stochastic_steps)):
                raise ValueError(f"denoise steps must be in [0, {stochastic_steps})")
            if torch.all(selected_steps == selected_steps[0]):
                replay_action_step = int(selected_steps[0].item())

        cached_action_velocities: dict[int, torch.Tensor] | None = None
        if self.rl_config["uncached_interleaved_replay"]:
            cached_action_velocities = {}

            def capture_cached_transition(
                action_latents: torch.Tensor,
                action_velocity: torch.Tensor,
                action_step: int,
            ) -> torch.Tensor:
                if action_step in cached_action_velocities:
                    raise RuntimeError(
                        f"cached replay repeated action step {action_step}"
                    )
                cached_action_velocities[action_step] = action_velocity.detach().clone()
                return chains[:, action_step + 1].to(action_latents.dtype)

            with torch.no_grad():
                cached_action, cached_cond_out = model.joint_denoise_action_policy(
                    inputs,
                    action_initial=chains[:, 0],
                    video_seeds=video_seeds,
                    num_video_steps=self.rl_config["joint_num_video_steps"],
                    num_action_steps=self.num_inference_timesteps,
                    video_shift=float(self.rl_config["joint_video_shift"]),
                    action_transition_callback=capture_cached_transition,
                    train_conditioning=True,
                    replay_action_step=replay_action_step,
                    uncached_interleaved=False,
                )
            del cached_action, cached_cond_out

        def transition(
            action_latents: torch.Tensor,
            action_velocity: torch.Tensor,
            action_step: int,
        ) -> torch.Tensor:
            if cached_action_velocities is not None:
                cached_velocity = cached_action_velocities.pop(action_step, None)
                if cached_velocity is None:
                    raise RuntimeError(
                        f"cached replay missed action step {action_step}"
                    )
                if (
                    cached_velocity.shape != action_velocity.shape
                    or cached_velocity.device != action_velocity.device
                    or cached_velocity.dtype != action_velocity.dtype
                ):
                    raise RuntimeError(
                        "cached and uncached action velocities must have identical "
                        "shape, device, and dtype"
                    )
                action_velocity = cached_velocity + (
                    action_velocity - action_velocity.detach()
                )
            mean, std = self._joint_step_mean_std_from_velocity(
                model, action_latents, action_velocity, action_step
            )
            action_next = chains[:, action_step + 1]
            log_probs.append(get_logprob_norm(action_next, mean, std))
            if compute_entropy:
                entropies.append(self._entropy(std.expand_as(action_next)))
            if (
                getattr(model, "preupdate_diagnostics_enabled", False)
                and self._preupdate_action_velocity_summary is None
            ):
                self._preupdate_action_velocity_summary = _preupdate_tensor_summary(
                    action_velocity
                )
            return action_next.to(action_latents.dtype)

        _, cond_out = model.joint_denoise_action_policy(
            inputs,
            action_initial=chains[:, 0],
            video_seeds=video_seeds,
            num_video_steps=self.rl_config["joint_num_video_steps"],
            num_action_steps=self.num_inference_timesteps,
            video_shift=float(self.rl_config["joint_video_shift"]),
            action_transition_callback=transition,
            train_conditioning=True,
            replay_action_step=replay_action_step,
            uncached_interleaved=self.rl_config["uncached_interleaved_replay"],
        )
        if cached_action_velocities:
            raise RuntimeError(
                "uncached replay did not consume cached action steps: "
                f"{sorted(cached_action_velocities)}"
            )
        all_log_probs = torch.stack(log_probs, dim=1)
        if compute_entropy:
            all_entropies = torch.stack(entropies, dim=1)
        else:
            all_entropies = None

        selected_entropy = None
        if selected_steps is not None:
            rows = torch.arange(batch_size, device=chains.device)
            replay_log_probs = all_log_probs[rows, selected_steps + 1].unsqueeze(1)
            if all_entropies is not None:
                selected_entropy = all_entropies[rows, selected_steps + 1].unsqueeze(1)
        elif stochastic_steps_only:
            stop = 1 + self.stochastic_denoise_step_count()
            replay_log_probs = all_log_probs[:, 1:stop]
            if all_entropies is not None:
                selected_entropy = all_entropies[:, 1:stop]
        else:
            replay_log_probs = all_log_probs
            selected_entropy = all_entropies

        if compute_values and hasattr(self, "value_head"):
            video_tokens, video_token_mask = self._value_video_inputs(cond_out["cond"])
            values = self.get_value(
                cond_out["vl_embeds"].detach(),
                cond_out["state_embeds"],
                video_tokens=video_tokens,
                video_token_mask=video_token_mask,
            )[:, None]
        else:
            values = torch.zeros(
                (batch_size, 1),
                device=chains.device,
                dtype=replay_log_probs.dtype,
            )

        if selected_entropy is not None:
            entropy = selected_entropy.mean(dim=1)
        else:
            entropy = torch.zeros_like(replay_log_probs[:, 0])
        result = {
            "logprobs": replay_log_probs,
            "values": values,
            "entropy": entropy,
        }
        if getattr(model, "preupdate_diagnostics_enabled", False):
            summaries = {}
            if self._preupdate_action_velocity_summary is not None:
                summaries["action_velocity"] = self._preupdate_action_velocity_summary
            result["preupdate_summaries"] = summaries
        return result

    def _replay_selected_steps(
        self,
        model,
        chains: torch.Tensor,
        cond: dict,
        step_per_sample: torch.Tensor,
        *,
        compute_entropy: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Replay one denoise transition per sample in one mixed-timestep batch."""
        device = chains.device
        bsize = chains.shape[0]
        num_steps = self.num_inference_timesteps
        steps = step_per_sample.to(device=device, dtype=torch.long).reshape(bsize)

        stochastic_steps = self.stochastic_denoise_step_count()
        if torch.any((steps < 0) | (steps >= stochastic_steps)):
            raise ValueError(f"denoise steps must be in [0, {stochastic_steps})")

        sample_ids = torch.arange(bsize, device=device)
        x_t_pre = chains[sample_ids, steps]
        x_t_next = chains[sample_ids, steps + 1]
        x_t_mean, x_t_std = self._step_mean_std(
            model, x_t_pre, steps, cond, num_steps, mode="train"
        )
        log_probs = get_logprob_norm(x_t_next, x_t_mean, x_t_std).unsqueeze(1)
        entropies = self._entropy(x_t_std).unsqueeze(1) if compute_entropy else None

        return log_probs, entropies

    @staticmethod
    def _entropy(sigma: torch.Tensor) -> torch.Tensor:
        """Differential entropy of a Gaussian; deterministic steps contribute 0."""
        mask = sigma == 0
        sigma_safe = torch.where(mask, torch.ones_like(sigma), sigma)
        ent = 0.5 * torch.log(2 * torch.pi * torch.e * sigma_safe**2)
        return torch.where(mask, torch.zeros_like(ent), ent)


def _value_input_dim_from_cond(cond: dict) -> int:
    """Pooled ``vl_embeds`` width (D) + flattened ``state_embeds`` width (S)."""
    return cond["vl_embeds"].shape[-1] + cond["state_embeds"].shape[-1]


def _apply_diagnostic_state_dict_overlay(
    model: nn.Module, overlay_path: str | Path
) -> tuple[int, int]:
    path = Path(overlay_path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"state_dict overlay must be a file: {path}")
    state_dict = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("state_dict overlay must contain a non-empty mapping")
    if not all(isinstance(key, str) for key in state_dict):
        raise ValueError("state_dict overlay keys must be strings")
    if not all(torch.is_tensor(value) for value in state_dict.values()):
        raise ValueError("state_dict overlay values must be tensors")

    model_keys = set(model.state_dict())
    has_value_head = hasattr(getattr(model, "rl_head", None), "value_head")
    ignored_keys = {
        key
        for key in state_dict
        if not has_value_head and key.startswith("rl_head.value_head")
    }
    unknown_keys = set(state_dict) - model_keys - ignored_keys
    if unknown_keys:
        first = sorted(unknown_keys)[0]
        raise ValueError(f"state_dict overlay has unknown model key: {first}")
    loadable = {
        key: value for key, value in state_dict.items() if key not in ignored_keys
    }
    if not loadable:
        raise ValueError("state_dict overlay has no loadable policy weights")
    incompatible = model.load_state_dict(loadable, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            "state_dict overlay produced unexpected model key: "
            f"{incompatible.unexpected_keys[0]}"
        )
    if incompatible.missing_keys:
        raise ValueError(
            f"state_dict overlay is missing model key: {incompatible.missing_keys[0]}"
        )
    return len(loadable), len(ignored_keys)


class GR00T_N2_ForRLActionPrediction(GrootN2, BasePolicy):
    """GR00T-N2 world model exposed as an RLinf PPO actor.

    The N2 analogue of
    ``gr00t_n1d6/gr00t_action_model.py``'s ``GR00T_N1_6_ForRLActionPrediction``.
    It subclasses :class:`GrootN2` (the world model) and :class:`BasePolicy`
    (RLinf's rollout/training contract) and drives the flow-SDE RL head
    (:class:`FlowMatchingActionHeadForN2RL`) for log-prob / value computation.

    The rollout/replay contract mirrors the gr00t head exactly so the existing
    embodied actor worker code path works unchanged:

    - ``predict_action_batch(env_obs, mode="train")`` runs the SDE denoise loop
      and returns ``(action, {"prev_logprobs", "prev_values", "forward_inputs"})``
      where ``forward_inputs`` carries the cached ``chains``/``denoise_inds`` plus
      the encoder inputs needed to recompute conditioning during replay.
    - ``predict_action_batch(env_obs, mode="eval")`` normally uses N2's
      DETERMINISTIC :meth:`GrootN2.predict` joint denoiser (Beta inference grid).
      Explicit unattested diagnostics can instead select the historical RLinf
      action-SDE behavior policy or native action-only denoising without replay
      bookkeeping.
    - ``default_forward(forward_inputs, ...)`` replays the cached ``chains`` via
      :meth:`FlowMatchingActionHeadForN2RL.replay` and returns float32
      ``{"logprobs", "prev_logprobs", "values", "entropy"}``.
    """

    config_class = GrootN2.config_class
    # Transformers 5 queries this class-level map during ``from_pretrained``;
    # the pinned canonical Groot base predates that attribute.
    all_tied_weights_keys: dict[str, str] = {}

    #: Embodiment tag used by the rollout obs converter. Set in
    #: ``get_model``/``build_tiny``; only ``"libero_sim"`` is wired today.
    obs_embodiment_tag: str = "libero_sim"
    #: N2 processor callable mapping the nested ``{video, state, language}`` obs
    #: dict to collated encoder inputs. Attached in ``get_model``/``build_tiny``.
    obs_processor: Optional[Any] = None
    #: Verified model-external prompt cache. It deliberately is not an nn.Module
    #: or buffer, so it never enters checkpoints or FSDP state.
    language_cache: Optional[N2LanguageCache] = None
    #: Verified formal artifact identity. ``None`` for non-formal training/tests.
    n2_parity_manifest: Optional[Any] = None
    #: Production models fail closed unless the formal manifest was verified.
    require_n2_parity_manifest: bool = True
    #: Evaluation policy. Non-joint modes are restricted to unattested
    #: diagnostics; formal evaluation always uses the joint N2 denoiser.
    eval_policy_mode: str = "joint"
    #: Optional evaluation-only state mask override. ``None`` preserves the
    #: rollout/replay mask; DreamDojo uses ``False`` so real LIBERO validation
    #: retains the PPO-A state conditioning while WM rollout remains masked.
    eval_mask_policy_state: Optional[bool] = None
    #: Paths used for one final recheck at the first formal prediction.
    formal_artifact_paths: Optional[tuple[Path, Path, Path]] = None
    _formal_first_inference_verified: bool = False
    #: Effective env action width exposed to the rollout worker / PPO loss. The
    #: head denoises the model's full padded ``max_action_dim`` (e.g. 128), but
    #: only ``effective_action_dim`` columns are environment actions. They are a
    #: prefix for LIBERO and the processor-derived ``policy_action_indices`` for
    #: YAM. Set in ``get_model``/``build_tiny``; ``None`` means "use the head's
    #: full denoise width" (back-compat default).
    effective_action_dim: Optional[int] = None
    #: Optional normalized-action column indices that correspond to the decoded
    #: environment action. YAM's physical 14D action follows two 9D EEF groups,
    #: so its PPO log-prob/entropy columns are 18..31 rather than the first 14.
    #: ``None`` retains the historical prefix behavior for other embodiments.
    policy_action_indices: Optional[tuple[int, ...]] = None
    #: Effective decoded action-plan horizon (temporal steps handed to the env).
    #: The head denoises the model's full ``action_horizon`` latent chunk (e.g.
    #: 40), but ``processor.decode_action`` trims it to the data horizon
    #: ``len(modality_configs[tag].action.delta_indices)`` (e.g. 16) — the env
    #: receives only those 16. This is the SAME source
    #: ``_decode_normalized_action`` trims to and equals the config
    #: ``num_action_chunks``. Reduced PPO log-prob / entropy use this horizon by
    #: default, or the shorter ``policy_control_horizon`` when configured. Set in
    #: ``get_model``/``build_tiny`` from the attached processor (falling back to
    #: ``cfg.num_action_chunks``); ``None`` means "use the head's full denoise
    #: horizon" (back-compat default).
    effective_horizon: Optional[int] = None
    #: Optional prefix of the decoded action plan that controls a world-model
    #: transition and therefore participates in PPO log-prob replay. ``None``
    #: means the complete ``effective_horizon``. YAM decodes 48 actions but uses
    #: the first 24 as WM controls (20 committed plus four speculative actions).
    policy_control_horizon: Optional[int] = None
    preupdate_diagnostics_enabled: bool = False

    def load_state_dict(self, state_dict, strict=True, assign=False):
        """Ignore training-only critic weights for a policy-only target."""
        rl_head = getattr(self, "rl_head", None)
        if not hasattr(rl_head, "value_head"):
            state_dict = {
                key: value
                for key, value in state_dict.items()
                if not key.startswith("rl_head.value_head")
            }
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def encode_video(self, videos: torch.Tensor) -> torch.Tensor:
        latents = super().encode_video(videos)
        if self.preupdate_diagnostics_enabled:
            self._preupdate_video_input_summary = _preupdate_tensor_summary(videos)
            self._preupdate_video_latent_summary = _preupdate_tensor_summary(latents)
        return latents

    def encode_action_conditioning(
        self,
        inputs: dict,
        *,
        train_conditioning: bool = False,
    ) -> dict:
        result = super().encode_action_conditioning(
            inputs,
            train_conditioning=train_conditioning,
        )
        if not self.preupdate_diagnostics_enabled:
            return result

        static_inputs = result["cond"]["static_inputs"]
        summaries = {
            "video_tokens": _preupdate_tensor_summary(static_inputs["video_tokens"]),
            "state_tokens": _preupdate_tensor_summary(static_inputs["state_tokens"]),
        }
        if hasattr(self, "_preupdate_video_input_summary"):
            summaries["video_input"] = self._preupdate_video_input_summary
        if hasattr(self, "_preupdate_video_latent_summary"):
            summaries["video_latent"] = self._preupdate_video_latent_summary
        result["preupdate_summaries"] = summaries
        return result

    def joint_denoise_action_policy(
        self,
        inputs: dict,
        *,
        action_initial: Optional[torch.Tensor],
        video_seeds: torch.Tensor,
        num_video_steps: int,
        num_action_steps: int,
        video_shift: float,
        action_transition_callback,
        train_conditioning: bool,
        replay_action_step: Optional[int] = None,
        uncached_interleaved: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run canonical joint video-action denoising with PPO action steps."""
        data = inputs.data if hasattr(inputs, "data") else inputs
        if "inputs" in data:
            data = data["inputs"]

        batch_size = int(data["images"].shape[0])
        if action_initial is not None and int(action_initial.shape[0]) != batch_size:
            raise ValueError("joint initial action batch must match the input batch")
        seeds = video_seeds.detach().cpu().reshape(-1).tolist()
        if len(seeds) != batch_size:
            raise ValueError("joint video seed count must match the action batch")

        outer = nullcontext() if train_conditioning else torch.no_grad()
        frozen_encoder = torch.no_grad() if train_conditioning else nullcontext()
        with outer:
            videos = self._preprocess_video(data["images"].to(self.device))
            with frozen_encoder:
                latents = self.encode_video(videos)
                prompt_embs, neg_prompt_embs = self._resolve_prompt_embeddings(data)

            num_cond_pixel = data.get(
                "num_cond_frames", torch.zeros(1, dtype=torch.long)
            )
            if isinstance(num_cond_pixel, torch.Tensor):
                if not torch.all(num_cond_pixel == num_cond_pixel[0]):
                    raise ValueError("num_cond_frames must be uniform across batch")
                num_cond_pixel = num_cond_pixel[0].item()
            num_cond_latent = self._pixel_to_latent_frames(int(num_cond_pixel))
            cond_latent = self._extract_cond_latents(latents, num_cond_latent)

            num_total_pixel = data.get("num_total_frames")
            if num_total_pixel is not None:
                if isinstance(num_total_pixel, torch.Tensor):
                    if not torch.all(num_total_pixel == num_total_pixel[0]):
                        raise ValueError(
                            "num_total_frames must be uniform across batch"
                        )
                    num_total_pixel = num_total_pixel[0].item()
                num_total_latent = self._pixel_to_latent_frames(int(num_total_pixel))
            else:
                num_total_latent = latents.shape[2] // self.max_n_cameras
            num_gen_latent = num_total_latent - num_cond_latent
            if num_gen_latent <= 0:
                raise ValueError("joint denoise requires future video latents")

            detach_value_input = train_conditioning and self.rl_head.rl_config.get(
                "detach_critic_input", False
            )
            value_context = torch.no_grad() if detach_value_input else nullcontext()
            with value_context:
                value_cond = self._build_action_cond_bundle(
                    data, cond_latent, prompt_embs, neg_prompt_embs
                )
            state_tokens = value_cond["state_tokens"]

            def apply_action_transition(transition):
                action_next = action_transition_callback(
                    transition["action_latents"],
                    transition["action_velocity"],
                    transition["step_index"],
                )
                return action_next.to(
                    dtype=transition["formal_next_action_latents"].dtype
                )

            joint_denoise_kwargs = {
                "data": data,
                "cond_latent": cond_latent,
                "prompt_embs": prompt_embs,
                "neg_prompt_embs": neg_prompt_embs,
                "num_gen_latent": num_gen_latent,
                "num_steps": num_video_steps,
                "video_guidance_scale": 1.0,
                "action_guidance_scale": 1.0,
                "shift": video_shift,
                "seed": seeds,
                "initial_action_latents": action_initial,
                "num_action_steps": num_action_steps,
                "use_kv_cache": not uncached_interleaved,
                "action_transition_callback": apply_action_transition,
                "replay_action_step": replay_action_step,
            }
            if uncached_interleaved:
                joint_denoise_kwargs["uncached_interleaved"] = True
            result = self.run_joint_denoise(**joint_denoise_kwargs)
            action = result["action_pred"]

        return action, {
            "vl_embeds": prompt_embs,
            "state_embeds": state_tokens.reshape(batch_size, -1),
            "cond": value_cond,
        }

    # ─── construction ──────────────────────────────────────────────────────────

    def _attach_rl_head(
        self,
        rl_head_config: dict[str, Any],
        probe_inputs: Optional[dict] = None,
    ) -> None:
        """Build + attach the flow-RL head and (optionally) value head.

        The value-head input width is probed from a forward pass of
        :meth:`encode_action_conditioning` so it matches the pooled
        ``vl_embeds``/``state_embeds`` widths exactly. ``probe_inputs`` lets the
        offline tiny build supply a compatible batch; otherwise a synthetic
        single-sample batch is used.
        """
        rl_head_config = dict(rl_head_config)
        value_input_dim = None
        value_text_dim = None
        value_video_dim = None
        if rl_head_config.get("add_value_head", True):
            value_dims = self._probe_value_input_dim(
                probe_inputs,
                include_visual_dims=rl_head_config.get("value_use_video_tokens", False),
            )
            if isinstance(value_dims, tuple):
                value_input_dim, value_text_dim, value_video_dim = value_dims
            else:
                value_input_dim = value_dims
        self.rl_head = FlowMatchingActionHeadForN2RL(
            self.config,
            rl_head_config,
            value_input_dim=value_input_dim,
            value_text_dim=value_text_dim,
            value_video_dim=value_video_dim,
        ).float()

    def set_training_seed(self, seed: int) -> None:
        """Reset only the stochastic RL rollout stream."""
        self.rl_head.set_training_seed(seed)

    def set_evaluation_seed(self, seed: int) -> None:
        """Reset only the stochastic evaluation stream."""
        self.rl_head.set_evaluation_seed(seed)

    def _probe_value_input_dim(
        self,
        probe_inputs: Optional[dict] = None,
        *,
        include_visual_dims: bool = False,
    ) -> int | tuple[int, int, int]:
        """Run conditioning once to size the value head from real cond widths."""
        if probe_inputs is None:
            ac = getattr(self.config, "action_cfg", None) or {}
            device = self.device
            probe_inputs = {
                "images": torch.zeros(
                    1, 2, 16, 16, 3, dtype=torch.uint8, device=device
                ),
                "text": torch.zeros(1, 1, dtype=torch.long, device=device),
                "state": torch.zeros(1, 2, ac.get("max_state_dim", 64), device=device),
                "embodiment_id": torch.zeros(1, dtype=torch.long, device=device),
                "num_cond_frames": torch.ones(1, dtype=torch.long, device=device),
                "num_total_frames": torch.full(
                    (1,), 5, dtype=torch.long, device=device
                ),
            }
        if self.language_cache is not None:
            probe_inputs = self._materialize_cached_language(probe_inputs)
        # The shape-only probe runs before FSDP mixed precision is active. N2's
        # frozen encoders emit bf16 features even when fp32 master weights are
        # requested, so emulate the eventual mixed-precision forward here.
        device_type = self.device.type
        autocast = (
            torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
            if device_type in {"cpu", "cuda"}
            else nullcontext()
        )
        with torch.no_grad(), autocast:
            cond = self.encode_action_conditioning(probe_inputs)
        value_input_dim = _value_input_dim_from_cond(cond)
        if not include_visual_dims:
            return value_input_dim
        video_tokens = cond["cond"]["static_inputs"]["video_tokens"]
        return (
            value_input_dim,
            cond["vl_embeds"].shape[-1],
            video_tokens.shape[-1],
        )

    # ─── RLinf BasePolicy contract ───────────────────────────────────────────────

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type == ForwardType.DEFAULT:
            return self.default_forward(**kwargs)
        elif forward_type == ForwardType.SFT:
            return self.sft_forward(**kwargs)
        raise NotImplementedError(f"Unsupported forward_type: {forward_type}")

    def gradient_checkpointing_enable(
        self, gradient_checkpointing_kwargs: Optional[dict[str, Any]] = None
    ) -> None:
        """Enable activation checkpointing on the trainable Cosmos DiT.

        The FSDP model manager calls this (with the RL config's
        ``actor.fsdp_config.gradient_checkpointing=True``) on the wrapped policy.
        ``GrootN2`` is a ``PreTrainedModel``, so it inherits HuggingFace's generic
        ``gradient_checkpointing_enable``, but the Cosmos DiT
        (:class:`CosmosTransformer3DModel`) gates checkpointing on its OWN
        ``self.gradient_checkpointing`` flag, which HF's generic path never sets.
        Without this override the flag is a silent no-op: during ``replay`` the DiT
        runs ``num_inference_timesteps`` full grad-enabled forwards
        (:meth:`FlowMatchingActionHeadForN2RL._step_mean_std` ->
        ``model.action_velocity``) and retains every transformer layer's
        activations for the joint backward -> the ~16 GiB single allocation that
        OOMs the actor backward. Forwarding to the DiT's
        ``enable_gradient_checkpointing`` makes each block recompute in backward
        (``torch.utils.checkpoint``, ``use_reentrant=False`` in the DiT), trading
        compute for the activation memory.
        """
        checkpointed_layers = self.rl_head.rl_config.get(
            "gradient_checkpointing_layers"
        )
        if checkpointed_layers is None:
            self.transformer.enable_gradient_checkpointing()
        else:
            self.transformer.enable_gradient_checkpointing(checkpointed_layers)

    def gradient_checkpointing_disable(self) -> None:
        """Inverse of :meth:`gradient_checkpointing_enable`."""
        self.transformer.gradient_checkpointing = False

    @torch.no_grad()
    def predict_action_batch(
        self,
        env_obs: dict,
        mode: Literal["train", "eval"] = "train",
        **kwargs,
    ) -> tuple[Any, dict]:
        """Produce an action batch for rollout (train) or evaluation (eval).

        ``env_obs`` is the RAW LIBERO rollout obs the env publishes
        (``main_images``/``wrist_images``/``states``/``task_descriptions``). The
        obs->processor bridge lives HERE (mirroring how the gr00t N1.x wrapper
        owns conversion inside ``predict_action_batch``) so the rollout worker
        stays model-agnostic: this method converts the obs into N2's nested
        ``{video, state, language}`` schema and runs the attached N2 processor to
        produce the collated encoder inputs the conditioning path consumes
        (``images``/``text``/``state``/``embodiment_id``/``num_cond_frames``/
        ``num_total_frames``), then drives the SDE head (train) or N2's
        deterministic ``predict()`` (eval).

        For backward compatibility with callers that already pass collated
        encoder inputs (e.g. the value-head probe), ``env_obs`` is used as-is when
        no processor is attached or when it already looks collated.
        """
        if (
            mode == "eval"
            and self.eval_policy_mode != "joint"
            and self.require_n2_parity_manifest
        ):
            raise RuntimeError(
                "non-joint eval is restricted to explicit unattested diagnostics"
            )
        formal_eval = mode == "eval" and self.require_n2_parity_manifest
        if formal_eval and not self._is_raw_env_obs(env_obs):
            raise ValueError("formal N2 eval requires canonical raw env observations")
        model_inputs = self._build_model_inputs(
            env_obs,
            mask_policy_state=(
                self.eval_mask_policy_state if mode == "eval" else None
            ),
        )
        if formal_eval:
            model_inputs = self._bind_formal_language_identity(
                model_inputs, env_obs["task_descriptions"]
            )
        # The genuine ``processor.decode_action`` (action UN-normalization) needs
        # the per-DOF reference state for any RELATIVE action group (absolute
        # groups ignore it). Build it from the RAW rollout state BEFORE the
        # collation drops it, so train/eval can hand the env a sim-ready action.
        decode_state = self._build_decode_state(env_obs)
        if mode == "eval":
            if self.eval_policy_mode in {
                "rlinf_action_sde",
                "joint_rlinf_action_sde",
            }:
                return self._predict_rlinf_action_sde_eval(
                    model_inputs, decode_state, **kwargs
                )
            return self._predict_eval(
                model_inputs,
                decode_state,
                joint_denoise=self.eval_policy_mode == "joint",
                **kwargs,
            )
        return self._predict_train(model_inputs, decode_state, **kwargs)

    def _build_model_inputs(
        self,
        env_obs: dict,
        *,
        mask_policy_state: bool | None = None,
    ) -> dict:
        """Bridge RAW rollout obs -> collated N2 encoder inputs.

        Converts the LIBERO rollout obs into N2's nested observation schema via
        :func:`convert_rollout_env_obs`, then runs the attached N2 processor
        (:attr:`obs_processor`) to collate/tokenize and split the monolithic
        state into the per-DOF ``libero_sim`` modality keys. When no processor is
        attached or ``env_obs`` is already collated, ``env_obs`` is returned
        unchanged.
        """
        if self.obs_processor is None or not self._is_raw_env_obs(env_obs):
            return env_obs
        from rlinf.data.datasets.n2.data_transforms import convert_rollout_env_obs

        task_descriptions = env_obs.get("task_descriptions")
        is_state_free_yam = self.obs_embodiment_tag == YAM_DOJO_EMBODIMENT_TAG
        if is_state_free_yam and mask_policy_state is False:
            raise ValueError("state-free YAM N2 forbids policy state conditioning")
        if is_state_free_yam:
            mask_policy_state = True
        nested = convert_rollout_env_obs(
            self.obs_embodiment_tag,
            env_obs,
            observation_codec="h264" if is_state_free_yam else "raw",
        )
        if mask_policy_state is None:
            model_inputs = self.obs_processor(nested)
        else:
            model_inputs = self.obs_processor(
                nested,
                mask_policy_state=mask_policy_state,
            )
        model_inputs = self._add_action_rng_identity(model_inputs, env_obs)
        if self.language_cache is None:
            return model_inputs
        if task_descriptions is None:
            raise KeyError("raw N2 cache-mode observations require task_descriptions")
        return self._add_language_cache_ids(model_inputs, task_descriptions)

    @staticmethod
    def _add_action_rng_identity(model_inputs: Any, env_obs: dict[str, Any]) -> Any:
        present = [key in env_obs for key in _ACTION_RNG_INPUT_KEYS]
        if not any(present):
            return model_inputs
        if not all(present):
            missing = [
                key
                for key, is_present in zip(_ACTION_RNG_INPUT_KEYS, present, strict=True)
                if not is_present
            ]
            raise ValueError(f"incomplete N2 action RNG identity: {missing}")

        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if not isinstance(data, dict):
            raise TypeError("N2 processor output must be a mapping")
        copied = dict(data)
        if "inputs" in copied:
            if not isinstance(copied["inputs"], dict):
                raise TypeError("N2 processor inputs payload must be a mapping")
            payload = dict(copied["inputs"])
            copied["inputs"] = payload
        else:
            payload = copied
        for key in _ACTION_RNG_INPUT_KEYS:
            value = env_obs[key]
            if not isinstance(value, torch.Tensor):
                raise TypeError(f"N2 action RNG identity {key!r} must be a tensor")
            payload[key] = value
        if _ACTION_RNG_REPLICA_ID in env_obs:
            value = env_obs[_ACTION_RNG_REPLICA_ID]
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"N2 action RNG identity {_ACTION_RNG_REPLICA_ID!r} must be a tensor"
                )
            payload[_ACTION_RNG_REPLICA_ID] = value
        return copied

    def _add_language_cache_ids(
        self, model_inputs: Any, task_descriptions: Any
    ) -> dict:
        """Replace processor text tokens with exact cache IDs on a shallow copy."""
        if self.language_cache is None:
            raise RuntimeError("language cache is not attached")
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if not isinstance(data, dict):
            raise TypeError("N2 processor output must be a mapping")
        copied = dict(data)
        if "inputs" in copied:
            if not isinstance(copied["inputs"], dict):
                raise TypeError("N2 processor inputs payload must be a mapping")
            payload = dict(copied["inputs"])
            copied["inputs"] = payload
        else:
            payload = copied

        payload.pop("text", None)
        payload.pop("text_negative", None)
        positive_ids = self.language_cache.ids_for_texts(task_descriptions)
        payload["language_cache_ids"] = positive_ids
        payload["negative_language_cache_ids"] = torch.full_like(
            positive_ids,
            self.language_cache.null_cache_id,
        )
        return copied

    def _materialize_cached_language(self, model_inputs: Any) -> dict:
        """Select prompt tensors for one immediate forward without mutating IDs."""
        if self.language_cache is None:
            raise RuntimeError("language cache is not attached")
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if not isinstance(data, dict):
            raise TypeError("N2 model inputs must be a mapping")
        if "inputs" in data:
            if not isinstance(data["inputs"], dict):
                raise TypeError("N2 inputs payload must be a mapping")
            data = data["inputs"]
        materialized = dict(data)
        materialized["prompt_embs"] = self.language_cache.select(
            materialized["language_cache_ids"], self.device
        )
        # This policy fixes both guidance scales at 1.0, so the verified
        # negative cache IDs are checked but their unused embeddings stay on CPU.
        materialized["language_cache_manifest_sha256"] = (
            self.language_cache.manifest_sha256
        )
        return materialized

    def _bind_formal_language_identity(
        self, model_inputs: Any, task_descriptions: Any
    ) -> dict:
        """Bind raw task prompts to cache IDs for one formal prediction."""
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if not isinstance(data, dict):
            raise TypeError("N2 model inputs must be a mapping")
        copied = dict(data)
        if "inputs" in copied:
            if not isinstance(copied["inputs"], dict):
                raise TypeError("N2 inputs payload must be a mapping")
            payload = dict(copied["inputs"])
            copied["inputs"] = payload
        else:
            payload = copied
        payload["formal_task_prompts"] = tuple(str(text) for text in task_descriptions)
        return copied

    def _validate_formal_language_identity(self, model_inputs: Any) -> None:
        """Require exact positive prompt IDs and the unique null negative ID."""
        if self.language_cache is None:
            raise RuntimeError("language cache is not attached")
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if isinstance(data, dict) and "inputs" in data:
            data = data["inputs"]
        if not isinstance(data, dict):
            raise TypeError("N2 inputs payload must be a mapping")
        prompts = data.get("formal_task_prompts")
        if not isinstance(prompts, tuple):
            raise RuntimeError("formal language cache prompt identity is missing")
        expected = self.language_cache.ids_for_texts(prompts)
        positive = data.get("language_cache_ids")
        if not isinstance(positive, torch.Tensor) or not torch.equal(
            positive.cpu(), expected
        ):
            raise RuntimeError("formal language cache prompt identity does not match")
        negative = data.get("negative_language_cache_ids")
        if not isinstance(negative, torch.Tensor) or not torch.equal(
            negative.cpu(), torch.full_like(expected, self.language_cache.null_cache_id)
        ):
            raise RuntimeError("formal language cache negative identity does not match")

    @staticmethod
    def _is_raw_env_obs(env_obs: dict) -> bool:
        """True for raw LIBERO or four-view YAM rollout observations."""
        return "main_images" in env_obs or "top_images" in env_obs

    def _build_decode_state(self, env_obs: dict) -> Optional[dict]:
        """Per-DOF reference state for ``decode_action`` (None when unavailable).

        ``processor.decode_action`` only consults ``state`` for RELATIVE action
        groups (to convert relative -> absolute); for libero_sim every group is
        ABSOLUTE so the value is unused but the per-DOF dict keeps the decode
        path embodiment-agnostic. The raw rollout state is the monolithic
        ``(B, D)`` vector under ``"states"``; split it into the per-DOF
        ``libero_sim`` keys using the SAME column widths the obs processor uses,
        shaped ``(B, T_state=1, width)`` as ``decode_action`` expects.
        """
        if self.obs_processor is None or not self._is_raw_env_obs(env_obs):
            return None
        widths = getattr(self.obs_processor, "_state_dof_widths", None)
        if widths is None:
            return None
        import numpy as np

        states = env_obs.get("states")
        if states is None:
            return None
        if isinstance(states, torch.Tensor):
            states = states.detach().cpu().float().numpy()
        states = np.asarray(states, dtype=np.float32)
        if states.ndim == 1:
            states = states[None, :]
        if self.obs_embodiment_tag == YAM_DOJO_EMBODIMENT_TAG:
            if states.ndim != 2 or states.shape[-1] != 14:
                raise ValueError(
                    "YAM decode reference must have shape (batch, 14) in "
                    "[gripper_L, gripper_R, joint_L(6), joint_R(6)] order"
                )
            return {
                "gripper_pos_obs_left": states[:, None, 0:1],
                "gripper_pos_obs_right": states[:, None, 1:2],
                "joint_pos_obs_left": states[:, None, 2:8],
                "joint_pos_obs_right": states[:, None, 8:14],
            }
        from rlinf.models.embodiment.n2._constants import LIBERO_SIM_STATE_DOF_KEYS

        decode_state: dict = {}
        offset = 0
        for key, width in zip(LIBERO_SIM_STATE_DOF_KEYS, widths):
            decode_state[key] = states[:, None, offset : offset + width]
            offset += width
        return decode_state

    def _decode_normalized_action(
        self, normalized_action: torch.Tensor, decode_state: Optional[dict]
    ) -> torch.Tensor:
        """UN-normalize a padded ``action_pred`` into the sim-ready action.

        Mirrors ``Gr00tN2Policy._get_action`` / ``gr00t_n1d6``'s
        ``_get_unnormalized_action``: run the genuine
        ``processor.decode_action`` (trim-to-horizon + per-DOF split +
        min-max / mean-std un-normalization + relative->absolute) on the model's
        NORMALIZED ``action_pred``, then re-concat the per-DOF groups into a
        single ``(B, horizon, effective_action_dim)`` tensor in the embodiment's
        action modality order. The returned action is in real action units (the
        env convention), NOT normalized space.

        When no decode-capable processor is attached (offline tests use a stub;
        pre-collated callers pass no processor) the action is returned trimmed
        but otherwise unchanged so the offline path keeps working.
        """
        processor = getattr(self.obs_processor, "_processor", None)
        if processor is None or not hasattr(processor, "decode_action"):
            return self._trim_action(normalized_action.float())

        import numpy as np
        from groot.core.data import schema

        emb_tag = schema.EmbodimentTag(self.obs_embodiment_tag)
        normalized_np = normalized_action.detach().float().cpu().numpy()
        configured_action_keys = processor.get_modality_configs()[emb_tag.value][
            "action"
        ].modality_keys
        if emb_tag.value == YAM_DOJO_EMBODIMENT_TAG:
            missing = set(YAM_DOJO_ABSOLUTE_ACTION_KEYS) - set(
                configured_action_keys
            )
            if missing:
                raise RuntimeError(
                    "YAM processor is missing DreamDojo action keys: "
                    f"{sorted(missing)}"
                )
            action_keys = YAM_DOJO_ABSOLUTE_ACTION_KEYS
            decoded = processor.decode_action(
                normalized_np,
                emb_tag,
                decode_state,
                action_keys=action_keys,
            )
        else:
            action_keys = configured_action_keys
            decoded = processor.decode_action(normalized_np, emb_tag, decode_state)
        cols = [np.asarray(decoded[key], dtype=np.float32) for key in action_keys]
        action = np.concatenate(cols, axis=-1)  # (B, horizon, sum(joint_dims))
        out = torch.from_numpy(action).to(device=normalized_action.device)
        return self._trim_action(out)

    def _predict_train(
        self, env_obs: dict, decode_state: Optional[dict] = None, **kwargs
    ) -> tuple[torch.Tensor, dict]:
        """SDE rollout: run the flow-RL head, cache the chains for replay.

        Cluster-risk mitigation: the bf16 train rollout intermittently emits
        non-finite (NaN/inf) actions or log-probs from a transient kernel issue.
        Re-running the denoise loop re-samples the SDE noise and almost always
        recovers, so we retry a small, configurable number of times before
        surfacing the failure. Each retry is logged so a long run leaves a trace.

        The action RETURNED to the env is UN-normalized (sim-ready, real action
        units) via the genuine ``processor.decode_action`` — mirroring
        ``gr00t_n1d6``'s ``predict_action_batch`` which returns the unnormalized
        action while ``result`` carries the NORMALIZED RL bookkeeping. The cached
        ``chains`` / ``prev_logprobs`` stay in the model's normalized denoise
        space so the PPO log-prob round-trip (rollout vs replay) is unchanged.
        """
        rollout_inputs = (
            self._materialize_cached_language(env_obs)
            if self.language_cache is not None
            else env_obs
        )
        action, rl = self._rollout_with_nan_guard(
            rollout_inputs,
            compute_values=bool(kwargs.pop("compute_values", True)),
        )
        forward_inputs = {
            "chains": rl["chains"],
            "denoise_inds": rl["denoise_inds"],
            **self._flatten_encoder_inputs(env_obs),
        }
        if "joint_video_seeds" in rl:
            forward_inputs["joint_video_seeds"] = rl["joint_video_seeds"]
        if _JOINT_ACTION_SAMPLE_SEEDS in rl:
            forward_inputs[_JOINT_ACTION_SAMPLE_SEEDS] = rl[_JOINT_ACTION_SAMPLE_SEEDS]
        for name, summary in rl.get("preupdate_summaries", {}).items():
            forward_inputs[f"__preupdate_rollout_{name}"] = summary
        result = {
            "prev_logprobs": rl["prev_logprobs"],
            "prev_values": rl["prev_values"],
            "forward_inputs": forward_inputs,
        }
        return self._decode_normalized_action(action.float(), decode_state), result

    @staticmethod
    def _flatten_encoder_inputs(model_inputs: Any) -> dict[str, torch.Tensor]:
        """Flatten the collated N2 encoder inputs to a flat dict of tensors.

        The cached ``forward_inputs`` round-trips through RLinf's trajectory data
        plane (``stack/cat/split_*`` and a ``.cpu()`` pass in
        ``Trajectory.to_trajectory``), which assumes a flat dict of batched
        tensors. The N2 processor instead returns a ``BatchFeature``/dict whose
        payload sits under an ``"inputs"`` sub-dict and carries non-tensor
        bookkeeping (e.g. ``step_data_id``, a list). We hoist the ``"inputs"``
        payload to the top level and keep only tensor values; the dropped
        metadata is not read by :meth:`encode_action_conditioning`, and a flat
        (un-nested) dict is consumed identically by it (it only unwraps an
        ``"inputs"`` key if present). This preserves the rollout/replay log-prob
        round-trip while keeping ``forward_inputs`` plumbing-safe.
        """
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if (
            isinstance(data, dict)
            and "inputs" in data
            and isinstance(data["inputs"], dict)
        ):
            data = data["inputs"]
        return {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}

    @staticmethod
    def _rl_outputs_finite(action: torch.Tensor, rl: dict) -> bool:
        """True iff the rollout action + RL bookkeeping are all finite."""
        tensors = [action, rl.get("prev_logprobs"), rl.get("prev_values")]
        return all(t is None or torch.isfinite(t).all() for t in tensors)

    def _rollout_with_nan_guard(
        self,
        env_obs: dict,
        *,
        mode: str = "train",
        compute_values: bool = True,
    ) -> tuple[torch.Tensor, dict]:
        """Run the SDE rollout, retrying on transient non-finite bf16 outputs.

        Returns the first finite ``(action, rl)`` pair. Re-running the denoise
        loop re-samples the SDE noise and almost always recovers from the
        transient bf16 kernel NaN.

        If EVERY attempt is non-finite we fail fast (raise) instead of
        fabricating a sample. ``action`` / ``prev_logprobs`` / ``prev_values`` /
        ``chains`` jointly describe ONE behavior-policy sample: replay recomputes
        the old log-prob from the cached ``chains``, so independently
        ``nan_to_num``-ing them (the old behavior) desynchronizes the
        replay-chain <-> old-logprob correspondence and corrupts the PPO ratio
        for that step (``nan_to_num`` also maps ±inf to ±max-finite, not the
        "zeros" the log claimed). The rollout worker has no per-sample
        ``loss_mask`` at this point (the mask is derived later, on the actor,
        from trajectory ``dones``; ``RolloutResult`` carries no per-sample mask
        field), so there is no clean exclusion point here — fail fast and let the
        operator surface the underlying kernel issue rather than silently train
        on corrupted bookkeeping.
        """
        action = rl = None
        for attempt in range(_ROLLOUT_NAN_RETRIES + 1):
            action, rl = self.rl_head.get_rl_action(
                self, env_obs, mode=mode, compute_values=compute_values
            )
            if self._rl_outputs_finite(action, rl):
                if attempt:
                    logger.warning(
                        "N2 rollout recovered from non-finite output after %d retr%s.",
                        attempt,
                        "y" if attempt == 1 else "ies",
                    )
                return action, rl
            logger.warning(
                "N2 rollout produced non-finite action/logprobs/values "
                "(attempt %d/%d); re-sampling the denoise noise.",
                attempt + 1,
                _ROLLOUT_NAN_RETRIES + 1,
            )

        raise RuntimeError(
            f"N2 rollout still produced non-finite action/logprobs/values after "
            f"{_ROLLOUT_NAN_RETRIES} retries. The action, prev_logprobs, "
            "prev_values and chains must jointly describe one behavior-policy "
            "sample, so they cannot be sanitized independently without "
            "corrupting the PPO replay-ratio for this step. Failing fast instead "
            "of fabricating an inconsistent sample. Increase "
            "N2_ROLLOUT_NAN_RETRIES if these NaNs are transient, or investigate "
            "the underlying bf16 kernel issue."
        )

    def _trim_action(self, action: torch.Tensor) -> torch.Tensor:
        """Trim a padded action to the processor-decoded horizon and width."""
        if self.effective_horizon is not None:
            action = action[:, : self.effective_horizon]
        if self.effective_action_dim is None:
            return action
        return action[..., : self.effective_action_dim]

    def _select_policy_action_dims(self, value: torch.Tensor) -> torch.Tensor:
        """Select the normalized columns represented by the decoded env action."""
        if self.policy_action_indices is not None:
            if not self.policy_action_indices:
                raise RuntimeError("policy action indices must not be empty")
            if min(self.policy_action_indices) < 0 or max(
                self.policy_action_indices
            ) >= value.shape[-1]:
                raise RuntimeError(
                    "policy action indices are outside the N2 action tensor"
                )
            indices = torch.tensor(
                self.policy_action_indices,
                dtype=torch.long,
                device=value.device,
            )
            return value.index_select(-1, indices)
        if self.effective_action_dim is None:
            return value
        return value[..., : self.effective_action_dim]

    def _trim_reduced_to_policy_control(
        self, reduced: torch.Tensor
    ) -> torch.Tensor:
        """Trim reduced ``[B, T, A]`` values to policy-controlled actions.

        Applies the same two trims ``processor.decode_action`` applies to the
        action it hands the env (see :meth:`_decode_normalized_action`):

        - the TEMPORAL trim ``[:, :H]`` where ``H = policy_control_horizon``
          when configured, otherwise the decoded ``effective_horizon``. YAM uses
          24 controls even though only the first 20 are physically committed.
        - the action-DIM selection given by ``policy_action_indices`` when set;
          otherwise the historical ``[..., :A_eff]`` prefix where ``A_eff =
          effective_action_dim`` (the real env action columns, e.g. 7).

        ``None`` for either bound means "no trim on that axis" (back-compat for
        the offline tiny build, which leaves both unset). The SAME trim is applied
        to rollout ``prev_logprobs`` and replay ``logprobs`` (both route through
        :meth:`_reduce_logprobs`) and to the entropy, so the rollout/replay
        round-trip equality holds exactly on the trimmed tensors.
        """
        horizon = self.policy_control_horizon
        if horizon is None:
            horizon = self.effective_horizon
        if horizon is not None:
            reduced = reduced[:, :horizon]
        return self._select_policy_action_dims(reduced)

    def _predict_rlinf_action_sde_eval(
        self, env_obs: dict, decode_state: Optional[dict] = None, **kwargs
    ) -> tuple[torch.Tensor, dict]:
        """Evaluate the historical P4 stochastic action-SDE behavior policy."""
        if kwargs:
            raise TypeError("RLinf action-SDE eval settings cannot be overridden")
        if self.require_n2_parity_manifest:
            raise RuntimeError(
                "rlinf_action_sde eval is restricted to explicit unattested diagnostics"
            )
        if self.language_cache is None:
            raise RuntimeError(
                "RLinf action-SDE eval requires an offline language cache"
            )
        rollout_inputs = self._materialize_cached_language(env_obs)
        rollout_mode = (
            "eval"
            if self.rl_head.rl_config.get("joint_fixed_action_seed", False)
            or self.rl_head.rl_config.get("joint_stateless_chunk_rng", False)
            else "train"
        )
        action, _ = self._rollout_with_nan_guard(
            rollout_inputs,
            mode=rollout_mode,
            compute_values=False,
        )
        decoded = self._decode_normalized_action(action.float(), decode_state)
        return decoded, {"forward_inputs": {}}

    def _predict_eval(
        self,
        env_obs: dict,
        decode_state: Optional[dict] = None,
        *,
        joint_denoise: bool = True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict]:
        """Deterministic eval: N2's Beta-grid ``predict()`` denoiser, no SDE.

        Mirrors how the gr00t wrapper returns its eval result: the action with an
        empty result dict (no ``chains``/``denoise_inds``/``prev_*``), so the
        rollout worker never tries to replay an SDE trajectory for eval.

        ``GrootN2.predict`` returns ``action_pred`` in the model's NORMALIZED
        action space; the env expects real action units. We therefore run the
        genuine ``processor.decode_action`` (un-normalization) exactly as the
        canonical ``Gr00tN2Policy._get_action`` does, so the eval action matches
        the proven-correct deployment path. (Without this the action stays in
        [-1, 1] normalized space — rotations ~3-4x too large and the gripper in
        the wrong convention — which scores 0% closed-loop.)
        """
        if kwargs:
            raise TypeError("formal N2 eval predict settings cannot be overridden")
        if self.require_n2_parity_manifest and self.n2_parity_manifest is None:
            raise RuntimeError("formal N2 eval requires a verified parity manifest")
        if self.language_cache is None:
            raise RuntimeError(
                "formal N2 eval requires a verified offline language cache"
            )
        formal = self.n2_parity_manifest is not None
        num_video_steps = 2
        joint_video_seed = int(self.rl_head.rl_config["joint_video_seed"])
        if joint_denoise and self.rl_head.rl_config.get("joint_denoise_rollout", False):
            num_video_steps = int(self.rl_head.rl_config["joint_num_video_steps"])
        if formal and num_video_steps != 2:
            raise RuntimeError("formal N2 parity-v1 requires two video denoise steps")
        if formal and joint_video_seed != 42:
            raise RuntimeError("formal N2 parity-v1 requires joint video seed 42")
        if formal:
            self._reverify_first_formal_inference()
            self._validate_formal_language_identity(env_obs)
        predict_inputs = self._materialize_cached_language(env_obs)
        predict_inputs.pop("formal_task_prompts", None)
        cache_identity = predict_inputs.pop("language_cache_manifest_sha256", None)
        if cache_identity != self.language_cache.manifest_sha256:
            raise RuntimeError("materialized language cache identity does not match")
        if "prompt_embs" not in predict_inputs:
            raise RuntimeError("formal N2 eval requires materialized prompt embeddings")
        batch_size = self._infer_input_batch_size(predict_inputs)
        predict_kwargs = {
            "num_action_steps": 4,
            "num_video_steps": num_video_steps,
            "video_guidance_scale": 1.0,
            "action_guidance_scale": 1.0,
            "shift": 5.0,
            "seed": [joint_video_seed] * batch_size,
            "predict_video": False,
            "joint_denoise": joint_denoise,
            "kv_cache_cond": True,
        }
        out = self.predict(predict_inputs, **predict_kwargs)
        normalized_action = out["action_pred"].float()
        if formal and (
            normalized_action.ndim != 3
            or tuple(normalized_action.shape[:2]) != (batch_size, 40)
            or normalized_action.shape[2] < 7
        ):
            raise ValueError(
                f"normalized action shape {tuple(normalized_action.shape)} must be "
                f"(B,40,D>=7) with B={batch_size}"
            )
        action = self._decode_normalized_action(normalized_action, decode_state)
        if formal and tuple(action.shape) != (batch_size, 16, 7):
            raise ValueError(
                f"decoded action shape {tuple(action.shape)} must be "
                f"({batch_size},16,7)"
            )
        return action, {"forward_inputs": {}}

    def _reverify_first_formal_inference(self) -> None:
        """Close the construction-to-first-predict artifact mutation window."""
        if self._formal_first_inference_verified or self.formal_artifact_paths is None:
            return
        protocol_path, cache_path, checkpoint_root = self.formal_artifact_paths
        reverify_n2_parity_artifacts(
            self.n2_parity_manifest,
            protocol_manifest_path=protocol_path,
            cache_manifest_path=cache_path,
            checkpoint_root=checkpoint_root,
        )
        self._formal_first_inference_verified = True

    @staticmethod
    def _infer_input_batch_size(model_inputs: Any) -> int:
        data = model_inputs.data if hasattr(model_inputs, "data") else model_inputs
        if isinstance(data, dict) and "inputs" in data:
            data = data["inputs"]
        images = data["images"]
        return int(images.shape[0])

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = True,
        compute_entropy: bool = False,
        compute_values: bool = True,
        **kwargs,
    ) -> dict[str, Any]:
        """Training replay: recompute log-probs / values from cached chains.

        Replays the SDE trajectory cached in ``forward_inputs['chains']`` at the
        same ``denoise_inds`` via :meth:`FlowMatchingActionHeadForN2RL.replay`,
        guaranteeing the recomputed ``logprobs`` match the rollout
        ``prev_logprobs`` bit-for-bit (up to fp tolerance). Carries
        ``prev_logprobs``/``prev_values`` through from kwargs so the actor can
        clip. All returned tensors are float32.
        """
        chains = forward_inputs["chains"]
        denoise_inds = forward_inputs["denoise_inds"]
        joint_video_seeds = forward_inputs.get("joint_video_seeds")
        encoder_inputs = _replay_encoder_inputs(forward_inputs)
        if self.language_cache is not None:
            encoder_inputs = self._materialize_cached_language(encoder_inputs)

        k_ratio_mode = kwargs.get("k_ratio_mode") or self.rl_head.rl_config.get(
            "k_ratio_mode", None
        )
        selected_denoise_inds = None
        if k_ratio_mode == "onestep_denoise_log":
            selected_denoise_inds = self._sample_one_denoise_ind(
                chains,
                selected_denoise_step=kwargs.get("selected_denoise_step"),
            )
        elif kwargs.get("selected_denoise_step") is not None:
            raise ValueError(
                "selected_denoise_step requires k_ratio_mode=onestep_denoise_log"
            )

        out = self.rl_head.replay(
            self,
            encoder_inputs,
            chains=chains,
            denoise_inds=denoise_inds,
            joint_video_seeds=joint_video_seeds,
            selected_denoise_inds=selected_denoise_inds,
            stochastic_steps_only=k_ratio_mode == "per_step",
            compute_values=compute_values,
            compute_entropy=compute_entropy,
        )

        prev_logprobs = kwargs.get("prev_logprobs")
        raw_prev_logprobs = prev_logprobs
        prev_values = kwargs.get("prev_values")

        # Reduce the full per-step log-probs [B, K(+1), T, A] down to the
        # [B, T, A] shape the actor PPO loss (compute_ppo_actor_loss /
        # compute_ppo_actor_critic_loss) consumes, mirroring the gr00t_n1d6 head's
        # reduction inside default_forward: mean over denoise steps when
        # joint_logprob, else index-select at the cached denoise index. The SAME
        # reduction is applied to logprobs AND prev_logprobs so the PPO ratio
        # exp(logprobs - prev_logprobs) stays well-defined and the round-trip
        # property (reduced logprobs == reduced prev_logprobs on cached chains)
        # is preserved.
        if k_ratio_mode == "per_step":
            logprobs = self._per_step_logprobs(out["logprobs"]).float()
        elif k_ratio_mode == "onestep_denoise_log":
            logprobs = self._onestep_denoise_logprobs(
                out["logprobs"],
                selected_denoise_inds,
                is_replay=True,
            ).float()
        else:
            logprobs = self._reduce_logprobs(
                out["logprobs"], denoise_inds, is_replay=True
            ).float()
        if isinstance(prev_logprobs, torch.Tensor):
            if k_ratio_mode == "per_step":
                prev_logprobs = self._per_step_logprobs(prev_logprobs).float()
            elif k_ratio_mode == "onestep_denoise_log":
                prev_logprobs = self._onestep_denoise_logprobs(
                    prev_logprobs,
                    selected_denoise_inds,
                    is_replay=False,
                ).float()
            else:
                prev_logprobs = self._reduce_logprobs(
                    prev_logprobs, denoise_inds, is_replay=False
                ).float()

        self._maybe_log_logprob_roundtrip_debug(
            mode=k_ratio_mode or "default",
            raw_logprobs=out["logprobs"],
            raw_prev_logprobs=raw_prev_logprobs,
            reduced_logprobs=logprobs,
            reduced_prev_logprobs=prev_logprobs,
            denoise_inds=(
                selected_denoise_inds
                if selected_denoise_inds is not None
                else denoise_inds
            ),
        )

        # ``replay`` already collapses the denoise-step axis of the entropy
        # (returning ``[B, T, A]``), so it needs only the policy-control trim
        # (temporal -> policy-control horizon, dim -> decoded env-action columns)
        # — the SAME
        # trim applied to the reduced log-probs — so the entropy term sums over
        # the controlled action steps the loss/ratio use (entropy_bonus is 0 today
        # but this keeps it correct and shape-consistent).
        entropy = self._trim_reduced_to_policy_control(out["entropy"].float())

        result = {
            "logprobs": logprobs,
            "prev_logprobs": prev_logprobs,
            "values": out["values"].float(),
            "entropy": entropy,
        }
        if "preupdate_summaries" in out:
            result["preupdate_summaries"] = out["preupdate_summaries"]
        return result

    def _maybe_log_logprob_roundtrip_debug(
        self,
        *,
        mode: str,
        raw_logprobs: torch.Tensor,
        raw_prev_logprobs: Optional[torch.Tensor],
        reduced_logprobs: torch.Tensor,
        reduced_prev_logprobs: Optional[torch.Tensor],
        denoise_inds: torch.Tensor,
    ) -> None:
        """Emit a compact rollout/replay log-prob diff summary when requested."""
        if not _env_bool("N2_RL_LOGPROB_DEBUG", default=False):
            return
        if not isinstance(reduced_prev_logprobs, torch.Tensor):
            logger.warning(
                "[N2_RL_LOGPROB_DEBUG] mode=%s missing reduced prev_logprobs",
                mode,
            )
            return
        max_logs = _env_int("N2_RL_LOGPROB_DEBUG_MAX", default=3)
        count = int(getattr(self, "_n2_rl_logprob_debug_count", 0))
        if count >= max_logs:
            return
        setattr(self, "_n2_rl_logprob_debug_count", count + 1)

        with torch.no_grad():
            reduced_delta = (
                reduced_logprobs.detach().float()
                - reduced_prev_logprobs.detach().float()
            )
            flat = reduced_delta.reshape(reduced_delta.shape[0], -1)
            chunk_log_ratio = flat.sum(dim=1)

            raw_max_abs = None
            if isinstance(raw_prev_logprobs, torch.Tensor) and tuple(
                raw_logprobs.shape
            ) == tuple(raw_prev_logprobs.shape):
                raw_delta = (
                    raw_logprobs.detach().float() - raw_prev_logprobs.detach().float()
                )
                raw_max_abs = float(raw_delta.abs().max().item())

            try:
                denoise_unique = torch.unique(denoise_inds.detach().cpu()).tolist()[:8]
            except Exception:
                denoise_unique = []

            logger.warning(
                "[N2_RL_LOGPROB_DEBUG] mode=%s "
                "reduced_shape=%s raw_shape=%s replay_raw_shape=%s "
                "denoise_unique=%s elem_mean=%.6g elem_abs_mean=%.6g "
                "elem_max_abs=%.6g chunk_log_ratio_mean=%.6g "
                "chunk_log_ratio_min=%.6g chunk_log_ratio_max=%.6g "
                "raw_max_abs=%s",
                mode,
                tuple(reduced_logprobs.shape),
                tuple(raw_prev_logprobs.shape)
                if isinstance(raw_prev_logprobs, torch.Tensor)
                else None,
                tuple(raw_logprobs.shape),
                denoise_unique,
                float(reduced_delta.mean().item()),
                float(reduced_delta.abs().mean().item()),
                float(reduced_delta.abs().max().item()),
                float(chunk_log_ratio.mean().item()),
                float(chunk_log_ratio.min().item()),
                float(chunk_log_ratio.max().item()),
                "n/a" if raw_max_abs is None else f"{raw_max_abs:.6g}",
            )

    def _sample_one_denoise_ind(
        self,
        chains: torch.Tensor,
        *,
        selected_denoise_step: Optional[int | torch.Tensor] = None,
    ) -> torch.Tensor:
        """Resolve one stochastic denoise transition per replay sample."""
        if not self.rl_head.rl_config.get("joint_logprob", True):
            raise ValueError(
                "N2 k_ratio_mode=onestep_denoise_log requires "
                "rl_head_config.joint_logprob=True so the rollout keeps the full "
                "denoise trace while replay samples one transition."
            )
        stochastic_steps = self.rl_head.stochastic_denoise_step_count()
        if selected_denoise_step is None:
            steps = torch.randint(
                0,
                stochastic_steps,
                (1,),
                device=chains.device,
                dtype=torch.long,
            )
        else:
            steps = torch.as_tensor(
                selected_denoise_step,
                device=chains.device,
                dtype=torch.long,
            )

        if steps.numel() == 1:
            steps = steps.reshape(1).expand(chains.shape[0])
        elif steps.numel() == chains.shape[0]:
            steps = steps.reshape(chains.shape[0])
        else:
            raise ValueError(
                "selected_denoise_step must be scalar or contain one step per "
                f"sample, got {steps.numel()} values for batch {chains.shape[0]}"
            )
        if torch.any((steps < 0) | (steps >= stochastic_steps)):
            raise ValueError(
                "selected denoise steps must be stochastic indices in "
                f"[0, {stochastic_steps})"
            )
        return steps[:, None].clone()

    def _onestep_denoise_logprobs(
        self,
        log_probs: torch.Tensor,
        denoise_inds: torch.Tensor,
        is_replay: bool,
    ) -> torch.Tensor:
        """Select the one replayed denoise transition and trim it to env shape."""
        if denoise_inds is None:
            raise ValueError("onestep_denoise_log requires selected denoise inds")
        if not self.rl_head.rl_config.get("joint_logprob", True):
            raise ValueError(
                "N2 k_ratio_mode=onestep_denoise_log requires "
                "rl_head_config.joint_logprob=True."
            )

        if is_replay:
            if log_probs.shape[1] != 1:
                raise ValueError(
                    "onestep replay should contain exactly one denoise step, "
                    f"got axis size {log_probs.shape[1]}."
                )
            selected = log_probs[:, 0]
        else:
            bsize = log_probs.shape[0]
            step = denoise_inds[:, 0].to(device=log_probs.device)
            num_steps = int(self.rl_head.num_inference_timesteps)
            if log_probs.shape[1] == num_steps + 1:
                step = step + 1  # skip initial-noise prior
            elif log_probs.shape[1] != num_steps:
                raise ValueError(
                    "unexpected N2 onestep rollout log-prob shape: "
                    f"got denoise axis {log_probs.shape[1]}, expected {num_steps} "
                    f"or {num_steps + 1} with initial prior."
                )
            selected = log_probs[
                torch.arange(bsize, device=log_probs.device),
                step,
            ]
        return self._trim_reduced_to_policy_control(selected)

    def _per_step_logprobs(self, log_probs: torch.Tensor) -> torch.Tensor:
        """Keep denoise-step log-probs separate for RL-100-style per-step PPO.

        Rollout stores an initial-noise prior followed by every denoise
        transition. Replay emits only the stochastic transitions. Flow-SDE keeps
        the first ``num_steps - 1`` transitions; KL CPS keeps all ``num_steps``
        transitions, including its std-floored stochastic endpoint.
        """
        if not self.rl_head.rl_config.get("joint_logprob", True):
            raise ValueError(
                "N2 k_ratio_mode=per_step requires rl_head_config.joint_logprob=True "
                "so every denoise transition is available for replay."
            )

        num_steps = int(self.rl_head.num_inference_timesteps)
        stochastic_steps = self.rl_head.stochastic_denoise_step_count()
        if log_probs.shape[1] == num_steps + 1:
            log_probs = log_probs[:, 1 : stochastic_steps + 1]
        elif log_probs.shape[1] != stochastic_steps:
            raise ValueError(
                "unexpected N2 per-step log-prob shape: "
                f"got denoise axis {log_probs.shape[1]}, expected "
                f"{stochastic_steps} stochastic transitions or "
                f"{num_steps + 1} rollout entries with initial prior."
            )
        return self._trim_per_step_to_policy_control(log_probs)

    def _trim_per_step_to_policy_control(
        self, per_step: torch.Tensor
    ) -> torch.Tensor:
        """Trim ``[B, K, T, A]`` log-probs to policy-controlled ``T``/``A``."""
        horizon = self.policy_control_horizon
        if horizon is None:
            horizon = self.effective_horizon
        if horizon is not None:
            per_step = per_step[:, :, :horizon]
        return self._select_policy_action_dims(per_step)

    def _reduce_logprobs(
        self,
        log_probs: torch.Tensor,
        denoise_inds: torch.Tensor,
        is_replay: bool,
    ) -> torch.Tensor:
        """Reduce per-step log-probs ``[B, K(+1), T, A]`` -> ``[B, T, A_eff]``.

        Honors ``rl_head_config.joint_logprob`` exactly as the gr00t_n1d6 head:

        - joint: mean over the denoise-step axis (dim 1).
        - else (single-step): the cached ``prev_logprobs`` is the FULL per-step
          tensor, so it is index-selected at ``denoise_inds[:, 0]``; the replayed
          ``logprobs`` already contains ONLY the selected step at position 0
          (``FlowMatchingActionHeadForN2RL.replay`` replays just that index), so
          it is read at index 0. Both therefore reference the same denoise step.

        The head emits the model's FULL padded ``T = action_horizon`` (e.g. 40)
        and ``A = max_action_dim`` (e.g. 128). The reduced tensor is then trimmed
        to the policy-controlled prefix via
        :meth:`_trim_reduced_to_policy_control`: the temporal axis to
        ``policy_control_horizon`` (or the decoded ``effective_horizon`` when no
        override is configured) and the last axis to the decoded env-action
        columns. For YAM this selects normalized columns 18..31 and retains all
        24 WM controls, including its four speculative tail actions; the decoded
        48-action plan returned to the environment is intact.
        The SAME trim is applied to both replayed ``logprobs`` and rollout
        ``prev_logprobs``, so the round-trip property is preserved.
        """
        if self.rl_head.rl_config.get("joint_logprob", True):
            reduced = log_probs.mean(dim=1)
        elif is_replay:
            reduced = log_probs[:, 0]
        else:
            bsize = log_probs.shape[0]
            reduced = log_probs[
                torch.arange(bsize, device=log_probs.device),
                denoise_inds[:, 0],
            ]
        return self._trim_reduced_to_policy_control(reduced)

    def sft_forward(self, data=None, **kwargs) -> dict[str, Any]:
        """Supervised BC loss, delegating to N2's flow-matching training forward.

        Used by the SFT task. The FSDP VLA SFT worker calls the policy as
        ``self.model(forward_type=ForwardType.SFT, data=batch)``, so the collated
        training batch (with ``images``/``state``/``action``/``action_mask``/...)
        arrives under the ``data`` kwarg. Fall back to ``inputs``/``kwargs`` for
        callers that pass the dict positionally or by an ``inputs`` key.
        """
        self._ensure_fp32_video_beta_dist()
        inputs = data if data is not None else kwargs.get("inputs", kwargs)
        # Compute device = this rank's CURRENT cuda device. RLinf isolates accelerators
        # (CUDA_VISIBLE_DEVICES per rank -> each rank sees only cuda:0), and the worker
        # already called torch.cuda.set_device(LOCAL_RANK), so current_device() is the
        # right target. Do NOT use cuda:{LOCAL_RANK} (out of range under isolation) nor
        # self.device (depends on param-enumeration order, can be a stray CPU leftover).
        device = torch.device("cuda", torch.cuda.current_device())
        # Any params/buffers FSDP did not place on cuda (non-wrapped submodules:
        # frozen text encoder + Wan VAE, and trainable pieces like
        # video_tokenizer.view_embed) stay on CPU -> the forward mixes cuda inputs
        # with CPU weights. Move all CPU tensors to the compute device once.
        self._ensure_frozen_encoders_on_device(device)
        # Belt-and-braces for the two trainable root-level pieces that are in NO
        # auto-wrapped FSDP unit and that GrootN2 calls directly inside patchify:
        # video_tokenizer.view_embed (an nn.Embedding -> index_select, the exact
        # tensor that the device-mismatch RuntimeError points at) and
        # learnable_pos_embed. The generic CPU-leaf scan above can miss them when
        # use_orig_params hands back a flat-param view; move the modules explicitly so
        # their real leaves are on the compute device before the forward.
        self._ensure_root_tokenizer_params_on_device(device)
        if os.environ.get("N2_SFT_DEVICE_DEBUG") == "1" and not getattr(
            self, "_n2_dev_dbg_done", False
        ):
            self._n2_dev_dbg_done = True
            vt = getattr(self, "video_tokenizer", None)
            ve = getattr(vt, "view_embed", None) if vt is not None else None
            for nm, obj in (("view_embed", ve),):
                if obj is None:
                    continue
                w = obj._parameters.get("weight", None)
                wattr = getattr(obj, "weight", None)
                print(
                    f"[N2_DEV_DBG] {nm} target={device} "
                    f"_param.weight.dev={getattr(w, 'device', None)} type={type(w).__name__} "
                    f"attr.weight.dev={getattr(wattr, 'device', None)} type={type(wattr).__name__}",
                    flush=True,
                )
        # The SFT collator returns CPU tensors; GrootN2._forward_train_impl derives its
        # compute device from data["images"].device, so move the (possibly nested) batch.
        inputs = self._move_inputs_to_device(inputs, device)
        out = GrootN2.forward(self, inputs)
        result: dict[str, Any] = {"loss": out["loss"]}
        # Surface the flow-matching sub-losses so the worker's per-step metrics
        # (dynamics_loss / action_loss) populate when GrootN2.forward returns them.
        for key in ("dynamics_loss", "action_loss"):
            if isinstance(out, dict) and out.get(key) is not None:
                result[key] = out[key]
        return result

    @staticmethod
    def _move_inputs_to_device(obj: Any, device: Any) -> Any:
        """Recursively move tensors in a (possibly nested) batch to ``device``.

        The groot N2 collator returns a ``transformers.BatchFeature`` (a ``UserDict``,
        NOT a plain ``dict``) wrapping ``{"inputs": {...}}``; ``GrootN2._forward_train_impl``
        unwraps that and reads ``data["images"].device`` as the compute device. We must
        therefore recurse into Mapping types (BatchFeature/UserDict) too -- if we only
        handled ``dict`` the tensors would stay on CPU and the forward would mix a CPU
        video (-> CPU view_ids) with the cuda view_embed weight (RuntimeError at
        video_tokenizer.patchify). Reconstruct the same mapping type in place when it
        accepts a ``data=`` kwarg (BatchFeature) else a plain dict.
        """
        import collections.abc as _abc

        if torch.is_tensor(obj):
            return obj.to(device, non_blocking=True)
        if isinstance(obj, _abc.Mapping):
            moved = {
                k: GR00T_N2_ForRLActionPrediction._move_inputs_to_device(v, device)
                for k, v in obj.items()
            }
            try:
                from transformers.feature_extraction_utils import BatchFeature

                if isinstance(obj, BatchFeature):
                    return BatchFeature(data=moved)
            except Exception:
                pass
            if isinstance(obj, dict):
                return moved
            # UserDict / OrderedDict / other mappings: try to rebuild same type.
            try:
                return type(obj)(moved)
            except Exception:
                return moved
        if isinstance(obj, (list, tuple)):
            items = [
                GR00T_N2_ForRLActionPrediction._move_inputs_to_device(v, device)
                for v in obj
            ]
            return type(obj)(items) if isinstance(obj, tuple) else items
        return obj

    def _ensure_frozen_encoders_on_device(self, device: Any) -> None:
        """Move any params/buffers still on CPU to the compute ``device``.

        The RLinf FSDP path only places the FSDP-managed (wrapped) modules on cuda via
        ``device_id``; non-wrapped submodules stay on whatever device they were built on
        (CPU). For GrootN2 those include the frozen cosmos25 text encoder and Wan VAE AND
        trainable pieces that were not in the wrap list (e.g. ``video_tokenizer.view_embed``
        used in ``patchify``). Any of these on CPU make the forward mix cuda inputs with
        CPU weights ("Expected all tensors on the same device", ``index_select``).

        Move ONLY the tensors still on CPU to ``device`` (FSDP flat params already report
        cuda, so they are untouched — this does not disturb sharding). Idempotent.
        """
        dev = torch.device(device)
        with torch.no_grad():
            # Move ONLY the actual leaf tensors that are still on CPU, in place via
            # ``.data`` (NOT ``Module.to`` -- that re-touches FSDP-co-managed tensors
            # and deadlocked NCCL). Iterating ``modules()`` and reading each leaf's
            # ``_parameters``/``_buffers`` dict gives the REAL tensors (under
            # use_orig_params, ``named_parameters`` hands back the cuda FSDP flat-param
            # view and hides the CPU leaf -- e.g. ``video_tokenizer.view_embed.weight``).
            for mod in self.modules():
                for pname, p in list(mod._parameters.items()):
                    if p is not None and p.device.type == "cpu":
                        p.data = p.data.to(dev)
                for bname, b in list(mod._buffers.items()):
                    if b is not None and b.device.type == "cpu":
                        b.data = b.data.to(dev)

    def _ensure_root_tokenizer_params_on_device(self, device: Any) -> None:
        """Force video_tokenizer.view_embed / learnable_pos_embed onto ``device``.

        These two are the only TRAINABLE params that live on the FSDP-root module
        (in no auto-wrapped unit), and GrootN2 uses them directly inside
        ``video_tokenizer.patchify`` (``view_embed(view_ids)`` -> embedding /
        index_select). Under RLinf's FSDP1 path they can stay on CPU on rank 0 (the
        sync_module_states broadcast source), so the forward mixes a cuda index with a
        CPU weight. Move the modules' real leaf tensors in place via ``.data`` (NOT
        ``Module.to``, which re-touches FSDP-co-managed tensors and can deadlock NCCL).
        Idempotent and tiny (KB).
        """
        dev = torch.device(device)
        vt = getattr(self, "video_tokenizer", None)
        if vt is None:
            return
        with torch.no_grad():
            for attr in ("view_embed", "learnable_pos_embed"):
                sub = getattr(vt, attr, None)
                if sub is None:
                    continue
                for mod in sub.modules():
                    for pname, p in list(mod._parameters.items()):
                        if p is not None and p.device.type == "cpu":
                            p.data = p.data.to(dev)
                    for bname, b in list(mod._buffers.items()):
                        if b is not None and b.device.type == "cpu":
                            b.data = b.data.to(dev)

    def _ensure_fp32_video_beta_dist(self) -> None:
        """Force the schedulers' Beta-distribution concentration to float32.

        ``from_pretrained(torch_dtype=bf16)`` constructs the model under a bf16
        default dtype, so each ``BetaScheduler.__init__``'s ``Beta(alpha, beta)``
        ends up with bf16 concentration tensors. The training ``forward`` samples
        BOTH video and action timesteps from these Betas, and CUDA's
        ``_sample_dirichlet`` (under Beta) has no bf16 kernel ->
        ``"dirichlet" not implemented for 'BFloat16'``. The deployment/eval path
        never samples training timesteps so it doesn't hit this; SFT does. Rebuild
        each Beta with float32 params once, in place.
        """
        from torch.distributions import Beta

        for attr in ("video_scheduler", "action_scheduler"):
            sched = getattr(self, attr, None)
            beta_dist = getattr(sched, "beta_dist", None)
            if beta_dist is None:
                continue
            conc = getattr(beta_dist, "concentration1", None)
            if conc is not None and conc.dtype == torch.float32:
                continue
            cfg = sched.config
            sched.beta_dist = Beta(
                torch.tensor(float(cfg.beta_alpha), dtype=torch.float32),
                torch.tensor(float(cfg.beta_beta), dtype=torch.float32),
            )

    # ─── factories ───────────────────────────────────────────────────────────────

    @classmethod
    def get_model(
        cls, cfg, torch_dtype: torch.dtype = torch.bfloat16
    ) -> "GR00T_N2_ForRLActionPrediction":
        """Load N2 weights via ``from_pretrained`` and attach the RL + value head.

        Mirrors ``gr00t_n1d6/__init__.py:get_model``. ``cfg`` must expose
        ``model_path`` and ``rl_head_config`` (with the
        ``joint_logprob``/``noise_method``/``noise_level``/``add_value_head``/
        ``use_vlm_value``/``value_vlm_mode`` knobs read by the head).

        NOTE: the real-checkpoint ``from_pretrained`` path is exercised in the
        SFT/PPO smoke task, not the offline unit tests (which use
        :meth:`build_tiny`).
        """
        _configure_inductor_max_autotune(cfg)
        _assert_groot_import_provenance(cfg)
        model_path = str(cfg.model_path)
        cache_path = getattr(cfg, "language_cache_manifest_path", None)
        cache_sha = getattr(cfg, "language_cache_manifest_sha256", None)
        if bool(cache_path) != bool(cache_sha):
            raise ValueError(
                "language_cache_manifest_path and "
                "language_cache_manifest_sha256 must be configured together"
            )
        parity_manifest_path = getattr(cfg, "protocol_manifest_path", None)
        allow_unattested_eval = bool(getattr(cfg, "allow_unattested_eval", False))
        eval_policy_mode = str(_config_get(cfg, "eval_policy_mode", "joint"))
        if eval_policy_mode not in {
            "joint",
            "native_action_only",
            "rlinf_action_sde",
            "joint_rlinf_action_sde",
        }:
            raise ValueError(f"unsupported N2 eval_policy_mode: {eval_policy_mode}")
        if eval_policy_mode != "joint" and not allow_unattested_eval:
            raise ValueError("non-joint eval requires allow_unattested_eval=true")
        state_dict_overlay_path = getattr(cfg, "state_dict_overlay_path", None)
        if state_dict_overlay_path and not allow_unattested_eval:
            raise ValueError(
                "state_dict_overlay_path is restricted to explicit unattested eval"
            )
        if allow_unattested_eval and parity_manifest_path:
            raise ValueError(
                "allow_unattested_eval cannot be combined with a protocol manifest"
            )
        if allow_unattested_eval and not cache_path:
            raise ValueError("allow_unattested_eval requires an offline language cache")
        parity_manifest = None
        if parity_manifest_path:
            if torch_dtype is not torch.bfloat16:
                raise ValueError("formal N2 construction requires torch.bfloat16")
            if getattr(cfg, "action_cfg", None) is not None:
                raise ValueError("formal N2 construction forbids action_cfg overrides")
            shape_overrides = [
                name
                for name in _FORMAL_MODEL_SHAPE_OVERRIDES
                if getattr(cfg, name, None) is not None
            ]
            if shape_overrides:
                raise ValueError(
                    "formal N2 construction forbids model-shape override: "
                    f"{shape_overrides[0]}"
                )
            if not cache_path:
                raise ValueError(
                    "formal N2 protocol requires a language cache manifest"
                )
            parity_manifest = load_n2_parity_manifest(parity_manifest_path)
            assert_canonical_groot_imports(parity_manifest)
            if cache_sha != parity_manifest.language_cache_manifest_sha256:
                raise ValueError(
                    "configured language cache SHA256 does not match the protocol"
                )
            assert_language_cache_manifest(parity_manifest, cache_path)
            verify_checkpoint_files(parity_manifest, Path(model_path))

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        compile_flex_attention = _config_get(cfg, "compile_flex_attention")
        if compile_flex_attention is not None:
            config.compile_flex_attention = bool(compile_flex_attention)
        archived_text_encoder_cfg = getattr(config, "text_encoder_cfg", None)
        if cache_path:
            config.text_encoder_cfg = None
            vae_cfg = getattr(config, "vae_cfg", None)
            if isinstance(vae_cfg, dict):
                config.vae_cfg = dict(vae_cfg)
                config.vae_cfg["vae_pretrained_path"] = None
        action_cfg = getattr(cfg, "action_cfg", None)
        if action_cfg is not None:
            config.action_cfg = dict(action_cfg)

        # ``low_cpu_mem_usage=False`` mirrors ``Gr00tN2Policy._load_n2_model`` and
        # fully constructs the module (running ``__init__``) before loading.
        load_kwargs = {
            "config": config,
            "torch_dtype": torch_dtype,
            "low_cpu_mem_usage": False,
            "trust_remote_code": True,
        }
        if parity_manifest is not None:
            model, loading_info = cls.from_pretrained(
                model_path,
                output_loading_info=True,
                **load_kwargs,
            )
            _assert_formal_loading_info(loading_info)
        else:
            model = cls.from_pretrained(model_path, **load_kwargs)
        if cache_path:
            cache_loader = (
                N2LanguageCache.load
                if parity_manifest is not None
                else N2LanguageCache.load_diagnostic
            )
            model.language_cache = cache_loader(cache_path, cache_sha)
        model.n2_parity_manifest = parity_manifest
        model.require_n2_parity_manifest = not allow_unattested_eval
        model.eval_policy_mode = eval_policy_mode
        eval_mask_policy_state = _config_get(cfg, "eval_mask_policy_state", None)
        if eval_mask_policy_state is not None and not isinstance(
            eval_mask_policy_state, bool
        ):
            raise TypeError("eval_mask_policy_state must be a boolean or null")
        model.eval_mask_policy_state = eval_mask_policy_state
        model.preupdate_diagnostics_enabled = bool(
            _config_get(cfg, "preupdate_diagnostics", False)
        )
        if parity_manifest is not None:
            model.formal_artifact_paths = (
                Path(parity_manifest_path),
                Path(cache_path),
                Path(model_path),
            )
            model._formal_first_inference_verified = False
        # Restore the frozen external encoders (Wan VAE + cosmos25 text encoder)
        # from explicit local paths. ``from_pretrained`` zeroes them under
        # transformers >= 5 (see ``_repair_external_encoder_weights``); the text
        # encoder also reads its path from the HF config. Cache mode restores the
        # archived VAE tensors from the model checkpoint and must not consult
        # either external path. Text-full mode retains the explicit-path fallback.
        if parity_manifest is None:
            wan_vae_path = None
            text_encoder_path = None
            if not cache_path:
                te_cfg_path = None
                text_encoder_cfg = archived_text_encoder_cfg
                if isinstance(text_encoder_cfg, dict):
                    te_cfg_path = text_encoder_cfg.get("text_encoder_pretrained_path")
                vae_cfg_path = None
                vae_cfg = getattr(config, "vae_cfg", None)
                if isinstance(vae_cfg, dict):
                    vae_cfg_path = vae_cfg.get("vae_pretrained_path")
                wan_vae_path = (
                    getattr(cfg, "wan_vae_path", None)
                    or vae_cfg_path
                    or _DEFAULT_WAN_VAE_PATH
                )
                text_encoder_path = (
                    getattr(cfg, "text_encoder_path", None)
                    or te_cfg_path
                    or _DEFAULT_TEXT_ENCODER_PATH
                )
            model._repair_external_encoder_weights(
                model_path,
                wan_vae_path=(None if wan_vae_path is None else str(wan_vae_path)),
                text_encoder_path=(
                    None if text_encoder_path is None else str(text_encoder_path)
                ),
            )
        # Attach the obs processor FIRST: the value-head probe must size itself
        # from the REAL conditioning widths, which depend on the real processor's
        # collated shapes (image frame count, state dims). A synthetic probe batch
        # is not shape-compatible with the real model (e.g. multiview frame count
        # must be divisible by ``max_n_cameras``), so we probe through the bridge.
        model._attach_obs_processor(cfg, model_path, torch_dtype)
        _assert_groot_import_provenance(cfg)
        if parity_manifest is not None:
            # Processor registration/import happens during attachment, after the
            # pre-construction check, so validate the expanded import set too.
            assert_canonical_groot_imports(parity_manifest)
        # Effective env action width (e.g. 7 for LIBERO): trims the padded
        # ``max_action_dim`` actions/log-probs the head produces. YAM selects its
        # non-prefix physical columns below. Falls back to the full denoise width
        # when ``cfg.action_dim`` is absent.
        model.effective_action_dim = getattr(cfg, "action_dim", None)
        model.policy_action_indices = model._resolve_policy_action_indices()
        # Effective decoded action horizon (e.g. 16 for LIBERO, 48 for YAM).
        # Derive it from the SAME source
        # ``processor.decode_action`` trims to (the attached processor's action
        # ``delta_indices`` length); fall back to the config ``num_action_chunks``
        # (which equals it) when the processor cannot be queried.
        model.effective_horizon = model._executed_action_horizon(
            getattr(cfg, "num_action_chunks", None)
        )
        # A WM can consume a shorter prefix for its transition/replay. YAM keeps
        # 24 controls (including four speculative tail actions) while returning
        # the complete 48-action decoded plan to the environment.
        model.policy_control_horizon = model._policy_logprob_horizon(
            decoded_horizon=model.effective_horizon,
            override=getattr(cfg, "policy_control_horizon", None),
        )
        probe_inputs = model._build_probe_inputs(torch_dtype)
        model._attach_rl_head(cfg.rl_head_config, probe_inputs=probe_inputs)
        if state_dict_overlay_path:
            loaded_keys, ignored_keys = _apply_diagnostic_state_dict_overlay(
                model, state_dict_overlay_path
            )
            logger.info(
                "Loaded diagnostic state_dict overlay %s (%d policy keys, "
                "%d ignored value keys)",
                state_dict_overlay_path,
                loaded_keys,
                ignored_keys,
            )
        model.to(torch_dtype)
        if bool(_config_get(cfg.rl_head_config, "disable_dropout", True)):
            model._disable_rl_dropout()
        # RLinf's FSDP1 init_fn only moves WRAPPED submodules to cuda (device_id) and
        # leaves the FSDP-root module's OWN small trainable params on CPU on rank 0
        # (rank!=0 gets to_empty(cuda)); with sync_module_states=True the rank-0 CPU
        # source then makes those params end up on CPU after wrap -> the training
        # forward mixes cuda inputs with CPU weights at video_tokenizer.patchify
        # (view_embed) / learnable_pos_embed. These are tiny (KB), so moving them to
        # cuda here is free and makes the broadcast source cuda-resident. We do NOT
        # move the whole model (10.5B) -- that OOMs FSDP's sync broadcast. Guarded for
        # CPU-only unit tests.
        if torch.cuda.is_available():
            _cuda = torch.device("cuda", torch.cuda.current_device())
            vt = getattr(model, "video_tokenizer", None)
            if vt is not None:
                for attr in ("view_embed", "learnable_pos_embed"):
                    sub = getattr(vt, attr, None)
                    if sub is not None:
                        sub.to(_cuda)
        # Optionally freeze all or an early prefix of the 2.06B Cosmos DiT so
        # PPO can adapt only the small action adapter and value head, or additionally
        # adapt the final DiT blocks. This limits policy drift and optimizer memory
        # while retaining a controlled DiT policy-gradient path. The Wan VAE and
        # text encoder are already frozen.
        # FSDP use_orig_params=True + the optimizer/weight-sync paths already skip
        # requires_grad=False params, so no further wiring is needed.
        _configure_transformer_trainability(model, cfg)
        if bool(cfg.get("freeze_backbone", False)):
            n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
            n_total = sum(p.numel() for p in model.parameters())
            logger.info(
                "freeze_backbone=True: froze DiT backbone; trainable params "
                "%.1fM / %.1fM total (%.3f%%)",
                n_train / 1e6,
                n_total / 1e6,
                100.0 * n_train / max(n_total, 1),
            )
        # NOTE: the value head is kept in the model dtype (bf16), NOT forced to
        # fp32. It is its own FSDP unit (listed in transformer_layer_cls_to_wrap /
        # no_split_modules) under mixed_precision.param_dtype=bf16, so FSDP casts
        # its params to bf16 during forward anyway; forcing it to fp32 here only
        # creates a dtype mismatch (fp32 weight master vs bf16 forward) that
        # crashes the replay value pass ("mat1 and mat2 must have the same dtype,
        # got Float and BFloat16"). Keeping it bf16 matches the gr00t_n1d6 value
        # head and the FSDP mixed_precision contract.
        if parity_manifest is not None:
            reverify_n2_parity_artifacts(
                parity_manifest,
                protocol_manifest_path=parity_manifest_path,
                cache_manifest_path=cache_path,
                checkpoint_root=Path(model_path),
            )
        return model

    def _disable_rl_dropout(self) -> None:
        """Disable train/eval stochastic dropout sources for PPO log-prob replay."""
        from rlinf.models.embodiment.gr00t.utils import replace_dropout_with_identity

        replace_dropout_with_identity(self)
        action_cfg = getattr(getattr(self, "config", None), "action_cfg", None)
        if isinstance(action_cfg, dict):
            action_cfg["state_dropout_prob"] = 0.0
        self._disable_processor_state_dropout(getattr(self, "obs_processor", None))

    @staticmethod
    def _disable_processor_state_dropout(processor: Any) -> None:
        if processor is None:
            return
        targets = [processor]
        inner = getattr(processor, "_processor", None)
        if inner is not None:
            targets.append(inner)
        for target in targets:
            if hasattr(target, "state_dropout_prob"):
                target.state_dropout_prob = 0.0
            action_cfg = getattr(target, "action_cfg", None)
            if isinstance(action_cfg, dict):
                action_cfg["state_dropout_prob"] = 0.0

    def _repair_external_encoder_weights(
        self,
        model_path: str,
        wan_vae_path: str | None = None,
        text_encoder_path: str | None = None,
    ) -> None:
        """Restore the frozen external encoders if ``from_pretrained`` zeroed them.

        The frozen Wan video VAE (``vae.*``) and the cosmos25 text
        encoder (``text_encoder.*``) are NOT trained by the action checkpoint. The
        checkpoint *archives* copies of both under legacy / older-transformers key
        layouts (the VAE under ``vae.*``; the text encoder under the Qwen2.5-VL
        4.51.3 ``...model.layers.*`` naming). GrootN2's
        ``_fix_state_dict_key_on_load`` hook remaps these to the live module keys,
        but ``transformers >= 5`` dropped that hook from the ``from_pretrained``
        load path, so the renamed keys silently fail to match and the live params
        are left zero-initialized -> garbage / NaN latents and text embeds on real
        images. (``Gr00tN2Policy`` is unaffected because older transformers kept
        the hook; this is the wrapper-specific divergence we repair here.)

        Repair, in order, stopping once the encoders present on this model are
        sound:

        1. Re-load the raw checkpoint safetensors through GrootN2's own
           ``load_state_dict`` (which DOES apply the key remap). A text-full
           model restores both encoders. A cache-mode model has no text encoder,
           so it scans shard headers and materializes only keys that remap into
           the Wan VAE; archived Qwen tensors are never read.
        2. As an env-independent fallback, load the Wan VAE directly from
           ``wan_vae_path`` (the canonical ``setup.py`` ``vae_pretrained_path``
           load). Only a text-full model may re-instantiate / re-load the text
           encoder from ``text_encoder_path``. This makes the load correct even
           for a checkpoint that does not archive its required external encoders,
           with no dependence on any MSC profile.

        Idempotent: when ``from_pretrained`` already loaded everything (older
        transformers) ``_external_encoders_unsound`` is False and this is a no-op.
        """
        import glob

        from safetensors import safe_open
        from safetensors.torch import load_file

        if not self._external_encoders_unsound(wan_vae_path):
            return

        # Step 1: restore from the checkpoint's archived copies via the remap.
        shards = sorted(glob.glob(f"{model_path}/model-*.safetensors"))
        if not shards:
            shards = sorted(glob.glob(f"{model_path}/*.safetensors"))
        state_dict: dict[str, torch.Tensor] = {}
        if self.text_encoder is None:
            # Cache mode has no Qwen module. Inspect shard headers and materialize
            # only keys that Groot's legacy remap routes into the Wan VAE; loading
            # whole shards here would pointlessly allocate the archived Qwen.
            for shard in shards:
                with safe_open(shard, framework="pt", device="cpu") as reader:
                    for key in reader.keys():
                        remapped_key = self._fix_state_dict_key_on_load(key)[0]
                        if remapped_key.startswith(("vae.", "video_tokenizer.vae.")):
                            state_dict[key] = reader.get_tensor(key)
        else:
            for shard in shards:
                state_dict.update(load_file(shard))
        # ``load_state_dict`` applies GrootN2's key remap; strict=False because
        # the live module has non-persistent buffers absent from the checkpoint.
        self.load_state_dict(state_dict, strict=False)

        if not self._external_encoders_unsound(wan_vae_path):
            return

        # Step 2: env-independent fallback to the explicit external paths.
        if wan_vae_path:
            self._load_wan_vae_from_path(wan_vae_path)
        if (
            self.text_encoder is not None
            and text_encoder_path
            and self._text_encoder_zeroed()
        ):
            self._reload_text_encoder_from_path(text_encoder_path)

        if self._external_encoders_unsound(wan_vae_path):
            raise RuntimeError(
                "Frozen external encoders are still unsound after repair "
                f"(checkpoint={model_path}, wan_vae_path={wan_vae_path}, "
                f"text_encoder_path={text_encoder_path}). The VAE or text encoder "
                "would produce garbage conditioning -> NaN actions on real images."
            )

    def _load_wan_vae_from_path(self, wan_vae_path: str) -> None:
        """Load the frozen Wan VAE conv weights straight from ``Wan2.1_VAE.pth``.

        Mirrors the canonical groot loader (``setup.py``):
        ``vae.model.load_state_dict(torch.load(path))``. The pth stores the bare
        VAE weights (``encoder.*`` / ``decoder.*`` / ``conv*``), which map to
        the live ``vae.model.*`` submodule.
        """
        vae_target = self._wan_vae().model
        if hasattr(vae_target, "_orig_mod"):
            vae_target = vae_target._orig_mod
        device = next(vae_target.parameters()).device
        state_dict = torch.load(wan_vae_path, map_location=device)
        vae_target.load_state_dict(state_dict, assign=False)

    def _reload_text_encoder_from_path(self, text_encoder_path: str) -> None:
        """Re-instantiate the cosmos25 text encoder from its pretrained path.

        Mirrors ``CosmosTextEncoder(text_encoder_pretrained_path=...)``; the new
        module loads its Qwen2.5-VL weights through ``from_pretrained`` in the
        installed transformers' native layout, so no key remap is needed. Frozen.
        """
        from groot.core.training.models.n2.components.text_encoder import (
            CosmosTextEncoder,
        )

        device = next(self.text_encoder.parameters()).device
        dtype = next(self.text_encoder.parameters()).dtype
        self.text_encoder = (
            CosmosTextEncoder(text_encoder_pretrained_path=text_encoder_path)
            .to(device=device, dtype=dtype)
            .eval()
        )
        self.text_encoder.requires_grad_(False)

    def _external_encoders_unsound(self, wan_vae_path: str | None = None) -> bool:
        """True if the frozen external encoders are unloaded OR mismatched.

        "Unsound" means EITHER any external-encoder param is exactly zero (the
        ``from_pretrained`` zero-init failure mode) OR the live Wan VAE weights do
        not match the canonical ``wan_vae_path`` checkpoint (a wrong / mismatched
        VAE, which a pure zero-sum check would miss). When ``wan_vae_path`` is
        unavailable the mismatch check is skipped and only the zero-init check
        runs.
        """
        if self._vae_zeroed():
            return True
        if self.text_encoder is not None and self._text_encoder_zeroed():
            return True
        if wan_vae_path:
            return not self._vae_matches_path(wan_vae_path)
        return False

    def _text_encoder_zeroed(self) -> bool:
        for name, param in self.named_parameters():
            if name.startswith("text_encoder.") and (
                float(param.detach().abs().sum()) == 0.0
            ):
                return True
        return False

    def _vae_zeroed(self) -> bool:
        for param in self._wan_vae().parameters():
            if float(param.detach().abs().sum()) == 0.0:
                return True
        return False

    def _wan_vae(self) -> torch.nn.Module:
        video_tokenizer = getattr(self, "video_tokenizer", None)
        tokenizer_vae = getattr(video_tokenizer, "vae", None)
        if tokenizer_vae is not None:
            return tokenizer_vae
        return self.vae

    def _vae_matches_path(self, wan_vae_path: str) -> bool:
        """True if the live VAE weights equal the canonical ``Wan2.1_VAE.pth``.

        Compares a few representative conv/norm tensors (cheap, no full load into
        the live module). Returns True when the path is unreadable so a missing
        reference file does not falsely flag a correctly-loaded VAE.
        """
        try:
            ref = torch.load(wan_vae_path, map_location="cpu")
        except (FileNotFoundError, OSError):
            return True
        live = self._wan_vae().model
        if hasattr(live, "_orig_mod"):
            live = live._orig_mod
        live_sd = live.state_dict()
        probe_keys = [
            "encoder.conv1.weight",
            "decoder.conv1.weight",
            "conv1.weight",
        ]
        checked = 0
        for key in probe_keys:
            if key in ref and key in live_sd:
                checked += 1
                a = ref[key].float().cpu()
                b = live_sd[key].float().cpu()
                if a.shape != b.shape or float((a - b).abs().max()) > 1e-2:
                    return False
        return checked > 0

    def _build_probe_inputs(self, torch_dtype) -> dict:
        """Build a real collated probe batch via the obs bridge for value sizing.

        Runs a tiny synthetic LIBERO-shaped ``env_obs`` through the same
        :meth:`_build_model_inputs` bridge the rollout path uses, so the
        value-head probe sees exactly the conditioning widths the real processor
        produces. Inputs are placed on the model's device so the probe forward
        (which runs the real VAE + text encoder) executes where the weights live.
        """
        import numpy as np

        device = self.device
        task_description = (
            self.language_cache.first_task_text
            if self.language_cache is not None
            else "probe"
        )
        if self.obs_embodiment_tag == YAM_DOJO_EMBODIMENT_TAG:
            history = torch.zeros(1, 5, 240, 320, 3, dtype=torch.uint8)
            env_obs = {
                "top_images": history,
                "left_images": history.clone(),
                "right_images": history.clone(),
                "bottom_images": history.clone(),
                "states": torch.zeros(1, 14),
                "task_descriptions": [task_description],
            }
        else:
            h, w = 256, 256
            state_dim = sum(self.obs_processor._state_dof_widths)
            env_obs = {
                "main_images": torch.from_numpy(
                    np.zeros((1, h, w, 3), dtype=np.uint8)
                ),
                "wrist_images": torch.from_numpy(
                    np.zeros((1, h, w, 3), dtype=np.uint8)
                ),
                "states": torch.zeros(1, state_dim),
                "task_descriptions": [task_description],
            }
        inputs = self._build_model_inputs(env_obs)
        return self._move_inputs_to_device(inputs, device)

    def _attach_obs_processor(self, cfg, model_path: str, torch_dtype) -> None:
        """Load + attach the N2 processor that the obs bridge runs on rollout obs.

        Mirrors ``Gr00tN2Policy``'s processor setup: load the HF ``AutoProcessor``
        from the checkpoint and wrap it in :class:`N2RolloutObsProcessor`, which
        replicates the deployment policy's unbatch -> ``VLAStepData`` ->
        ``processor`` -> ``collate_fn`` preprocessing so ``predict_action_batch``
        can convert raw rollout obs into collated encoder inputs.
        """
        import os

        # Importing the groot N2 processor module runs its module-level
        # ``AutoProcessor.register(GrootN2Config, GrootN2Processor)``. Without it,
        # ``AutoProcessor.from_pretrained`` below cannot resolve the checkpoint's
        # custom ``GrootN2Processor`` (raises "Unrecognized processing class").
        # ``model.py`` only registers AutoConfig/AutoModel, not the processor, and
        # the registration normally lives in ``setup.py`` which is skipped under
        # GROOT_N2_INFERENCE_ONLY=1, so register it explicitly here.
        import groot.core.training.models.n2.processor as n2_processor_module
        import transformers
        from groot.core.data import schema

        from rlinf.models.embodiment.n2.n2_obs_processor import (
            N2RolloutObsProcessor,
            patch_tokenizer_return_dict,
        )
        from rlinf.utils.n2_language_cache_tokenizer import (
            N2LanguageCacheOnlyTokenizer,
        )

        embodiment_tag = getattr(cfg, "embodiment_tag", self.obs_embodiment_tag)
        self.obs_embodiment_tag = str(embodiment_tag)

        # The N2 processor's ``processor_config.json``/``statistics.json`` live
        # in a ``processor/`` subdir of the training checkpoint; fall back to the
        # checkpoint root for deployment-style layouts that save them inline.
        processor_dir = model_path
        if os.path.isfile(
            os.path.join(model_path, "processor", "processor_config.json")
        ):
            processor_dir = os.path.join(model_path, "processor")

        language_cache_only = self.language_cache is not None
        if language_cache_only:
            original_tokenizer = n2_processor_module.HuggingfaceTokenizer
            n2_processor_module.HuggingfaceTokenizer = N2LanguageCacheOnlyTokenizer
            try:
                processor = transformers.AutoProcessor.from_pretrained(
                    processor_dir,
                    tokenizer_path=N2LanguageCacheOnlyTokenizer.PATH,
                )
            finally:
                n2_processor_module.HuggingfaceTokenizer = original_tokenizer
            if not isinstance(processor.tokenizer, N2LanguageCacheOnlyTokenizer):
                raise RuntimeError(
                    "cache-mode N2 processor did not install the tokenizer sentinel"
                )
        else:
            processor = transformers.AutoProcessor.from_pretrained(processor_dir)
        processor.eval()
        if not language_cache_only:
            patch_tokenizer_return_dict(processor)
        emb_tag = schema.EmbodimentTag(self.obs_embodiment_tag)
        language_key = processor.get_modality_configs()[emb_tag.value][
            "language"
        ].modality_keys[0]
        mask_policy_state = bool(getattr(cfg, "mask_policy_state", False))
        self.obs_processor = N2RolloutObsProcessor(
            processor=processor,
            embodiment_tag=emb_tag,
            language_key=language_key,
            dtype=torch_dtype,
            mask_policy_state=mask_policy_state,
            language_cache_only=language_cache_only,
        )
        if mask_policy_state:
            logger.info("N2 policy state input is fully masked")

    def _executed_action_horizon(self, fallback: Optional[int] = None) -> Optional[int]:
        """Executed action horizon = the env-run steps the reduced log-prob covers.

        Reads ``len(modality_configs[tag].action.delta_indices)`` off the attached
        processor — the EXACT quantity ``processor.decode_action`` trims the
        model's padded ``action_horizon`` prediction to (see
        :meth:`_decode_normalized_action`), and the executed chunk the env
        ``chunk_step``s. This equals the config ``num_action_chunks``, which is
        used as the fallback when the processor is absent or does not expose the
        modality configs (e.g. the offline stub). Returns ``None`` (no temporal
        trim) only when neither source is available.
        """
        processor = getattr(self.obs_processor, "_processor", None)
        get_cfgs = getattr(processor, "get_modality_configs", None)
        if callable(get_cfgs):
            try:
                action_cfg = get_cfgs()[self.obs_embodiment_tag]["action"]
                horizon = len(action_cfg.delta_indices)
                if horizon > 0:
                    return horizon
            except (KeyError, AttributeError, TypeError):
                pass
        return int(fallback) if fallback is not None else None

    def _resolve_policy_action_indices(self) -> Optional[tuple[int, ...]]:
        """Resolve non-prefix env-action columns from the attached processor.

        The YAM checkpoint concatenates two 9D EEF groups before the four
        physical DreamDojo groups. Decoding already selects the physical groups
        by key; PPO rollout/replay and entropy must select the same normalized
        columns instead of blindly taking the first 14.
        """
        if self.obs_embodiment_tag != YAM_DOJO_EMBODIMENT_TAG:
            return None
        processor = getattr(self.obs_processor, "_processor", None)
        get_configs = getattr(processor, "get_modality_configs", None)
        state_action_processor = getattr(processor, "state_action_processor", None)
        norm_params = getattr(state_action_processor, "norm_params", None)
        if not callable(get_configs) or not isinstance(norm_params, dict):
            raise RuntimeError(
                "YAM policy action indices require processor modality statistics"
            )
        try:
            action_keys = tuple(
                get_configs()[self.obs_embodiment_tag]["action"].modality_keys
            )
            action_params = norm_params[self.obs_embodiment_tag]["action"]
        except (KeyError, AttributeError, TypeError) as error:
            raise RuntimeError(
                "YAM processor action layout is unavailable"
            ) from error
        if not set(YAM_DOJO_ABSOLUTE_ACTION_KEYS).issubset(action_keys):
            raise RuntimeError("YAM processor is missing DreamDojo action keys")

        slices: dict[str, tuple[int, ...]] = {}
        offset = 0
        for key in action_keys:
            try:
                raw_dim = action_params[key]["dim"]
                width = int(raw_dim.item() if hasattr(raw_dim, "item") else raw_dim)
            except (KeyError, TypeError, ValueError) as error:
                raise RuntimeError(
                    f"YAM processor action width is unavailable for {key!r}"
                ) from error
            if width < 1:
                raise RuntimeError(f"YAM processor action width is invalid for {key!r}")
            slices[key] = tuple(range(offset, offset + width))
            offset += width

        selected = tuple(
            index
            for key in YAM_DOJO_ABSOLUTE_ACTION_KEYS
            for index in slices[key]
        )
        if (
            self.effective_action_dim is not None
            and len(selected) != self.effective_action_dim
        ):
            raise RuntimeError(
                "YAM processor physical action width differs from actor.action_dim"
            )
        return selected

    def _policy_logprob_horizon(
        self,
        *,
        decoded_horizon: Optional[int],
        override: Optional[int] = None,
    ) -> Optional[int]:
        """Return the replay/log-prob width within the decoded policy plan.

        Args:
            decoded_horizon: Complete action-plan horizon after processor decode.
            override: Optional control horizon that affects the world-model
                transition. This may be shorter than the decoded plan.

        Returns:
            The explicit replay override, or ``None`` to reuse the decoded
            horizon.

        Raises:
            ValueError: If the override is outside the decoded plan.
        """
        if override is None:
            return None
        control_horizon = int(override)
        if control_horizon < 1:
            raise ValueError("policy_control_horizon must be positive")
        if decoded_horizon is not None and control_horizon > decoded_horizon:
            raise ValueError(
                "policy_control_horizon cannot exceed the decoded action horizon"
            )
        return control_horizon

    @classmethod
    def build_tiny(
        cls,
        cfg: dict,
        language_cache: Optional[N2LanguageCache] = None,
    ) -> "GR00T_N2_ForRLActionPrediction":
        """Test-only ctor: build a tiny CPU model WITHOUT pretrained weights.

        Reuses the tiny-build approach from ``tests/models/_n2_fixtures.py`` so
        the policy-interface tests run fully offline. Constructs the GrootN2
        subclass with the tiny config, then attaches the RL + value head.
        """
        from tests.models._n2_fixtures import (
            StubN2Processor,
            build_tiny_n2_policy,
            make_tiny_env_obs,
        )

        model = build_tiny_n2_policy(cls, cfg, language_cache=language_cache)
        # Attach a stub processor so predict_action_batch can run the raw-obs ->
        # collated-inputs bridge offline (the real processor needs a checkpoint).
        model.obs_embodiment_tag = "libero_sim"
        model.obs_processor = StubN2Processor()
        model.language_cache = language_cache
        model.require_n2_parity_manifest = False
        model.preupdate_diagnostics_enabled = bool(
            _config_get(cfg, "preupdate_diagnostics", False)
        )
        probe_inputs = (
            model._build_probe_inputs(torch.bfloat16)
            if language_cache is not None
            else make_tiny_env_obs()
        )
        model._attach_rl_head(cfg["rl_head_config"], probe_inputs=probe_inputs)
        # Mirror ``get_model``'s executed-chunk trims so offline tests can exercise
        # the temporal/dim trim. Both default to None (no trim) when absent, which
        # keeps the full-shape tiny round-trip tests unchanged. The stub processor
        # has no modality configs, so the horizon falls back to ``num_action_chunks``.
        model.effective_action_dim = cfg.get("action_dim")
        model.policy_action_indices = model._resolve_policy_action_indices()
        model.effective_horizon = model._executed_action_horizon(
            cfg.get("num_action_chunks")
        )
        model.policy_control_horizon = model._policy_logprob_horizon(
            decoded_horizon=model.effective_horizon,
            override=cfg.get("policy_control_horizon"),
        )
        if bool(_config_get(cfg["rl_head_config"], "disable_dropout", True)):
            model._disable_rl_dropout()
        return model
