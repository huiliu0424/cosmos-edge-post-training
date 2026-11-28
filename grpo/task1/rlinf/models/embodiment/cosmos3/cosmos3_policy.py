# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import fcntl
import hashlib
import importlib
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from rlinf.models.embodiment.base_policy import BasePolicy, ForwardType
from rlinf.utils.checkpoint_storage import (
    is_s3_checkpoint_uri,
    validate_s3_checkpoint_uri,
    validate_s3_eval_weights,
)
from rlinf.utils.cosmos3_libero_results import validate_local_cosmos3_eval_weights

_COPY_CHUNK_BYTES = 64 * 1024 * 1024
_ACTION_RNG_ENV_FIELDS = {
    "task_id": "__n2_action_rng_task_id",
    "init_state_id": "__n2_action_rng_init_state_id",
    "chunk_index": "__n2_action_rng_chunk_index",
    "trajectory_slot": "__n2_action_rng_trajectory_slot",
    "episode_index": "__n2_action_rng_episode_index",
    "replica_id": "__n2_action_rng_replica_id",
}


def _cosmos3_dcp_initialization_receipt(
    checkpoint_path: str | Path,
    *,
    key_count: int,
    initializer: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint_value = str(checkpoint_path)
    if is_s3_checkpoint_uri(checkpoint_value):
        if not isinstance(initializer, dict):
            raise ValueError("Cosmos3 S3 initializer identity is required")
        required = {
            "dcp_manifest_sha256",
            "metadata_sha256",
            "dcp_shards",
            "step",
            "eval_uri",
            "eval_manifest_sha256",
        }
        if set(initializer) != required:
            raise ValueError("Cosmos3 S3 initializer identity schema is invalid")
        for name in (
            "dcp_manifest_sha256",
            "metadata_sha256",
            "eval_manifest_sha256",
        ):
            value = initializer[name]
            if (
                not isinstance(value, str)
                or not re.fullmatch(r"[0-9a-f]{64}", value)
            ):
                raise ValueError(
                    f"Cosmos3 S3 initializer {name} is invalid"
                )
        if initializer["dcp_shards"] != 8 or initializer["step"] <= 0:
            raise ValueError("Cosmos3 S3 initializer DCP shape is invalid")
        return {
            "path": validate_s3_checkpoint_uri(checkpoint_value),
            "metadata_sha256": initializer["metadata_sha256"],
            "dcp_manifest_sha256": initializer["dcp_manifest_sha256"],
            "dcp_shards": initializer["dcp_shards"],
            "step": initializer["step"],
            "eval_uri": validate_s3_checkpoint_uri(initializer["eval_uri"]),
            "eval_manifest_sha256": initializer[
                "eval_manifest_sha256"
            ],
            "key_count": key_count,
            "loader": "cosmos3_dcp",
            "strict": True,
        }

    root = Path(checkpoint_path).expanduser().absolute()
    resolved = root.resolve(strict=True)
    if root != resolved or root.is_symlink() or not root.is_dir():
        raise ValueError("Cosmos3 initializer must be a physical DCP directory")
    metadata = root / ".metadata"
    if (
        not metadata.is_file()
        or metadata.is_symlink()
        or metadata.resolve(strict=True) != metadata
    ):
        raise ValueError("Cosmos3 initializer is missing physical DCP metadata")
    shards = sorted(root.glob("*.distcp"))
    if not shards or any(
        not shard.is_file()
        or shard.is_symlink()
        or shard.resolve(strict=True) != shard
        for shard in shards
    ):
        raise ValueError("Cosmos3 initializer has an invalid DCP shard inventory")
    return {
        "path": str(root),
        "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
        "dcp_shards": len(shards),
        "key_count": key_count,
        "loader": "cosmos3_dcp",
        "strict": True,
    }


def _load_cosmos_adapter(source_path: str):
    source_root = Path(source_path).expanduser().resolve(strict=True)
    if not (source_root / "dreamrl_cosmos3" / "policy.py").is_file():
        raise FileNotFoundError(
            f"Cosmos3 source root does not contain dreamrl_cosmos3: {source_root}"
        )
    lazy_module = "cosmos_framework.utils.lazy_config.lazy"
    if lazy_module not in sys.modules and OmegaConf.has_resolver("subtract"):
        # Cosmos3 installs a variadic resolver that also covers RLinf's two-arg use.
        OmegaConf.clear_resolver("subtract")
    source = str(source_root)
    if source not in sys.path:
        sys.path.insert(0, source)
    return importlib.import_module("dreamrl_cosmos3.policy")


def _load_s3_eval_weights(
    model: nn.Module,
    eval_weights_uri: str,
    *,
    expected_global_step: int,
    expected_key_count: int,
    expected_local_consumers: int = 1,
) -> None:
    if (
        isinstance(expected_local_consumers, bool)
        or not isinstance(expected_local_consumers, int)
        or expected_local_consumers <= 0
    ):
        raise ValueError("expected_local_consumers must be a positive integer")
    receipt = validate_s3_eval_weights(
        eval_weights_uri,
        expected_global_step=expected_global_step,
        expected_key_count=expected_key_count,
        expected_weight_source="raw_actor",
    )
    staging_root_value = os.environ.get("RLINF_EVAL_WEIGHTS_STAGING_ROOT")
    if not staging_root_value:
        raise RuntimeError("RLINF_EVAL_WEIGHTS_STAGING_ROOT is required")
    staging_root = Path(staging_root_value).resolve(strict=True)
    if not staging_root.is_dir() or not staging_root.is_relative_to("/tmp"):
        raise RuntimeError(
            "eval-weight staging root must be an existing /tmp directory"
        )

    import fsspec
    from safetensors.torch import load_file

    manifest_sha256 = receipt.get("manifest_sha256")
    if not isinstance(manifest_sha256, str) or re.fullmatch(
        r"[0-9a-f]{64}", manifest_sha256
    ) is None:
        raise RuntimeError("eval-weights receipt has an invalid manifest SHA256")
    expected_size = receipt.get("size_bytes")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int):
        raise RuntimeError("eval-weights receipt has an invalid size")

    cache_key = f"iter-{expected_global_step:08d}-{manifest_sha256}"
    cache_dir = staging_root / cache_key
    local_path = cache_dir / "full_weights.safetensors"
    partial_path = cache_dir / ".full_weights.safetensors.partial"
    registrations_dir = cache_dir / "consumers"
    completions_dir = cache_dir / "completed"
    consumer_id = f"{os.getpid()}-{id(model):x}"
    lock_path = staging_root / f".{cache_key}.lock"

    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            cache_dir.mkdir(mode=0o700, exist_ok=True)
            registrations_dir.mkdir(mode=0o700, exist_ok=True)
            completions_dir.mkdir(mode=0o700, exist_ok=True)
            registration = registrations_dir / consumer_id
            if registration.exists():
                raise RuntimeError("duplicate eval-weights local consumer")
            if len(list(registrations_dir.iterdir())) >= expected_local_consumers:
                raise RuntimeError("too many eval-weights local consumers")

            if local_path.exists():
                if local_path.is_symlink() or local_path.stat().st_size != expected_size:
                    raise RuntimeError("cached eval-weights do not match the manifest")
            else:
                if shutil.disk_usage(staging_root).free < expected_size:
                    raise RuntimeError("insufficient node-local space for eval weights")
                partial_path.unlink(missing_ok=True)
                filesystem, remote_path = fsspec.core.url_to_fs(receipt["file_uri"])
                with filesystem.open(remote_path, "rb") as source:
                    with partial_path.open("xb") as destination:
                        shutil.copyfileobj(
                            source, destination, length=_COPY_CHUNK_BYTES
                        )
                        destination.flush()
                        os.fsync(destination.fileno())
                if partial_path.stat().st_size != expected_size:
                    raise RuntimeError(
                        "downloaded eval-weights size does not match manifest"
                    )
                os.replace(partial_path, local_path)
                directory_descriptor = os.open(
                    cache_dir, os.O_RDONLY | os.O_DIRECTORY
                )
                try:
                    os.fsync(directory_descriptor)
                finally:
                    os.close(directory_descriptor)
                local_path.chmod(0o400)
            registration.open("xb").close()
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    state_dict = load_file(str(local_path), device="cpu")
    expected_keys = set(model.state_dict())
    observed_keys = set(state_dict)
    if len(observed_keys) != expected_key_count or observed_keys != expected_keys:
        raise RuntimeError(
            "Cosmos3 eval-weights state-dict keys do not match the runtime model"
        )
    model.load_state_dict(state_dict, strict=True)

    remove_lock = False
    with lock_path.open("a+b") as lock_stream:
        fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
        try:
            (completions_dir / consumer_id).open("xb").close()
            registrations = {path.name for path in registrations_dir.iterdir()}
            completions = {path.name for path in completions_dir.iterdir()}
            if len(registrations) > expected_local_consumers:
                raise RuntimeError("too many registered eval-weights consumers")
            if len(registrations) == expected_local_consumers:
                if completions != registrations:
                    return
                local_path.unlink()
                for path in registrations_dir.iterdir():
                    path.unlink()
                for path in completions_dir.iterdir():
                    path.unlink()
                registrations_dir.rmdir()
                completions_dir.rmdir()
                cache_dir.rmdir()
                remove_lock = True
        finally:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
    if remove_lock:
        lock_path.unlink()


def _load_local_eval_weights(
    model: nn.Module,
    eval_weights_path: str,
    *,
    expected_global_step: int,
    expected_key_count: int,
    expected_sha256: str,
    expected_size_bytes: int,
) -> None:
    receipt = validate_local_cosmos3_eval_weights(
        eval_weights_path,
        expected_global_step=expected_global_step,
        expected_key_count=expected_key_count,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        verify_sha256=False,
    )
    state_dict = torch.load(
        receipt["eval_weights_path"],
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    if not isinstance(state_dict, dict):
        raise RuntimeError("Cosmos3 local eval weights must contain a state dictionary")
    expected_keys = set(model.state_dict())
    observed_keys = set(state_dict)
    if len(observed_keys) != expected_key_count or observed_keys != expected_keys:
        raise RuntimeError(
            "Cosmos3 local eval-weights keys do not match the runtime model"
        )
    model.load_state_dict(state_dict, strict=True)


class Cosmos3PolicyForRLinf(nn.Module, BasePolicy):
    """Map RLinf's policy contract to the current Cosmos3 adapter."""

    _no_split_modules = ["MoTDecoderLayer"]
    _no_split_names: list[str] = []

    def __init__(self, core: nn.Module) -> None:
        super().__init__()
        self.core = core

    def forward(self, forward_type=ForwardType.DEFAULT, **kwargs):
        if forward_type != ForwardType.DEFAULT:
            raise NotImplementedError("Cosmos3 supports the default PPO forward only")
        return self.default_forward(**kwargs)

    def set_global_step(self, global_step: int) -> None:
        self.core.set_global_step(global_step)

    def set_training_seed(self, seed: int) -> None:
        self.core.set_training_seed(seed)

    def set_evaluation_seed(self, seed: int) -> None:
        self.core.set_evaluation_seed(seed)

    def gradient_checkpointing_enable(
        self,
        gradient_checkpointing_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.core.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs
        )

    def stochastic_denoise_step_count(self) -> int:
        return int(self.core.stochastic_denoise_step_count())

    def _trajectory_rng_identity(
        self,
        env_obs: dict[str, Any],
        *,
        mode: str,
        batch_size: int,
    ) -> dict[str, torch.Tensor] | None:
        if not bool(getattr(self.core, "stateless_trajectory_rng", False)):
            return None
        required = ["task_id", "init_state_id", "chunk_index"]
        if mode == "train":
            required.extend(("trajectory_slot", "episode_index"))
        identity = {}
        for field in required:
            env_key = _ACTION_RNG_ENV_FIELDS[field]
            value = env_obs.get(env_key)
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"Cosmos3 stateless trajectory RNG requires tensor {env_key!r}"
                )
            if value.numel() != batch_size:
                raise ValueError(
                    f"Cosmos3 trajectory RNG field {env_key!r} has "
                    f"{value.numel()} values for batch {batch_size}"
                )
            identity[field] = value
        replica_key = _ACTION_RNG_ENV_FIELDS["replica_id"]
        if mode == "eval" and replica_key in env_obs:
            replica_id = env_obs[replica_key]
            if not isinstance(replica_id, torch.Tensor):
                raise ValueError(
                    f"Cosmos3 stateless trajectory RNG requires tensor {replica_key!r}"
                )
            if replica_id.numel() != batch_size:
                raise ValueError(
                    f"Cosmos3 trajectory RNG field {replica_key!r} has "
                    f"{replica_id.numel()} values for batch {batch_size}"
                )
            identity["replica_id"] = replica_id
        return identity

    def _onestep_denoise_logprobs(
        self,
        logprobs: torch.Tensor,
        denoise_inds: int | torch.Tensor,
        is_replay: bool,
    ) -> torch.Tensor:
        if is_replay:
            if logprobs.ndim != 3:
                raise ValueError(
                    "Cosmos3 one-step replay log-probs must have shape [B,T,A]"
                )
            return logprobs
        if (
            logprobs.ndim != 4
            or logprobs.shape[1] != self.stochastic_denoise_step_count()
        ):
            raise ValueError(
                "Cosmos3 behavior log-probs must retain every stochastic "
                "transition with shape [B,K,T,A]"
            )
        steps = torch.as_tensor(
            denoise_inds,
            device=logprobs.device,
            dtype=torch.long,
        ).reshape(-1)
        if steps.numel() == 1:
            steps = steps.expand(logprobs.shape[0])
        elif steps.numel() != logprobs.shape[0]:
            raise ValueError(
                "selected_denoise_step must be scalar or contain one value per sample"
            )
        if torch.any((steps < 0) | (steps >= logprobs.shape[1])):
            raise ValueError("selected_denoise_step is outside the stochastic chain")
        return logprobs[
            torch.arange(logprobs.shape[0], device=logprobs.device),
            steps,
        ]

    def predict_action_batch(
        self,
        env_obs: dict[str, Any],
        mode: str = "train",
        **_kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        main_images = env_obs["main_images"]
        wrist_images = env_obs["wrist_images"]
        task_descriptions = env_obs.get("task_descriptions")
        batch_size = int(main_images.shape[0])
        if mode == "task2_imagined_eval":
            actions, rollout = self.core.predict_imagined_eval(
                main_images,
                wrist_images,
                task_descriptions,
                rng_identity=self._trajectory_rng_identity(
                    env_obs,
                    mode="eval",
                    batch_size=batch_size,
                ),
            )
            return actions, {
                "prev_logprobs": None,
                "prev_values": None,
                "forward_inputs": {"action_chain": rollout["action_chain"]},
            }
        if mode == "eval":
            actions = self.core.predict_eval(
                main_images,
                wrist_images,
                task_descriptions,
                rng_identity=self._trajectory_rng_identity(
                    env_obs,
                    mode="eval",
                    batch_size=batch_size,
                ),
            )
            return actions, {
                "prev_logprobs": None,
                "prev_values": None,
                "forward_inputs": {},
            }
        if mode != "train":
            raise ValueError(f"unsupported Cosmos3 policy mode {mode!r}")

        actions, rollout = self.core.predict_train(
            main_images,
            wrist_images,
            task_descriptions,
            rng_identity=self._trajectory_rng_identity(
                env_obs,
                mode="train",
                batch_size=batch_size,
            ),
        )
        forward_inputs = {
            "main_images": main_images,
            "wrist_images": wrist_images,
            "joint_latent_chain": rollout["joint_latent_chain"],
            "flow_velocity_chain": rollout["flow_velocity_chain"],
            "action_chain": rollout["action_chain"],
            "denoise_inds": rollout["denoise_inds"],
            "language_cache_ids": rollout["language_cache_ids"],
        }
        return actions, {
            "prev_logprobs": rollout["prev_logprobs"],
            "prev_values": None,
            "forward_inputs": forward_inputs,
        }

    def default_forward(
        self,
        forward_inputs: dict[str, torch.Tensor],
        compute_logprobs: bool = True,
        compute_entropy: bool = False,
        compute_values: bool = False,
        **kwargs,
    ) -> dict[str, Any]:
        if not compute_logprobs:
            raise ValueError("Cosmos3 PPO forward requires compute_logprobs=true")
        if compute_values:
            raise ValueError("Cosmos3 actor-only PPO does not compute critic values")
        k_ratio_mode = kwargs.get("k_ratio_mode")
        if k_ratio_mode != "onestep_denoise_log":
            raise ValueError(
                "Cosmos3 DreamRL G2 requires k_ratio_mode=onestep_denoise_log"
            )
        selected_denoise_step = kwargs.get("selected_denoise_step")
        if selected_denoise_step is None:
            raise ValueError(
                "Cosmos3 DreamRL G2 replay requires selected_denoise_step"
            )
        language_cache_ids = forward_inputs.get("language_cache_ids")
        if (
            not isinstance(language_cache_ids, torch.Tensor)
            or language_cache_ids.dtype != torch.int64
            or language_cache_ids.ndim != 1
            or language_cache_ids.shape[0] != forward_inputs["main_images"].shape[0]
        ):
            raise ValueError(
                "Cosmos3 language cache IDs must have shape [B] and dtype int64"
            )
        replay_inputs = {
            key: forward_inputs[key]
            for key in (
                "main_images",
                "wrist_images",
                "joint_latent_chain",
                "flow_velocity_chain",
                "action_chain",
                "denoise_inds",
                "language_cache_ids",
            )
        }
        logprobs = self.core.replay(
            **replay_inputs,
            selected_denoise_step=selected_denoise_step,
            replay_prefix_mode=str(kwargs.get("replay_prefix_mode", "detached")),
        ).float()
        logprobs = self._onestep_denoise_logprobs(
            logprobs,
            selected_denoise_step,
            is_replay=True,
        )
        prev_logprobs = kwargs.get("prev_logprobs")
        if not isinstance(prev_logprobs, torch.Tensor):
            raise ValueError("Cosmos3 DreamRL G2 replay requires behavior log-probs")
        prev_logprobs = self._onestep_denoise_logprobs(
            prev_logprobs,
            selected_denoise_step,
            is_replay=False,
        ).float()
        entropy = torch.zeros_like(logprobs)
        if compute_entropy:
            entropy = -logprobs.detach()
        return {
            "logprobs": logprobs,
            "prev_logprobs": prev_logprobs,
            "values": None,
            "entropy": entropy,
        }


def get_model(cfg: DictConfig, torch_dtype=None) -> Cosmos3PolicyForRLinf:
    del torch_dtype
    adapter = _load_cosmos_adapter(str(cfg.cosmos3.source_path))
    options = OmegaConf.to_container(
        cfg.cosmos3.get("policy_options", {}), resolve=True
    )
    core = adapter.load_cosmos3_action_policy(
        checkpoint_path=str(cfg.model_path),
        vae_path=str(cfg.cosmos3.vae_path),
        tokenizer_path=str(cfg.cosmos3.tokenizer_path),
        model_variant=str(cfg.cosmos3.get("model_variant", "nano")),
        task_prompt=str(cfg.cosmos3.task_prompt),
        seed=int(cfg.get("seed", 0)),
        policy_options=options,
    )
    model = Cosmos3PolicyForRLinf(core)
    initializer_cfg = cfg.cosmos3.get("initializer")
    model._cosmos3_initialization_receipt = _cosmos3_dcp_initialization_receipt(
        str(cfg.model_path),
        key_count=len(model.state_dict()),
        initializer=(
            None
            if initializer_cfg is None
            else OmegaConf.to_container(initializer_cfg, resolve=True)
        ),
    )
    paired_snapshot = cfg.cosmos3.get("paired_eval_snapshot")
    if paired_snapshot:
        if cfg.cosmos3.get("eval_weights_uri") or cfg.cosmos3.get("eval_weights_path"):
            raise ValueError("paired snapshot and legacy eval weights are exclusive")
        from rlinf.utils.task2_paired_io import load_snapshot

        load_snapshot(
            model, str(paired_snapshot),
            expected_step=int(cfg.cosmos3.eval_weights_global_step),
        )
    eval_weights_uri = cfg.cosmos3.get("eval_weights_uri")
    eval_weights_path = cfg.cosmos3.get("eval_weights_path")
    if eval_weights_uri and eval_weights_path:
        raise ValueError(
            "cosmos3 eval_weights_uri and eval_weights_path are mutually exclusive"
        )
    if eval_weights_uri:
        expected_global_step = cfg.cosmos3.get("eval_weights_global_step")
        if isinstance(expected_global_step, bool) or not isinstance(
            expected_global_step, int
        ):
            raise ValueError(
                "cosmos3.eval_weights_global_step must be an integer when eval weights are set"
            )
        _load_s3_eval_weights(
            model,
            str(eval_weights_uri),
            expected_global_step=expected_global_step,
            expected_key_count=int(cfg.cosmos3.eval_weights_key_count),
            expected_local_consumers=int(
                cfg.cosmos3.get("eval_weights_local_consumers", 1)
            ),
        )
    elif eval_weights_path:
        expected_global_step = cfg.cosmos3.get("eval_weights_global_step")
        if isinstance(expected_global_step, bool) or not isinstance(
            expected_global_step, int
        ):
            raise ValueError(
                "cosmos3.eval_weights_global_step must be an integer when eval weights are set"
            )
        expected_sha256 = cfg.cosmos3.get("eval_weights_sha256")
        if not isinstance(expected_sha256, str):
            raise ValueError(
                "cosmos3.eval_weights_sha256 is required for local eval weights"
            )
        expected_size_bytes = cfg.cosmos3.get("eval_weights_size_bytes")
        if isinstance(expected_size_bytes, bool) or not isinstance(
            expected_size_bytes, int
        ):
            raise ValueError(
                "cosmos3.eval_weights_size_bytes is required for local eval weights"
            )
        _load_local_eval_weights(
            model,
            str(eval_weights_path),
            expected_global_step=expected_global_step,
            expected_key_count=int(cfg.cosmos3.eval_weights_key_count),
            expected_sha256=expected_sha256,
            expected_size_bytes=expected_size_bytes,
        )
    return model
