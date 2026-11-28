# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cosmos3-Edge Task2 imagined environment.

This environment intentionally has no LIBERO simulator dependency.  A reset is
loaded from a sealed 50-state two-camera pool, each policy chunk is passed to an
independent frozen forward-dynamics runtime, and the complete 240 successor
frames are scored by an independent frozen reward model.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from rlinf.envs.world_model.base_world_env import BaseWorldEnv
from rlinf.utils.embodied_on_policy import fingerprint_named_state

TASK_ID = 1
TASK_NAME = (
    "libero_sim/"
    "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"
)
TASK_PROMPT = (
    "pick up the black bowl next to the ramekin and place it on the plate"
)
LANGUAGE_CACHE_ID = 5

FD_DCP_URI = (
    "s3://GearHome/release/INPUT_REQUIRED"
    "checkpoints/iter_000010000/dcp"
)
FD_DCP_MANIFEST_SHA256 = (
    "8fc3cf643c671c6f403f1939874c27cdb6c6fc18baf3be84d8b706b3380fe039"
)
FD_FRAMEWORK_SHA = "67a53a1160088b4806220515b71c380c3cd3aed9"
REWARD_MODEL_URI = (
    "s3://GearHome/release/INPUT_REQUIRED"
    "parity_policy_init/seed42/candidate/train/checkpoint.pt"
)
REWARD_MODEL_SHA256 = (
    "87e63ed6c5dc46c3a06f1738435ff3d64a02531193dad2d37d34bb5d9f24b439"
)
REWARD_MODEL_THRESHOLD = 0.869612455368042
REWARD_MODEL_TOP_K = 2
TERMINAL_SUCCESS_REWARD = 5.0

_HEIGHT = 256
_VIEW_WIDTH = 256
_JOINED_WIDTH = 512
_ACTION_CHUNK = 16
_FD_ACTION_DIM = 10
_FD_VIDEO_FRAMES = 17
_SUCCESSOR_FRAMES = 16
_EPISODE_CHUNKS = 15
_TRAJECTORY_FRAMES = 240
_RM_WINDOW_ENDS = tuple(range(64, 241, 4))
_CANONICAL_STATE_COUNT = 50
_QUEUE_TASK_OFFSET = TASK_ID * _CANONICAL_STATE_COUNT
_ACTION_CONTRACT = {
    "policy_replay_action_chain": ["B", "K", 16, 64],
    "policy_replay_action_space": "quantile_rot_model_space",
    "policy_replay_role": "grpo_logprob_replay_only_unchanged",
    "fd_action_source": (
        "prepare_actions_for_libero(copy(rollout_result.actions)).executed_libero7"
    ),
    "fd_action_transform": (
        "dreamrl_cosmos3.joint_policy_fd.dataset._axisangle7_to_rot6d10"
    ),
    "fd_action": ["B", 16, 10],
    "fd_action_space": "canonical_raw_rot6d10",
    "fd_action_normalization": None,
    "fd_gripper_semantics": "executed_exact_minus1_plus1",
}


def _canonical_reset_state_id(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("Task2 reset_state_id must be an integer")
    observed = int(value)
    if 0 <= observed < _CANONICAL_STATE_COUNT:
        return observed
    if _QUEUE_TASK_OFFSET <= observed < _QUEUE_TASK_OFFSET + _CANONICAL_STATE_COUNT:
        return observed - _QUEUE_TASK_OFFSET
    raise ValueError("Task2 reset_state_id must be canonical 0..49 or queue 50..99")


def _cfg_get(cfg: Any, name: str, default: Any = None) -> Any:
    getter = getattr(cfg, "get", None)
    if callable(getter):
        return getter(name, default)
    return getattr(cfg, name, default)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(value: Any, name: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _jsonable(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must return a mapping")
    result = dict(value)
    try:
        json.dumps(result, allow_nan=False, sort_keys=True)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be JSON serializable") from error
    return result


def _factory_kwargs(section: Any) -> dict[str, Any]:
    value = _cfg_get(section, "factory_kwargs", {})
    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError("factory_kwargs must be a mapping")
    return dict(value)


def _load_factory_component(section: Any, role: str) -> Any:
    factory_spec = _cfg_get(section, "factory")
    if not isinstance(factory_spec, str) or ":" not in factory_spec:
        raise ValueError(f"{role}.factory must use module:callable syntax")
    source_path = _cfg_get(section, "source_path")
    if source_path not in (None, ""):
        source_root = Path(str(source_path)).resolve(strict=True)
        if not source_root.is_dir():
            raise NotADirectoryError(source_root)
        source_text = str(source_root)
        if source_text not in sys.path:
            sys.path.insert(0, source_text)
    module_name, attribute_name = factory_spec.split(":", 1)
    factory = getattr(importlib.import_module(module_name), attribute_name)
    if not callable(factory):
        raise TypeError(f"{role}.factory is not callable: {factory_spec}")
    component = factory(cfg=section, **_factory_kwargs(section))
    if component is None:
        raise RuntimeError(f"{role}.factory returned None")
    return component


def _runtime_module(runtime: Any, role: str) -> nn.Module:
    module = (
        runtime
        if isinstance(runtime, nn.Module)
        else getattr(runtime, "model", None)
    )
    if not isinstance(module, nn.Module):
        raise TypeError(f"{role} runtime must be an nn.Module or expose .model")
    return module


def _freeze_runtime(runtime: Any, role: str) -> nn.Module:
    module = _runtime_module(runtime, role)
    module.requires_grad_(False)
    module.eval()
    eval_method = getattr(runtime, "eval", None)
    if callable(eval_method):
        eval_method()
    _assert_runtime_frozen(runtime, role)
    return module


def _assert_runtime_frozen(runtime: Any, role: str) -> None:
    module = _runtime_module(runtime, role)
    trainable = [
        name for name, value in module.named_parameters() if value.requires_grad
    ]
    gradients = [
        name for name, value in module.named_parameters() if value.grad is not None
    ]
    training = [name for name, value in module.named_modules() if value.training]
    if trainable or gradients or training:
        raise RuntimeError(
            f"{role} runtime is not frozen: trainable={trainable[:3]} "
            f"gradients={gradients[:3]} training={training[:3]}"
        )


def _runtime_fingerprint(runtime: Any, role: str) -> dict[str, Any]:
    fingerprint = getattr(runtime, "fingerprint", None)
    if callable(fingerprint):
        value = fingerprint()
        if isinstance(value, str):
            _require_sha256(value, f"{role} state fingerprint")
            value = {"state_sha256": value, "coverage": "runtime_defined"}
        return _jsonable(value, f"{role}.fingerprint")
    module = _runtime_module(runtime, role)
    state = module.state_dict()
    names = tuple(sorted(state))
    if not names:
        raise RuntimeError(f"{role} runtime has no state to fingerprint")
    result = fingerprint_named_state(state, names)
    result.update({"coverage": "sampled_all_named_state", "state_count": len(names)})
    return _jsonable(result, f"{role}.fingerprint")


def _runtime_identity(runtime: Any, role: str) -> dict[str, Any]:
    identity = getattr(runtime, "artifact_identity", None)
    if not callable(identity):
        raise TypeError(f"{role} runtime must expose artifact_identity()")
    result = _jsonable(identity(), f"{role}.artifact_identity")
    uri = result.get("checkpoint_uri", result.get("uri"))
    sha256 = result.get(
        "checkpoint_manifest_sha256",
        result.get("checkpoint_sha256", result.get("sha256")),
    )
    if not isinstance(uri, str) or not uri:
        raise ValueError(f"{role} artifact identity omitted checkpoint URI")
    _require_sha256(sha256, f"{role} artifact SHA-256")
    result["checkpoint_uri"] = uri
    result["sha256"] = sha256
    return result


class Task2InitialObservationPool:
    """Immutable canonical 0..49 reset provider backed by sealed NPZ objects."""

    def __init__(
        self,
        root: str | Path,
        expected_manifest_sha256: str,
        expected_completion_sha256: str,
    ):
        requested_root = Path(root)
        if requested_root.is_symlink() or not requested_root.is_dir():
            raise FileNotFoundError(
                f"Task2 initial-observation pool must be a directory: {requested_root}"
            )
        self.root = requested_root.resolve(strict=True)
        self.manifest_path = self._regular_file("POOL_MANIFEST.json")
        self.completion_path = self._regular_file("POOL_COMPLETE.json")
        self.manifest_sha256 = _sha256_file(self.manifest_path)
        self.completion_sha256 = _sha256_file(self.completion_path)
        if self.manifest_sha256 != _require_sha256(
            expected_manifest_sha256, "initial-observation manifest SHA-256"
        ):
            raise ValueError("Task2 initial-observation manifest SHA-256 differs")
        if self.completion_sha256 != _require_sha256(
            expected_completion_sha256, "initial-observation completion SHA-256"
        ):
            raise ValueError("Task2 initial-observation completion SHA-256 differs")
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        completion = json.loads(self.completion_path.read_text(encoding="utf-8"))
        expected_identity = {
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "task_prompt": TASK_PROMPT,
            "language_cache_id": LANGUAGE_CACHE_ID,
        }
        if (
            not isinstance(self.manifest, dict)
            or self.manifest.get("schema_version") != 1
            or self.manifest.get("kind") != "task2_canonical_initial_observation_pool"
            or self.manifest.get("identity") != expected_identity
            or self.manifest.get("reset_state_ids") != list(range(50))
        ):
            raise ValueError("Task2 initial-observation manifest identity differs")
        records = self.manifest.get("objects")
        if not isinstance(records, list) or len(records) != _CANONICAL_STATE_COUNT:
            raise ValueError("Task2 initial-observation pool must contain 50 objects")
        self.records: dict[int, dict[str, Any]] = {}
        for expected_id, record in enumerate(records):
            if not isinstance(record, dict) or record.get("reset_state_id") != expected_id:
                raise ValueError("Task2 initial-observation object order differs")
            filename = record.get("filename")
            if filename != f"state_{expected_id:03d}.npz":
                raise ValueError("Task2 initial-observation filename differs")
            path = self._regular_file(filename)
            if (
                _sha256_file(path) != _require_sha256(record.get("sha256"), "x0 object SHA-256")
                or path.stat().st_size != record.get("size_bytes")
            ):
                raise ValueError(f"Task2 x0 object identity differs: {filename}")
            self.records[expected_id] = dict(record)
        if (
            not isinstance(completion, dict)
            or completion.get("schema_version") != 1
            or completion.get("kind") != "task2_canonical_initial_observation_pool_complete"
            or completion.get("status") != "complete"
            or completion.get("manifest_sha256") != self.manifest_sha256
            or completion.get("object_count") != _CANONICAL_STATE_COUNT
        ):
            raise ValueError("Task2 initial-observation completion receipt differs")

    def _regular_file(self, name: str) -> Path:
        path = self.root / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != self.root:
            raise FileNotFoundError(f"Task2 pool object must be regular: {path}")
        return path.resolve(strict=True)

    def load(self, reset_state_id: int) -> dict[str, Any]:
        canonical_id = _canonical_reset_state_id(reset_state_id)
        record = self.records[canonical_id]
        path = self._regular_file(str(record["filename"]))
        with np.load(path, allow_pickle=False) as payload:
            if set(payload.files) != {"front", "wrist"}:
                raise ValueError("Task2 x0 NPZ must contain exactly front,wrist")
            front = np.asarray(payload["front"])
            wrist = np.asarray(payload["wrist"])
        expected_shape = (_HEIGHT, _VIEW_WIDTH, 3)
        for name, image in (("front", front), ("wrist", wrist)):
            if image.shape != expected_shape or image.dtype != np.uint8:
                raise ValueError(f"Task2 x0 {name} must be uint8 {expected_shape}")
            expected_hash = _require_sha256(record.get(f"{name}_sha256"), f"{name} SHA-256")
            if hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest() != expected_hash:
                raise ValueError(f"Task2 x0 {name} content hash differs")
        return {
            "front": np.ascontiguousarray(front),
            "wrist": np.ascontiguousarray(wrist),
            "task_id": TASK_ID,
            "init_state_id": canonical_id,
            "reset_state_id": canonical_id,
            "prompt": TASK_PROMPT,
            "language_cache_id": LANGUAGE_CACHE_ID,
        }

    def artifact_identity(self) -> dict[str, Any]:
        return {
            "completion_path": str(self.completion_path),
            "completion_sha256": self.completion_sha256,
            "manifest_path": str(self.manifest_path),
            "manifest_sha256": self.manifest_sha256,
            "object_count": _CANONICAL_STATE_COUNT,
            "reset_state_ids": list(range(_CANONICAL_STATE_COUNT)),
        }


class Cosmos3EdgeImaginedTask2Env(BaseWorldEnv):
    """Strict 15-chunk Task2 Policy -> FD -> RM imagined rollout."""

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info=None,
        record_metrics=True,
        *,
        fd_runtime: Any | None = None,
        reward_runtime: Any | None = None,
        reset_provider: Any | None = None,
    ):
        self._validate_config(cfg, int(num_envs))
        self.group_size = int(cfg.group_size)
        self.seed_offset = int(seed_offset)
        self._generator = np.random.default_rng(int(cfg.seed) + self.seed_offset)
        self._reset_provider_override = reset_provider
        super().__init__(
            cfg,
            int(num_envs),
            self.seed_offset,
            int(total_num_processes),
            worker_info,
            record_metrics,
        )

        self.fd_runtime = (
            fd_runtime
            if fd_runtime is not None
            else _load_factory_component(cfg.fd, "fd")
        )
        self.reward_runtime = (
            reward_runtime
            if reward_runtime is not None
            else _load_factory_component(cfg.reward_model, "reward_model")
        )
        self._fd_module = _freeze_runtime(self.fd_runtime, "FD")
        self._rm_module = _freeze_runtime(self.reward_runtime, "RM")
        self._validate_component_identities()
        self._move_components(self.device)
        self._initial_fd_fingerprint = _runtime_fingerprint(self.fd_runtime, "FD")
        self._initial_rm_fingerprint = _runtime_fingerprint(self.reward_runtime, "RM")

        self.current_composite: np.ndarray | None = None
        self.current_state = np.zeros((self.num_envs, 8), dtype=np.float32)
        self.task_descriptions = [TASK_PROMPT] * self.num_envs
        self.task_ids = np.full(self.num_envs, TASK_ID, dtype=np.int64)
        self.init_state_ids = np.zeros(self.num_envs, dtype=np.int64)
        self.transport_reset_state_ids = np.full(
            self.num_envs, _QUEUE_TASK_OFFSET, dtype=np.int64
        )
        self.reset_state_ids = np.zeros(self.num_envs, dtype=np.int64)
        self.routed_reset_identity_verified = np.zeros(
            self.num_envs, dtype=bool
        )
        self.routed_reset_identity_reset_state_ids = np.full(
            self.num_envs, -1, dtype=np.int64
        )
        self._last_routed_reset_identity_evidence: list[dict[str, Any]] = []
        self._trajectory_front: np.ndarray | None = None
        self._trajectory_wrist: np.ndarray | None = None
        self._trajectory_actions: np.ndarray | None = None
        self._initial_front: np.ndarray | None = None
        self._initial_wrist: np.ndarray | None = None
        self._frame_count = 0
        self._chunk_index = 0
        self._action_rng_episode_indices = np.full(self.num_envs, -1, dtype=np.int64)
        self._scheduled_trajectory_slot_base: int | None = None
        self._scheduled_episode_index: int | None = None
        self._last_terminal_payload: dict[str, Any] | None = None
        self._last_rm_details: dict[str, torch.Tensor] | None = None
        self._last_rm_repeat_report: dict[str, Any] | None = None
        self._first_fd_chunk_canary_passed = False
        self._fd_seconds = 0.0
        self._rm_seconds = 0.0
        self._is_offloaded = False

    @staticmethod
    def _validate_config(cfg: Any, num_envs: int) -> None:
        expected_identity = {
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "task_prompt": TASK_PROMPT,
            "language_cache_id": LANGUAGE_CACHE_ID,
        }
        for name, expected in expected_identity.items():
            if _cfg_get(cfg, name) != expected:
                raise ValueError(
                    f"Task2 imagined config {name}={_cfg_get(cfg, name)!r}, "
                    f"expected {expected!r}"
                )
        expected_scalars = {
            "action_chunk": _ACTION_CHUNK,
            "action_dim": _FD_ACTION_DIM,
            "model_output_frames": _FD_VIDEO_FRAMES,
            "successor_frames_per_chunk": _SUCCESSOR_FRAMES,
            "episode_chunks": _EPISODE_CHUNKS,
            "max_episode_steps": _TRAJECTORY_FRAMES,
            "max_steps_per_rollout_epoch": _TRAJECTORY_FRAMES,
            "max_action_transitions": _TRAJECTORY_FRAMES,
        }
        for name, expected in expected_scalars.items():
            if int(_cfg_get(cfg, name, -1)) != expected:
                raise ValueError(
                    f"Task2 imagined config {name} must equal {expected}"
                )
        if list(_cfg_get(cfg, "condition_shape", ())) != [3, _HEIGHT, _JOINED_WIDTH]:
            raise ValueError("Task2 imagined condition_shape must be [3,256,512]")
        if bool(_cfg_get(cfg, "auto_reset", True)):
            raise ValueError("Task2 imagined environment requires auto_reset=false")
        diagnostic_smoke = bool(_cfg_get(cfg, "diagnostic_smoke", False))
        expected_rollout_epoch = 1 if diagnostic_smoke else 8
        if (
            int(_cfg_get(cfg, "group_size", -1)) != 8
            or int(_cfg_get(cfg, "total_num_envs", -1)) != 64
            or int(_cfg_get(cfg, "rollout_epoch", -1))
            != expected_rollout_epoch
        ):
            profile = "diagnostic smoke" if diagnostic_smoke else "formal run"
            raise ValueError(
                f"Task2 {profile} requires total_num_envs=64, "
                f"rollout_epoch={expected_rollout_epoch}, group_size=8"
            )
        if num_envs != 8:
            raise ValueError("Task2 each env rank must own one complete 8-trajectory group")

        fd = _cfg_get(cfg, "fd")
        reward = _cfg_get(cfg, "reward_model")
        if fd is None or reward is None:
            raise ValueError("Task2 imagined config requires fd and reward_model")
        if _cfg_get(fd, "checkpoint_uri") == FD_DCP_URI:
            if _cfg_get(fd, "checkpoint_manifest_sha256") != FD_DCP_MANIFEST_SHA256:
                raise ValueError("Task2 FD Joint step10000 manifest SHA-256 differs")
        else:
            from dreamrl_cosmos3.task2_wm_comparison.contracts import selected_checkpoint

            selected_checkpoint(
                _cfg_get(fd, "checkpoint_uri"), _cfg_get(fd, "checkpoint_manifest_sha256")
            )
        if _cfg_get(fd, "framework_sha") != FD_FRAMEWORK_SHA:
            raise ValueError("Task2 FD framework revision differs")
        if _cfg_get(fd, "action_normalization", "missing") is not None:
            raise ValueError("Task2 FD requires action_normalization=null")
        fd_action_contract = {
            "action_source": (
                "prepare_actions_for_libero(copy(rollout_result.actions))."
                "executed_libero7"
            ),
            "action_transform": (
                "dreamrl_cosmos3.joint_policy_fd.dataset._axisangle7_to_rot6d10"
            ),
            "action_space": "canonical_raw_rot6d10",
            "gripper_semantics": "executed_exact_minus1_plus1",
        }
        for name, expected in fd_action_contract.items():
            if _cfg_get(fd, name) != expected:
                raise ValueError(f"Task2 FD {name} differs from raw10 contract")
        if _cfg_get(reward, "checkpoint_uri") != REWARD_MODEL_URI:
            raise ValueError("Task2 RM checkpoint URI differs")
        if _cfg_get(reward, "checkpoint_sha256") != REWARD_MODEL_SHA256:
            raise ValueError("Task2 RM checkpoint SHA-256 differs")
        if float(_cfg_get(reward, "threshold", math.nan)) != REWARD_MODEL_THRESHOLD:
            raise ValueError("Task2 RM threshold differs")
        reward_contract = {
            "camera_order": ["front", "wrist"],
            "trajectory_frames": 240,
            "frames_per_window": 8,
            "window_end_start": 64,
            "window_end_stop": 240,
            "window_stride": 4,
            "window_count": 45,
            "episode_aggregation": "lifetime_top2_mean",
            "top_k": REWARD_MODEL_TOP_K,
            "task_conditioned": False,
            "loss": "plain_cross_entropy",
            "candidate_status": "candidate_not_promoted",
            "reward_output": "binary",
            "reward_value": TERMINAL_SUCCESS_REWARD,
        }
        for name, expected in reward_contract.items():
            actual = _cfg_get(reward, name)
            if OmegaConf.is_list(actual):
                actual = list(actual)
            if actual != expected:
                raise ValueError(
                    f"Task2 RM config {name}={actual!r}, expected {expected!r}"
                )

    def _build_dataset(self, cfg):
        if self._reset_provider_override is not None:
            return self._reset_provider_override
        return Task2InitialObservationPool(
            str(cfg.initial_observation_pool_path),
            str(cfg.initial_observation_pool_manifest_sha256),
            str(cfg.initial_observation_pool_completion_sha256),
        )

    def _validate_component_identities(self) -> None:
        fd_identity = _runtime_identity(self.fd_runtime, "FD")
        if (
            fd_identity["checkpoint_uri"] != _cfg_get(self.cfg.fd, "checkpoint_uri")
            or fd_identity["sha256"] != _cfg_get(self.cfg.fd, "checkpoint_manifest_sha256")
        ):
            raise RuntimeError("loaded FD artifact identity differs from the configured frozen checkpoint")
        singleton = fd_identity.get("historical_singleton_load")
        singleton_model = (
            singleton.get("model") if isinstance(singleton, Mapping) else None
        )
        parallelism = (
            singleton_model.get("parallelism_config")
            if isinstance(singleton_model, Mapping)
            else None
        )
        cuda_topology = (
            singleton.get("cuda_topology")
            if isinstance(singleton, Mapping)
            else None
        )
        if (
            not isinstance(singleton, Mapping)
            or singleton.get("status") != "passed"
            or singleton.get("mode") != "historical_singleton_non_dtensor"
            or singleton.get("default_process_group_initialized") is not False
            or not isinstance(singleton_model, Mapping)
            or singleton_model.get("distributed_tensor_count") != 0
            or singleton_model.get("encode_exact_durations") != [17, 61, 73]
            or singleton_model.get("max_num_tokens_after_packing") != 74000
            or parallelism
            != {
                "cfg_parallel_shard_degree": 1,
                "context_parallel_shard_degree": 1,
                "data_parallel_shard_degree": 1,
                "enable_inference_mode": True,
            }
            or not isinstance(cuda_topology, Mapping)
            or cuda_topology.get("cuda_device_count") != 1
            or cuda_topology.get("current_cuda_device") != 0
        ):
            raise RuntimeError("loaded FD is not the historical singleton topology")
        rm_identity = _runtime_identity(self.reward_runtime, "RM")
        if (
            rm_identity["checkpoint_uri"] != REWARD_MODEL_URI
            or rm_identity["sha256"] != REWARD_MODEL_SHA256
        ):
            raise RuntimeError("loaded RM artifact identity differs")
        threshold = float(getattr(self.reward_runtime, "threshold", math.nan))
        top_k = int(getattr(self.reward_runtime, "top_k", -1))
        reward_value = float(getattr(self.reward_runtime, "reward_value", math.nan))
        reward_output = str(getattr(self.reward_runtime, "reward_output", ""))
        if (
            threshold != REWARD_MODEL_THRESHOLD
            or top_k != REWARD_MODEL_TOP_K
            or reward_value != TERMINAL_SUCCESS_REWARD
            or reward_output != "binary"
        ):
            raise RuntimeError("loaded RM external binary-reward contract differs")

    def _move_components(self, device: torch.device) -> None:
        for runtime, module in (
            (self.fd_runtime, self._fd_module),
            (self.reward_runtime, self._rm_module),
        ):
            mover = getattr(runtime, "to", None)
            if callable(mover):
                mover(device)
            else:
                module.to(device)
        _assert_runtime_frozen(self.fd_runtime, "FD")
        _assert_runtime_frozen(self.reward_runtime, "RM")

    @property
    def info_logging_keys(self):
        return [
            "return",
            "success_once",
            "episode_len",
            "imagined_reward",
            "rm_episode_score",
            "binary_trigger",
            "group_reward_variance",
            "action_abs_max",
            "action_abs_ge_0_999_rate",
            "action_abs_gt_1_rate",
            "action_abs_gt_3_rate",
            "action_nonfinite_count",
            "fd_seconds",
            "rm_seconds",
        ]

    def update_reset_state_ids(self):
        """Validate the completed queue-owned reset without selecting a new state."""
        expected_shape = (self.num_envs,)
        for name in (
            "transport_reset_state_ids",
            "reset_state_ids",
            "init_state_ids",
            "task_ids",
            "routed_reset_identity_verified",
            "routed_reset_identity_reset_state_ids",
        ):
            if np.asarray(getattr(self, name)).shape != expected_shape:
                raise RuntimeError(f"Task2 queue-owned reset shape changed: {name}")
        canonical = np.asarray(
            [
                _canonical_reset_state_id(value)
                for value in self.transport_reset_state_ids
            ],
            dtype=np.int64,
        )
        if (
            not np.array_equal(self.reset_state_ids, canonical)
            or not np.array_equal(self.init_state_ids, canonical)
            or not np.all(np.asarray(self.task_ids) == TASK_ID)
            or not np.asarray(self.routed_reset_identity_verified).all()
            or not np.array_equal(
                self.routed_reset_identity_reset_state_ids, canonical
            )
        ):
            raise RuntimeError("Task2 queue-owned reset identity changed")
        return None

    def set_rollout_reset_state_id(self, reset_state_id: int) -> dict[str, int]:
        canonical_id = _canonical_reset_state_id(reset_state_id)
        self.transport_reset_state_ids.fill(int(reset_state_id))
        self.reset_state_ids.fill(canonical_id)
        self.init_state_ids.fill(canonical_id)
        self.routed_reset_identity_verified.fill(False)
        self.routed_reset_identity_reset_state_ids.fill(-1)
        self._last_routed_reset_identity_evidence = []
        return {
            "canonical_reset_state_id": canonical_id,
            "queue_transport_reset_state_id": int(reset_state_id),
            "reset_state_id": int(reset_state_id),
            "task_id": TASK_ID,
            "trajectory_count": self.num_envs,
        }

    def set_rollout_policy_rng_identity(
        self, *, trajectory_slot_base: int, episode_index: int
    ) -> dict[str, int]:
        if (
            type(trajectory_slot_base) is not int
            or trajectory_slot_base < 0
            or type(episode_index) is not int
            or episode_index < 0
        ):
            raise ValueError("scheduled policy RNG identity must be nonnegative")
        self._scheduled_trajectory_slot_base = trajectory_slot_base
        self._scheduled_episode_index = episode_index
        return {
            "trajectory_slot_base": trajectory_slot_base,
            "episode_index": episode_index,
        }

    def _policy_observation(self) -> dict[str, Any]:
        if self.current_composite is None:
            raise RuntimeError("Task2 imagined environment must be reset first")
        if self._scheduled_trajectory_slot_base is None:
            slot_base = self.seed_offset * self.num_envs
        else:
            slot_base = self._scheduled_trajectory_slot_base
        trajectory_slots = slot_base + np.arange(self.num_envs, dtype=np.int64)
        episode_indices = (
            self._action_rng_episode_indices
            if self._scheduled_episode_index is None
            else np.full(
                self.num_envs, self._scheduled_episode_index, dtype=np.int64
            )
        )
        return {
            "main_images": torch.from_numpy(
                self.current_composite[:, :, :_VIEW_WIDTH].copy()
            ),
            "wrist_images": torch.from_numpy(
                self.current_composite[:, :, _VIEW_WIDTH:].copy()
            ),
            "states": torch.from_numpy(self.current_state.copy()),
            "task_descriptions": list(self.task_descriptions),
            "__n2_action_rng_task_id": torch.from_numpy(self.task_ids.copy()),
            "__n2_action_rng_init_state_id": torch.from_numpy(
                self.init_state_ids.copy()
            ),
            "__n2_action_rng_chunk_index": torch.full(
                (self.num_envs,), self._chunk_index, dtype=torch.int64
            ),
            "__n2_action_rng_trajectory_slot": torch.from_numpy(trajectory_slots),
            "__n2_action_rng_episode_index": torch.from_numpy(
                episode_indices.copy()
            ),
        }

    def _infos(
        self,
        *,
        scores: torch.Tensor | None = None,
        binary: torch.Tensor | None = None,
        group_variance: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        terminal = scores is not None
        zeros = torch.zeros(self.num_envs, dtype=torch.float32)
        scores = zeros if scores is None else scores.detach().float().cpu()
        binary = (
            torch.zeros(self.num_envs, dtype=torch.bool)
            if binary is None
            else binary.detach().bool().cpu()
        )
        group_variance = (
            zeros if group_variance is None else group_variance.detach().float().cpu()
        )
        terminal_rewards = binary.float().mul(TERMINAL_SUCCESS_REWARD)
        action_stats = {
            "action_abs_max": zeros,
            "action_abs_ge_0_999_rate": zeros,
            "action_abs_gt_1_rate": zeros,
            "action_abs_gt_3_rate": zeros,
            "action_nonfinite_count": zeros,
        }
        if terminal:
            if self._trajectory_actions is None or self._frame_count != 240:
                raise RuntimeError("Task2 terminal action diagnostics are incomplete")
            actions = torch.from_numpy(self._trajectory_actions.copy()).float()
            finite = torch.isfinite(actions)
            absolute = torch.where(
                finite,
                actions.abs(),
                torch.full_like(actions, float("inf")),
            )
            action_stats = {
                "action_abs_max": absolute.amax(dim=(1, 2)),
                "action_abs_ge_0_999_rate": (absolute >= 0.999).float().mean(dim=(1, 2)),
                "action_abs_gt_1_rate": (absolute > 1.0).float().mean(dim=(1, 2)),
                "action_abs_gt_3_rate": (absolute > 3.0).float().mean(dim=(1, 2)),
                "action_nonfinite_count": (~finite).float().sum(dim=(1, 2)),
            }
        return {
            "episode": {
                "return": terminal_rewards.clone(),
                "success_once": binary.clone(),
                "episode_len": torch.full(
                    (self.num_envs,), int(self.elapsed_steps), dtype=torch.int64
                ),
                "imagined_reward": terminal_rewards.clone(),
                "rm_episode_score": scores.clone(),
                "binary_trigger": binary.float(),
                "group_reward_variance": group_variance.clone(),
                "fd_seconds": torch.full(
                    (self.num_envs,), self._fd_seconds, dtype=torch.float32
                ),
                "rm_seconds": torch.full(
                    (self.num_envs,), self._rm_seconds, dtype=torch.float32
                ),
                **{name: value.clone() for name, value in action_stats.items()},
            },
            "reset_state_id": torch.from_numpy(self.reset_state_ids.copy()),
            "task_id": torch.from_numpy(self.task_ids.copy()),
            "init_state_id": torch.from_numpy(self.init_state_ids.copy()),
            "imagined_reward": terminal_rewards.clone(),
            "rm_episode_score": scores.clone(),
            "binary_trigger": binary.clone(),
            "group_reward_variance": group_variance.clone(),
            "fd_seconds": torch.full(
                (self.num_envs,), self._fd_seconds, dtype=torch.float32
            ),
            "rm_seconds": torch.full(
                (self.num_envs,), self._rm_seconds, dtype=torch.float32
            ),
            **{name: value.clone() for name, value in action_stats.items()},
        }

    def reset(
        self,
        *,
        seed: Optional[Union[int, list[int]]] = None,
        options: Optional[dict] = None,
        reset_state_ids=None,
    ):
        if options is not None:
            raise ValueError("Task2 imagined reset does not accept simulator options")
        self.onload()
        if seed is not None:
            selected_seed = seed[0] if isinstance(seed, list) else seed
            self._generator = np.random.default_rng(int(selected_seed))
        if reset_state_ids is not None:
            values = np.asarray(reset_state_ids)
            if values.shape != (self.num_envs,):
                raise ValueError("Task2 reset_state_ids must have shape [8]")
            canonical = np.asarray(
                [_canonical_reset_state_id(value) for value in values],
                dtype=np.int64,
            )
            if not getattr(self, "_deterministic_evaluation_reset", False) and not np.all(
                canonical == canonical[0]
            ):
                raise ValueError("all eight GRPO group members must share one Task2 x0")
            self.transport_reset_state_ids = values.astype(np.int64, copy=True)
            self.reset_state_ids = canonical
            self.init_state_ids = canonical.copy()

        self.routed_reset_identity_verified.fill(False)
        self.routed_reset_identity_reset_state_ids.fill(-1)
        self._last_routed_reset_identity_evidence = []
        composites = []
        for lane, canonical_id in enumerate(self.reset_state_ids):
            sample = self.dataset.load(int(canonical_id))
            if not isinstance(sample, Mapping):
                raise TypeError("Task2 reset provider must return a mapping")
            expected_identity = {
                "task_id": TASK_ID,
                "init_state_id": int(canonical_id),
                "reset_state_id": int(canonical_id),
                "prompt": TASK_PROMPT,
                "language_cache_id": LANGUAGE_CACHE_ID,
            }
            for name, expected in expected_identity.items():
                if sample.get(name) != expected:
                    raise RuntimeError(
                        f"Task2 reset provider returned wrong {name}: "
                        f"{sample.get(name)!r}"
                    )
            front = np.asarray(sample.get("front"))
            wrist = np.asarray(sample.get("wrist"))
            for name, image in (("front", front), ("wrist", wrist)):
                if image.shape != (_HEIGHT, _VIEW_WIDTH, 3) or image.dtype != np.uint8:
                    raise ValueError(
                        f"Task2 reset {name} must be uint8 [256,256,3]"
                    )
            composites.append(np.concatenate((front, wrist), axis=1))
            self.routed_reset_identity_verified[lane] = True
            self.routed_reset_identity_reset_state_ids[lane] = int(canonical_id)
            self._last_routed_reset_identity_evidence.append(
                {
                    "canonical_reset_state_id": int(canonical_id),
                    "env_lane": lane,
                    "front_sha256": hashlib.sha256(
                        np.ascontiguousarray(front).tobytes()
                    ).hexdigest(),
                    "language_cache_id": LANGUAGE_CACHE_ID,
                    "task_id": TASK_ID,
                    "task_prompt": TASK_PROMPT,
                    "transport_reset_state_id": int(
                        self.transport_reset_state_ids[lane]
                    ),
                    "wrist_sha256": hashlib.sha256(
                        np.ascontiguousarray(wrist).tobytes()
                    ).hexdigest(),
                }
            )

        self.current_composite = np.ascontiguousarray(
            np.stack(composites), dtype=np.uint8
        )
        self._initial_front = self.current_composite[:, :, :_VIEW_WIDTH].copy()
        self._initial_wrist = self.current_composite[:, :, _VIEW_WIDTH:].copy()
        trajectory_shape = (
            self.num_envs,
            _TRAJECTORY_FRAMES,
            _HEIGHT,
            _VIEW_WIDTH,
            3,
        )
        self._trajectory_front = np.empty(trajectory_shape, dtype=np.uint8)
        self._trajectory_wrist = np.empty(trajectory_shape, dtype=np.uint8)
        self._trajectory_actions = np.empty(
            (self.num_envs, _TRAJECTORY_FRAMES, _FD_ACTION_DIM),
            dtype=np.float32,
        )
        self.current_state.fill(0)
        self._frame_count = 0
        self._chunk_index = 0
        self._fd_seconds = 0.0
        self._rm_seconds = 0.0
        self._action_rng_episode_indices += 1
        self._last_terminal_payload = None
        self._last_rm_details = None
        self._reset_metrics()
        self._is_start = False
        return self._policy_observation(), self._infos()

    def reset_for_deterministic_evaluation(
        self, reset_state_ids: np.ndarray
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Reset distinct canonical states without relaxing the training-group gate."""
        if getattr(self, "_deterministic_evaluation_reset", False):
            raise RuntimeError("nested Task2 deterministic evaluation reset")
        self._deterministic_evaluation_reset = True
        try:
            return self.reset(reset_state_ids=reset_state_ids)
        finally:
            self._deterministic_evaluation_reset = False

    def run_open_loop_paired_audit(
        self,
        reset_state_ids: np.ndarray,
        raw_fd_actions: np.ndarray,
        *,
        initial_front: np.ndarray,
        initial_wrist: np.ndarray,
    ) -> dict[str, Any]:
        """Replay raw 10D actions from the matching simulator x0 through FD."""
        actions = np.asarray(raw_fd_actions)
        if actions.shape != (self.num_envs, 240, 10) or actions.dtype != np.float32:
            raise ValueError("Task2 paired audit actions must be float32 [8,240,10]")
        if not np.isfinite(actions).all():
            raise ValueError("Task2 paired audit actions contain non-finite values")
        front = np.asarray(initial_front)
        wrist = np.asarray(initial_wrist)
        expected_x0_shape = (self.num_envs, _HEIGHT, _VIEW_WIDTH, 3)
        if (
            front.shape != expected_x0_shape
            or wrist.shape != expected_x0_shape
            or front.dtype != np.uint8
            or wrist.dtype != np.uint8
        ):
            raise ValueError(
                "Task2 paired audit simulator x0 must be uint8 [8,256,256,3]"
            )
        front = np.ascontiguousarray(front).copy()
        wrist = np.ascontiguousarray(wrist).copy()
        self.reset_for_deterministic_evaluation(reset_state_ids)
        self.current_composite = np.ascontiguousarray(
            np.concatenate((front, wrist), axis=2), dtype=np.uint8
        )
        self._initial_front = front.copy()
        self._initial_wrist = wrist.copy()
        for lane, evidence in enumerate(self._last_routed_reset_identity_evidence):
            evidence["front_sha256"] = hashlib.sha256(
                front[lane].tobytes()
            ).hexdigest()
            evidence["initial_observation_source"] = (
                "standalone_simulator_exact50"
            )
            evidence["wrist_sha256"] = hashlib.sha256(
                wrist[lane].tobytes()
            ).hexdigest()
        terminal_infos = None
        for chunk_index in range(15):
            start = chunk_index * 16
            _obs, _reward, _termination, _truncation, infos = self.chunk_step(
                actions[:, start : start + 16]
            )
            if chunk_index == 14:
                terminal_infos = infos[-1]
        if terminal_infos is None:
            raise AssertionError("Task2 paired audit omitted terminal FD result")
        if self._last_rm_details is None:
            raise AssertionError("Task2 paired audit omitted RM window details")
        return {
            "binary_trigger": terminal_infos["binary_trigger"].clone(),
            "front": self._trajectory_front.copy(),
            "initial_front": front,
            "initial_observation_source": "standalone_simulator_exact50",
            "initial_wrist": wrist,
            "rm_episode_score": terminal_infos["rm_episode_score"].clone(),
            "rm_top_scores": self._last_rm_details["top_scores"].clone(),
            "rm_window_scores": self._last_rm_details["window_scores"].clone(),
            "wrist": self._trajectory_wrist.copy(),
        }

    def score_real_paired_audit(
        self, front: np.ndarray, wrist: np.ndarray
    ) -> dict[str, torch.Tensor]:
        """Score real simulator frames with the same frozen external RM contract."""
        expected = (self.num_envs, 240, 256, 256, 3)
        front = np.asarray(front)
        wrist = np.asarray(wrist)
        if (
            front.shape != expected
            or wrist.shape != expected
            or front.dtype != np.uint8
            or wrist.dtype != np.uint8
        ):
            raise ValueError("Task2 paired real videos must be uint8 [8,240,256,256,3]")
        scores, binary, _variance = self._score_terminal(
            {
                "dones": torch.ones(self.num_envs, dtype=torch.bool),
                "rm_trajectory_complete": torch.ones(
                    self.num_envs, dtype=torch.bool
                ),
                "rm_front_trajectory": torch.from_numpy(
                    np.ascontiguousarray(front)
                ),
                "rm_wrist_trajectory": torch.from_numpy(
                    np.ascontiguousarray(wrist)
                ),
                "rm_episode_token": torch.arange(
                    self.num_envs, dtype=torch.int64
                ),
                "rm_task_id": torch.full(
                    (self.num_envs,), TASK_ID, dtype=torch.int64
                ),
                "rm_init_state_id": torch.from_numpy(
                    self.init_state_ids.copy()
                ),
            }
        )
        return {
            "binary_trigger": binary.clone(),
            "rm_episode_score": scores.clone(),
        }

    def _fd_device(self) -> torch.device:
        explicit = getattr(self.fd_runtime, "device", None)
        if explicit is not None:
            return torch.device(explicit)
        parameter = next(self._fd_module.parameters(), None)
        return self.device if parameter is None else parameter.device

    def _generate(self, actions: np.ndarray) -> np.ndarray:
        if self.current_composite is None:
            raise RuntimeError("Task2 imagined environment must be reset first")
        condition = (
            torch.from_numpy(self.current_composite.copy())
            .permute(0, 3, 1, 2)
            .contiguous()
            .to(self._fd_device())
        )
        action_tensor = torch.from_numpy(actions).to(self._fd_device())
        expected_condition = (self.num_envs, 3, _HEIGHT, _JOINED_WIDTH)
        if (
            tuple(condition.shape) != expected_condition
            or condition.dtype != torch.uint8
        ):
            raise RuntimeError("Task2 FD condition contract was violated")
        generate = getattr(self.fd_runtime, "generate", None)
        if not callable(generate):
            raise TypeError("FD runtime must expose generate(condition=, action=)")
        _assert_runtime_frozen(self.fd_runtime, "FD")
        started = time.perf_counter()
        with torch.inference_mode():
            generated = generate(condition=condition, action=action_tensor)
        elapsed = time.perf_counter() - started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("FD runtime duration was invalid")
        self._fd_seconds += elapsed
        if not isinstance(generated, torch.Tensor):
            raise TypeError("FD runtime must return a torch.Tensor")
        expected_output = (
            self.num_envs,
            3,
            _FD_VIDEO_FRAMES,
            _HEIGHT,
            _JOINED_WIDTH,
        )
        if tuple(generated.shape) != expected_output or generated.dtype != torch.uint8:
            raise ValueError(
                "FD output must be uint8 "
                f"{expected_output}, got {generated.dtype} {tuple(generated.shape)}"
            )
        # frame0 is the duplicated condition.  Only frame1..frame16 are
        # successor observations.
        successors = (
            generated[:, :, 1:]
            .permute(0, 2, 3, 4, 1)
            .contiguous()
            .cpu()
            .numpy()
        )
        expected_successors = (
            self.num_envs,
            _SUCCESSOR_FRAMES,
            _HEIGHT,
            _JOINED_WIDTH,
            3,
        )
        if successors.shape != expected_successors:
            raise RuntimeError("FD 17-to-16 successor-frame contract was violated")
        self._first_fd_chunk_canary_passed = True
        return np.ascontiguousarray(successors)

    def _terminal_payload(self) -> dict[str, Any]:
        if (
            self._trajectory_front is None
            or self._trajectory_wrist is None
            or self._trajectory_actions is None
            or self._initial_front is None
            or self._initial_wrist is None
            or self._frame_count != _TRAJECTORY_FRAMES
        ):
            raise RuntimeError("Task2 imagined terminal trajectory is incomplete")
        replicas = np.arange(self.num_envs, dtype=np.int64)
        tokens = (
            np.int64(self.seed_offset) * np.int64(1 << 40)
            + self.reset_state_ids.astype(np.int64) * np.int64(1 << 8)
            + replicas
        )
        return {
            "dones": torch.ones(self.num_envs, dtype=torch.bool),
            "rm_trajectory_complete": torch.ones(
                self.num_envs, dtype=torch.bool
            ),
            "rm_front_trajectory": torch.from_numpy(self._trajectory_front),
            "rm_wrist_trajectory": torch.from_numpy(self._trajectory_wrist),
            "rm_actions": torch.from_numpy(self._trajectory_actions),
            "rm_initial_front": torch.from_numpy(self._initial_front),
            "rm_initial_wrist": torch.from_numpy(self._initial_wrist),
            "rm_episode_token": torch.from_numpy(tokens),
            "rm_task_id": torch.from_numpy(self.task_ids.copy()),
            "rm_init_state_id": torch.from_numpy(self.init_state_ids.copy()),
            "rm_reset_state_id": torch.from_numpy(self.reset_state_ids.copy()),
            "rm_queue_transport_reset_state_id": torch.from_numpy(
                self.transport_reset_state_ids.copy()
            ),
            "rm_env_worker_rank": torch.full(
                (self.num_envs,), self.seed_offset, dtype=torch.int64
            ),
            "rm_replica": torch.from_numpy(replicas),
        }

    def _score_terminal(
        self, payload: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scorer = getattr(self.reward_runtime, "score_terminal_trajectories", None)
        if not callable(scorer):
            raise TypeError(
                "RM runtime must expose score_terminal_trajectories(observations)"
            )
        _assert_runtime_frozen(self.reward_runtime, "RM")
        before = _runtime_fingerprint(self.reward_runtime, "RM")
        started = time.perf_counter()
        with torch.inference_mode():
            details = scorer(payload, write_artifacts=False)
        elapsed = time.perf_counter() - started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise RuntimeError("RM runtime duration was invalid")
        self._rm_seconds += elapsed
        after = _runtime_fingerprint(self.reward_runtime, "RM")
        if before != after or after != self._initial_rm_fingerprint:
            raise RuntimeError("RM fingerprint changed during imagined scoring")
        if not isinstance(details, Mapping):
            raise TypeError("RM terminal scoring must return a mapping")
        window_scores = torch.as_tensor(details.get("window_scores")).float().cpu()
        episode_scores = torch.as_tensor(details.get("episode_scores")).float().cpu()
        binary = torch.as_tensor(details.get("binary_triggers")).bool().cpu()
        top_scores = torch.as_tensor(details.get("top_scores")).float().cpu()
        expected_windows = (self.num_envs, len(_RM_WINDOW_ENDS))
        if window_scores.shape != expected_windows:
            raise ValueError(
                f"RM window scores must have shape {expected_windows}"
            )
        if top_scores.shape != (self.num_envs, 2):
            raise ValueError("RM top scores must have shape [B,2]")
        if episode_scores.shape != (self.num_envs,) or binary.shape != (
            self.num_envs,
        ):
            raise ValueError("RM episode outputs must have shape [B]")
        for name, values in (
            ("window_scores", window_scores),
            ("top_scores", top_scores),
            ("episode_scores", episode_scores),
        ):
            if (
                not torch.isfinite(values).all()
                or bool(((values < 0) | (values > 1)).any())
            ):
                raise RuntimeError(f"RM {name} must be finite and in [0,1]")
        expected_binary = episode_scores >= REWARD_MODEL_THRESHOLD
        if not torch.equal(binary, expected_binary):
            raise RuntimeError("RM binary diagnostic differs from fixed threshold")
        self._last_rm_details = {
            "binary_triggers": binary.clone(),
            "episode_scores": episode_scores.clone(),
            "top_scores": top_scores.clone(),
            "window_scores": window_scores.clone(),
        }
        terminal_rewards = binary.float().mul(TERMINAL_SUCCESS_REWARD)
        group_variance_value = terminal_rewards.var(unbiased=False)
        variance = group_variance_value.expand_as(episode_scores).clone()
        return episode_scores, binary, variance

    def chunk_step(self, actions):
        if self.current_composite is None or self._trajectory_actions is None:
            raise RuntimeError("Task2 imagined environment must be reset first")
        if self._chunk_index >= _EPISODE_CHUNKS:
            raise RuntimeError("Task2 imagined episode already contains 15 chunks")
        if isinstance(actions, torch.Tensor):
            if not actions.is_floating_point():
                raise TypeError("Task2 FD actions must be floating point")
            raw = actions.detach().cpu().numpy()
        else:
            raw = np.asarray(actions)
            if not np.issubdtype(raw.dtype, np.floating):
                raise TypeError("Task2 FD actions must be floating point")
        expected = (self.num_envs, _ACTION_CHUNK, _FD_ACTION_DIM)
        if raw.shape != expected:
            raise ValueError(
                f"Task2 FD actions must have shape {expected}, got {raw.shape}"
            )
        if not np.isfinite(raw).all():
            raise ValueError("Task2 FD actions must be finite")
        raw = raw.astype(np.float32, copy=False)

        start = self._frame_count
        stop = start + _SUCCESSOR_FRAMES
        if stop > _TRAJECTORY_FRAMES:
            raise RuntimeError("Task2 imagined trajectory exceeded 240 frames")
        successors = self._generate(raw)
        front = successors[:, :, :, :_VIEW_WIDTH]
        wrist = successors[:, :, :, _VIEW_WIDTH:]
        if self._trajectory_front is None or self._trajectory_wrist is None:
            raise RuntimeError("Task2 imagined trajectory buffers are missing")
        self._trajectory_front[:, start:stop] = front
        self._trajectory_wrist[:, start:stop] = wrist
        self._trajectory_actions[:, start:stop] = raw
        self.current_composite = successors[:, -1].copy()
        self._frame_count = stop
        self._chunk_index += 1
        self.elapsed_steps = self._frame_count

        rewards = torch.zeros((self.num_envs, _ACTION_CHUNK), dtype=torch.float32)
        terminations = torch.zeros((self.num_envs, _ACTION_CHUNK), dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        scores = binary = variance = None
        if self._chunk_index == _EPISODE_CHUNKS:
            if self._frame_count != _TRAJECTORY_FRAMES:
                raise RuntimeError("15 FD chunks did not produce exactly 240 frames")
            payload = self._terminal_payload()
            scores, binary, variance = self._score_terminal(payload)
            rewards[:, -1] = binary.float().mul(TERMINAL_SUCCESS_REWARD)
            truncations[:, -1] = True
            self._last_terminal_payload = payload

        observations = self._policy_observation()
        if scores is not None and binary is not None:
            observations.update(
                {
                    "imagined_reward": binary.float().mul(
                        TERMINAL_SUCCESS_REWARD
                    ),
                    "rm_episode_score": scores.clone(),
                    "rm_binary_trigger": binary.clone(),
                    "rm_trajectory_complete": torch.ones(
                        self.num_envs, dtype=torch.bool
                    ),
                }
            )
        infos = self._infos(
            scores=scores, binary=binary, group_variance=variance
        )
        return [observations], rewards, terminations, truncations, [infos]

    def verify_task2_rm_repeat_consistency(self) -> dict[str, Any]:
        if self._last_terminal_payload is None:
            raise RuntimeError(
                "RM repeat consistency requires one complete 240-frame rollout"
            )
        verifier = getattr(self.reward_runtime, "verify_repeat_consistency", None)
        if not callable(verifier):
            raise TypeError("RM runtime must expose verify_repeat_consistency()")
        report = _jsonable(
            verifier(self._last_terminal_payload),
            "reward_model.verify_repeat_consistency",
        )
        if report.get("consistent") is not True:
            raise RuntimeError("RM repeated scoring was not consistent")
        self._last_rm_repeat_report = report
        return dict(report)

    def task2_imagined_frozen_report(self) -> dict[str, Any]:
        _assert_runtime_frozen(self.fd_runtime, "FD")
        _assert_runtime_frozen(self.reward_runtime, "RM")
        fd_fingerprint = _runtime_fingerprint(self.fd_runtime, "FD")
        rm_fingerprint = _runtime_fingerprint(self.reward_runtime, "RM")
        if fd_fingerprint != self._initial_fd_fingerprint:
            raise RuntimeError("FD fingerprint changed from its loaded value")
        if rm_fingerprint != self._initial_rm_fingerprint:
            raise RuntimeError("RM fingerprint changed from its loaded value")
        fd_identity = _runtime_identity(self.fd_runtime, "FD")
        rm_identity = _runtime_identity(self.reward_runtime, "RM")
        solver_report = getattr(self.fd_runtime, "solver_report", None)
        if not callable(solver_report):
            raise TypeError("FD runtime must expose solver_report()")
        fd_solver_runtime = _jsonable(
            solver_report(), "FD.solver_report"
        )
        action_contract = dict(_ACTION_CONTRACT)
        frame_contract = {
            "fd_condition": ["B", 3, 256, 512],
            "camera_concat": ["front_left", "wrist_right"],
            "fd_output": ["B", 3, 17, 256, 512],
            "dropped_fd_frame": 0,
            "successor_frames_per_chunk": 16,
            "next_policy_observation": "successor_frame_16",
            "episode_chunks": 15,
            "episode_successor_frames": 240,
            "rm_camera_order": ["front", "wrist"],
            "rm_trajectory": ["B", 240, 256, 256, 3],
            "rm_window_ends": list(_RM_WINDOW_ENDS),
            "rm_window_count": 45,
            "training_reward": "terminal_5_times_binary_success",
            "nonterminal_reward": 0.0,
            "binary_threshold_usage": "training_signal",
        }
        report = {
            "schema_version": 1,
            "status": "frozen_verified",
            "env_type": "cosmos3_edge_imagined_task2",
            "task": {
                "task_id": TASK_ID,
                "task_name": TASK_NAME,
                "prompt": TASK_PROMPT,
                "language_cache_id": LANGUAGE_CACHE_ID,
            },
            "reset_artifact": _jsonable(
                self.dataset.artifact_identity(),
                "reset_provider.artifact_identity",
            ),
            "fd": {
                "artifact": {
                    "checkpoint_uri": fd_identity["checkpoint_uri"],
                    "sha256": fd_identity["sha256"],
                },
                "framework_sha": FD_FRAMEWORK_SHA,
                "solver": fd_identity["solver"],
                "fingerprint": fd_fingerprint,
                "frozen": True,
                "optimizer_created": False,
            },
            "reward_model": {
                "artifact": {
                    "checkpoint_uri": rm_identity["checkpoint_uri"],
                    "sha256": rm_identity["sha256"],
                },
                "threshold": REWARD_MODEL_THRESHOLD,
                "top_k": REWARD_MODEL_TOP_K,
                "terminal_success_reward": TERMINAL_SUCCESS_REWARD,
                "candidate_status": "candidate_not_promoted",
                "experimental": True,
                "fingerprint": rm_fingerprint,
                "frozen": True,
                "optimizer_created": False,
            },
            "action_contract": action_contract,
            "frame_contract": frame_contract,
            "diagnostics": {
                "fd_solver_runtime": fd_solver_runtime,
                "first_fd_chunk_canary_passed": self._first_fd_chunk_canary_passed,
                "rm_repeat_consistency": self._last_rm_repeat_report,
                "startup_canary_passed": bool(
                    self._first_fd_chunk_canary_passed
                    and self._last_rm_repeat_report is not None
                    and self._last_rm_repeat_report.get("consistent") is True
                ),
            },
        }
        return _jsonable(report, "task2_imagined_frozen_report")

    def step(self, actions):
        del actions
        raise RuntimeError(
            "Cosmos3EdgeImaginedTask2Env never calls a real env.step(); "
            "use chunk_step()"
        )

    def offload(self):
        if self._is_offloaded:
            return
        for runtime, module in (
            (self.fd_runtime, self._fd_module),
            (self.reward_runtime, self._rm_module),
        ):
            offload = getattr(runtime, "offload", None)
            if callable(offload):
                offload()
            else:
                module.to("cpu")
        _assert_runtime_frozen(self.fd_runtime, "FD")
        _assert_runtime_frozen(self.reward_runtime, "RM")
        self._clear_accelerator_cache()
        self._is_offloaded = True

    def onload(self):
        if not self._is_offloaded:
            return
        for runtime, module in (
            (self.fd_runtime, self._fd_module),
            (self.reward_runtime, self._rm_module),
        ):
            onload = getattr(runtime, "onload", None)
            if callable(onload):
                onload()
            else:
                module.to(self.device)
        _assert_runtime_frozen(self.fd_runtime, "FD")
        _assert_runtime_frozen(self.reward_runtime, "RM")
        self._is_offloaded = False

    def close(self):
        for runtime in (self.fd_runtime, self.reward_runtime):
            close = getattr(runtime, "close", None)
            if callable(close):
                close()


__all__ = [
    "Cosmos3EdgeImaginedTask2Env",
    "FD_DCP_MANIFEST_SHA256",
    "FD_DCP_URI",
    "FD_FRAMEWORK_SHA",
    "LANGUAGE_CACHE_ID",
    "REWARD_MODEL_SHA256",
    "REWARD_MODEL_THRESHOLD",
    "REWARD_MODEL_TOP_K",
    "REWARD_MODEL_URI",
    "TASK_ID",
    "TASK_NAME",
    "TASK_PROMPT",
    "TERMINAL_SUCCESS_REWARD",
    "Task2InitialObservationPool",
]

# The release uses the current deployment's resource identity.
REWARD_MODEL_URI = __import__("os").environ.get("EDGE_RELEASE_RM_URI", "unconfigured")
