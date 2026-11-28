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

"""RLinf adapter for the delivered YAM task-conditioned VideoMAE RM."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig

from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel

logger = logging.getLogger(__name__)

_DELIVERED_SOURCE_COMMIT = "6b209bb521061b08780576f9eede95231fa8d2e0"
_DELIVERED_THRESHOLD = 0.6150878667831421
_TRAIN_MANIFEST_SHA256 = (
    "6c7013bbbf78cb72468d0dcab66f29ba4a0a9ce6d11538c8fb0bb3d609fbc633"
)
_VAL_MANIFEST_SHA256 = (
    "9d6c455480dd1816aaa8f51bd3b309b17ec5f5b01ebf77f6378b9f7556bd0d67"
)
_TASK_TO_ID = {
    "dreamrl_demo_pick_pen_blue": 0,
    "dreamrl_demo_pick_pen_red": 1,
}
_INPUT_VIEWS = [
    "observation.images.top_camera-images-rgb_320_240",
    "observation.images.right_camera-images-rgb_320_240",
    "observation.images.left_camera-images-rgb_320_240",
    "observation.images.bottom_camera-images-rgb_320_240",
]
_IMAGE_MEAN = [0.485, 0.456, 0.406]
_IMAGE_STD = [0.229, 0.224, 0.225]
_MOSAIC_FRAMES = 151
_MOSAIC_HEIGHT = 480
_MOSAIC_WIDTH = 640
_NUM_INPUT_FRAMES = 8
_NUM_CLASSES = 2
_NATIVE_TIMESTAMPS = tuple(range(0, 601, 4))
_WINDOW_ENDS = (*range(7, _MOSAIC_FRAMES, 2), _MOSAIC_FRAMES - 1)
if len(_NATIVE_TIMESTAMPS) != _MOSAIC_FRAMES:
    raise AssertionError("YAM RM trajectory must contain 151 sampled mosaics")
if len(_WINDOW_ENDS) != 73 or _WINDOW_ENDS[-2:] != (149, 150):
    raise AssertionError("YAM RM must score exactly 73 windows")

_EXPECTED_CONTRACT: dict[str, Any] = {
    "protocol": "yam_pickpen_max_window_probability_train_val_v3",
    "model_family": "yam_task_conditioned_videomae",
    "visual_input_layout": "B,T,H,W,C",
    "input_views": _INPUT_VIEWS,
    "view_order": ["top", "right", "left", "bottom"],
    "mosaic_layout": "top|right/left|bottom",
    "mosaic_shape_hwc": [_MOSAIC_HEIGHT, _MOSAIC_WIDTH, 3],
    "input_color_space": "RGB",
    "native_fps": 30,
    "model_fps": 15,
    "native_frame_interval": 2,
    "logical_window_frames_at_model_fps": 15,
    "num_frames": _NUM_INPUT_FRAMES,
    "input_sample_indices": [0, 2, 4, 6, 8, 10, 12, 14],
    "native_timestamp_offsets": [-28, -24, -20, -16, -12, -8, -4, 0],
    "image_size": 224,
    "resize_mode": "bicubic",
    "resize_align_corners": False,
    "image_mean": _IMAGE_MEAN,
    "image_std": _IMAGE_STD,
    "task_mapping": _TASK_TO_ID,
    "task_fusion": "task_specific_linear_heads",
    "class_labels": {"0": "not_success", "1": "success"},
    "score_transform": "softmax_success_class_1",
    "window_stride_model_frames": 4,
    "positive_window": "success_terminal_only",
    "episode_aggregation": "max_window_probability",
    "source_commit": _DELIVERED_SOURCE_COMMIT,
    "train_manifest_sha256": _TRAIN_MANIFEST_SHA256,
    "val_manifest_sha256": _VAL_MANIFEST_SHA256,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_yam_model_source(expected_commit: str) -> ModuleType:
    """Import the bundle's exact DreamDojo RM source and verify its marker."""

    source = importlib.import_module("wm_reward_model.yam_model")
    source_path = Path(str(source.__file__)).resolve(strict=True)
    if (
        source_path.name != "yam_model.py"
        or source_path.parent.name != "wm_reward_model"
    ):
        raise RuntimeError(f"unexpected YAM RM source path: {source_path}")
    marker = source_path.parent / "DREAMRL_SOURCE_COMMIT"
    if not marker.is_file() or marker.is_symlink():
        raise RuntimeError(f"DreamDojo source commit marker is missing: {marker}")
    actual_commit = marker.read_text(encoding="utf-8").strip()
    if actual_commit != expected_commit:
        raise RuntimeError(
            f"DreamDojo RM source commit {actual_commit!r} != {expected_commit!r}"
        )
    for name in (
        "load_yam_checkpoint",
        "preprocess_video_batch",
        "success_probabilities",
    ):
        if not callable(getattr(source, name, None)):
            raise RuntimeError(f"DreamDojo YAM RM source is missing {name}")
    return source


class YamVideoMAERewardModel(BaseRewardModel):
    """Score a complete YAM rollout and emit one thresholded terminal reward."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        checkpoint_path = Path(str(cfg.model_path)).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        expected_sha256 = str(cfg.checkpoint_sha256)
        actual_sha256 = _sha256(checkpoint_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"YAM RM checkpoint SHA-256 {actual_sha256} != {expected_sha256}"
            )
        expected_source_commit = str(
            cfg.get(
                "dreamdojo_source_commit",
                cfg.get("source_commit", _DELIVERED_SOURCE_COMMIT),
            )
        )
        if expected_source_commit != _DELIVERED_SOURCE_COMMIT:
            raise ValueError(
                "YAM RM source commit must match the delivered checkpoint source"
            )
        self.source = _import_yam_model_source(expected_source_commit)
        self.model, payload = self.source.load_yam_checkpoint(
            checkpoint_path, map_location="cpu"
        )
        if not isinstance(self.model, nn.Module):
            raise TypeError("DreamDojo load_yam_checkpoint did not return a module")
        self.contract = self._validate_checkpoint(payload)
        self.checkpoint_sha256 = actual_sha256
        self.threshold = float(self.contract["threshold"])
        configured_protocol = cfg.get("protocol", self.contract["protocol"])
        if str(configured_protocol) != self.contract["protocol"]:
            raise ValueError("configured YAM RM protocol differs from the checkpoint")
        configured_threshold = float(cfg.get("threshold", self.threshold))
        if configured_threshold != self.threshold:
            raise ValueError("configured YAM RM threshold differs from the checkpoint")
        configured_reward_value = float(cfg.get("reward_value", 1.0))
        if configured_reward_value != 1.0:
            raise ValueError("YAM RM emits an unweighted binary reward in {0, 1}")
        self.inference_batch_size = int(cfg.get("inference_batch_size", 8))
        if self.inference_batch_size <= 0:
            raise ValueError("inference_batch_size must be positive")
        artifact_enabled = cfg.get("artifact_enabled", False)
        if not isinstance(artifact_enabled, bool):
            raise TypeError("artifact_enabled must be a boolean")
        artifact_output_dir = cfg.get("artifact_output_dir", None)
        if artifact_enabled and artifact_output_dir in (None, ""):
            raise ValueError(
                "artifact_output_dir is required when YAM RM artifacts are enabled"
            )
        self.artifact_output_dir = (
            Path(str(artifact_output_dir)).resolve() if artifact_enabled else None
        )
        artifact_policy_versions = list(cfg.get("artifact_policy_versions", [0, 1]))
        if (
            not artifact_policy_versions
            or len(set(artifact_policy_versions)) != len(artifact_policy_versions)
            or any(type(version) is not int for version in artifact_policy_versions)
            or any(version not in {0, 1} for version in artifact_policy_versions)
        ):
            raise ValueError(
                "artifact_policy_versions must be unique integers drawn from {0, 1}"
            )
        self.artifact_policy_versions = frozenset(artifact_policy_versions)
        self.ppo_reward_weight = float(cfg.get("ppo_reward_weight", 5.0))
        if not math.isfinite(self.ppo_reward_weight):
            raise ValueError("ppo_reward_weight must be finite")

    @staticmethod
    def _validate_checkpoint(payload: Mapping[str, Any]) -> dict[str, Any]:
        if payload.get("format_version") != 2:
            raise ValueError(
                f"unsupported YAM RM checkpoint format: {payload.get('format_version')}"
            )
        if payload.get("model_type") != "yam_task_conditioned_videomae":
            raise ValueError(
                f"unsupported YAM RM model type: {payload.get('model_type')}"
            )
        if payload.get("task_fusion") != "task_specific_linear_heads":
            raise ValueError("YAM RM must use task-specific linear heads")
        contract = payload.get("contract")
        if not isinstance(contract, dict):
            raise ValueError("YAM RM checkpoint has no deployment contract")
        for name, expected in _EXPECTED_CONTRACT.items():
            if contract.get(name) != expected:
                raise ValueError(
                    f"YAM RM contract {name}={contract.get(name)!r}, "
                    f"expected {expected!r}"
                )
        threshold = float(contract.get("threshold", math.nan))
        if not math.isfinite(threshold) or threshold != _DELIVERED_THRESHOLD:
            raise ValueError(
                f"YAM RM threshold {threshold!r} != {_DELIVERED_THRESHOLD!r}"
            )
        metadata = payload.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("YAM RM checkpoint has no metadata")
        if metadata.get("checkpoint_role") != "best_tuned_val_episode_macro_f1":
            raise ValueError("YAM RM checkpoint role is not the delivered best model")
        if metadata.get("best_step") != 200:
            raise ValueError("YAM RM checkpoint best step is not 200")
        return dict(contract)

    def forward(
        self,
        input_data: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        del input_data, labels
        raise NotImplementedError("YamVideoMAERewardModel is inference-only")

    @staticmethod
    def _as_tensor(value: Any, name: str) -> torch.Tensor:
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if isinstance(value, torch.Tensor):
            return value
        raise TypeError(f"{name} must be a tensor or ndarray")

    @staticmethod
    def _task_ids(task_descriptions: Sequence[str], *, batch_size: int) -> torch.Tensor:
        if isinstance(task_descriptions, (str, bytes)):
            raise TypeError("rm_task_descriptions must be a sequence of strings")
        tasks = list(task_descriptions)
        if len(tasks) != batch_size:
            raise ValueError(
                f"rm_task_descriptions must contain {batch_size} values, got {len(tasks)}"
            )
        task_ids = []
        for task in tasks:
            if not isinstance(task, str) or task not in _TASK_TO_ID:
                raise ValueError(f"unsupported YAM RM task description: {task!r}")
            task_ids.append(_TASK_TO_ID[task])
        return torch.tensor(task_ids, dtype=torch.long)

    @staticmethod
    def _validate_native_timestamps(value: Any, *, batch_size: int) -> None:
        if value is None:
            raise ValueError("YAM RM requires rm_trajectory_native_timestamps")
        timestamps = YamVideoMAERewardModel._as_tensor(
            value, "rm_trajectory_native_timestamps"
        )
        if timestamps.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise TypeError("rm_trajectory_native_timestamps must use an integer dtype")
        expected = torch.tensor(_NATIVE_TIMESTAMPS, dtype=torch.int64)
        if timestamps.ndim == 1:
            valid = timestamps.shape == expected.shape and torch.equal(
                timestamps.to(torch.int64).cpu(), expected
            )
        elif timestamps.ndim == 2:
            valid = timestamps.shape == (batch_size, _MOSAIC_FRAMES) and torch.equal(
                timestamps.to(torch.int64).cpu(), expected.expand(batch_size, -1)
            )
        else:
            valid = False
        if not valid:
            raise ValueError(
                "rm_trajectory_native_timestamps must be exactly 0,4,...,600"
            )

    @staticmethod
    def _validate_trajectories(mosaics: torch.Tensor) -> None:
        expected_tail = (_MOSAIC_FRAMES, _MOSAIC_HEIGHT, _MOSAIC_WIDTH, 3)
        if mosaics.ndim != 5 or tuple(mosaics.shape[1:]) != expected_tail:
            raise ValueError(
                f"YAM RM mosaics must have shape B,{','.join(map(str, expected_tail))}, "
                f"got {tuple(mosaics.shape)}"
            )
        if mosaics.dtype != torch.uint8:
            raise TypeError("YAM RM mosaics must be uint8 RGB")

    def _score_windows(
        self,
        mosaics: torch.Tensor,
        task_ids: torch.Tensor,
        *,
        return_logits: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        expected_tail = (_NUM_INPUT_FRAMES, _MOSAIC_HEIGHT, _MOSAIC_WIDTH, 3)
        if mosaics.ndim != 5 or tuple(mosaics.shape[1:]) != expected_tail:
            raise ValueError(
                f"YAM RM windows must have shape B,{','.join(map(str, expected_tail))}"
            )
        if mosaics.dtype != torch.uint8:
            raise TypeError("YAM RM windows must be uint8 RGB")
        if task_ids.shape != (len(mosaics),) or task_ids.dtype != torch.long:
            raise ValueError("YAM RM task_ids must be torch.long with shape B")
        device = next(self.model.parameters()).device
        pixels = self.source.preprocess_video_batch(mosaics.to(device))
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ),
        ):
            logits = self.model(pixels, task_ids.to(device))
        logits = logits.float().cpu()
        if logits.shape != (len(mosaics), _NUM_CLASSES):
            raise RuntimeError("YAM RM returned the wrong raw logit shape")
        if not torch.isfinite(logits).all():
            raise RuntimeError("YAM RM returned a non-finite raw logit")
        probabilities = self.source.success_probabilities(logits).float().cpu()
        if probabilities.shape != (len(mosaics),):
            raise RuntimeError("YAM RM returned the wrong probability shape")
        if (
            not torch.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
        ):
            raise RuntimeError("YAM RM returned an invalid success probability")
        if return_logits:
            return logits, probabilities
        return probabilities

    def _score_trajectory_windows(
        self,
        mosaics: torch.Tensor,
        task_ids: torch.Tensor,
        *,
        include_logits: bool,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        self._validate_trajectories(mosaics)
        batch_size = int(mosaics.shape[0])
        if task_ids.shape != (batch_size,) or task_ids.dtype != torch.long:
            raise ValueError(
                "YAM RM trajectory task_ids must be torch.long with shape B"
            )
        probabilities = torch.empty(
            (batch_size, len(_WINDOW_ENDS)), dtype=torch.float32
        )
        logits = (
            torch.empty(
                (batch_size, len(_WINDOW_ENDS), _NUM_CLASSES), dtype=torch.float32
            )
            if include_logits
            else None
        )
        flat_count = batch_size * len(_WINDOW_ENDS)
        for flat_start in range(0, flat_count, self.inference_batch_size):
            flat_stop = min(flat_start + self.inference_batch_size, flat_count)
            coordinates = [
                (flat_index // len(_WINDOW_ENDS), flat_index % len(_WINDOW_ENDS))
                for flat_index in range(flat_start, flat_stop)
            ]
            window_batch = torch.stack(
                [
                    mosaics[row, end - (_NUM_INPUT_FRAMES - 1) : end + 1]
                    for row, slot in coordinates
                    for end in (_WINDOW_ENDS[slot],)
                ]
            )
            window_task_ids = torch.tensor(
                [int(task_ids[row]) for row, _ in coordinates], dtype=torch.long
            )
            window_logits = None
            if include_logits:
                window_logits, window_probabilities = self._score_windows(
                    window_batch, window_task_ids, return_logits=True
                )
            else:
                window_probabilities = self._score_windows(
                    window_batch, window_task_ids, return_logits=False
                )
            for index, (row, slot) in enumerate(coordinates):
                probabilities[row, slot] = window_probabilities[index]
                if logits is not None and window_logits is not None:
                    logits[row, slot] = window_logits[index]
        return logits, probabilities

    def _result_from_scores(
        self,
        *,
        logits: Optional[torch.Tensor],
        probabilities: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        max_probabilities, max_window_indices = probabilities.max(dim=1)
        predicted_success = max_probabilities >= self.threshold
        result = {
            "window_success_probabilities": probabilities,
            "window_end_compressed_indices": torch.tensor(
                _WINDOW_ENDS, dtype=torch.int64
            ),
            "window_end_native_timestamps": torch.tensor(
                [_NATIVE_TIMESTAMPS[end] for end in _WINDOW_ENDS],
                dtype=torch.int64,
            ),
            "max_window_indices": max_window_indices,
            "max_window_end_compressed_indices": torch.tensor(
                _WINDOW_ENDS, dtype=torch.int64
            )[max_window_indices],
            "max_window_end_native_timestamps": torch.tensor(
                [_NATIVE_TIMESTAMPS[end] for end in _WINDOW_ENDS],
                dtype=torch.int64,
            )[max_window_indices],
            "max_success_probabilities": max_probabilities,
            "terminal_success_probabilities": probabilities[:, -1],
            "predicted_success": predicted_success,
            "rewards": predicted_success.to(torch.float32),
        }
        if logits is not None:
            result["window_logits"] = logits
        return result

    def score_trajectories_for_audit(
        self,
        mosaics: torch.Tensor | np.ndarray,
        task_descriptions: Sequence[str],
    ) -> dict[str, torch.Tensor]:
        """Return all 73 logits/probabilities and terminal/max reward labels."""

        trajectory_tensor = self._as_tensor(mosaics, "rm_mosaic_trajectory")
        self._validate_trajectories(trajectory_tensor)
        task_ids = self._task_ids(
            task_descriptions, batch_size=int(trajectory_tensor.shape[0])
        )
        logits, probabilities = self._score_trajectory_windows(
            trajectory_tensor, task_ids, include_logits=True
        )
        if logits is None:
            raise AssertionError("YAM RM audit logits were not collected")
        return self._result_from_scores(logits=logits, probabilities=probabilities)

    def compute_reward_with_details(
        self, observations: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        """Compute terminal reward and return JSON-artifact-ready window details."""

        return self._compute_reward(observations, include_logits=True)

    @staticmethod
    def _identity_vector(
        observations: Mapping[str, Any], name: str, *, batch_size: int
    ) -> torch.Tensor:
        value = YamVideoMAERewardModel._as_tensor(observations.get(name), name)
        if value.dtype not in {
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }:
            raise TypeError(f"{name} must use an integer dtype")
        value = value.reshape(-1).to(torch.int64).cpu()
        if value.shape != (batch_size,):
            raise ValueError(f"{name} must have shape ({batch_size},)")
        return value

    def _write_artifacts(
        self,
        observations: Mapping[str, Any],
        *,
        task_descriptions: Sequence[str],
        result: Mapping[str, torch.Tensor],
    ) -> None:
        if self.artifact_output_dir is None:
            return
        probabilities = result["window_success_probabilities"]
        logits = result.get("window_logits")
        if logits is None:
            raise RuntimeError("YAM RM artifact capture requires raw window logits")
        batch_size = int(probabilities.shape[0])
        identity_names = (
            "rm_episode_token",
            "rm_policy_version",
            "rm_env_worker_rank",
            "rm_video_ordinal",
            "rm_env_seed",
            "rm_reset_pool_index",
            "rm_source_episode_index",
            "rm_source_split_index",
            "rm_source_anchor",
        )
        identities = {
            name: self._identity_vector(observations, name, batch_size=batch_size)
            for name in identity_names
        }
        selected_rows = [
            row
            for row in range(batch_size)
            if int(identities["rm_policy_version"][row])
            in self.artifact_policy_versions
        ]
        targets = [
            self.artifact_output_dir
            / "reward_labels"
            / f"rank_{int(identities['rm_env_worker_rank'][row]):05d}"
            / f"episode_{int(identities['rm_video_ordinal'][row]):06d}.json"
            for row in selected_rows
        ]
        if len(set(targets)) != len(targets):
            raise RuntimeError(
                "YAM RM artifact batch contains duplicate output identities"
            )
        if any(path.exists() or path.is_symlink() for path in targets):
            raise FileExistsError("YAM RM reward-label artifact already exists")

        window_ends = result["window_end_compressed_indices"].tolist()
        native_ends = result["window_end_native_timestamps"].tolist()
        for row, target in zip(selected_rows, targets, strict=True):
            identity = {
                name.removeprefix("rm_"): int(values[row])
                for name, values in identities.items()
            }
            if any(value < 0 for value in identity.values()):
                raise ValueError("YAM RM artifact identity values must be nonnegative")
            ordinal = identity["video_ordinal"]
            env_seed = identity["env_seed"]
            max_window_index = int(result["max_window_indices"][row])
            binary_label = int(result["predicted_success"][row])
            record = {
                "schema_version": 1,
                "protocol": self.contract["protocol"],
                "checkpoint_sha256": self.checkpoint_sha256,
                "source_commit": self.contract["source_commit"],
                "task_description": task_descriptions[row],
                "resolved_task_id": _TASK_TO_ID[task_descriptions[row]],
                "identity": identity,
                "expected_video_relative_path": (
                    f"videos/seed_{env_seed}/{ordinal}.mp4"
                ),
                "trajectory_native_timestamps": list(_NATIVE_TIMESTAMPS),
                "window_end_compressed_indices": window_ends,
                "window_end_native_timestamps": native_ends,
                "window_logits": logits[row].tolist(),
                "window_success_probabilities": probabilities[row].tolist(),
                "max_window_index": max_window_index,
                "max_window_end_compressed_index": int(
                    result["max_window_end_compressed_indices"][row]
                ),
                "max_window_end_native_timestamp": int(
                    result["max_window_end_native_timestamps"][row]
                ),
                "max_probability": float(result["max_success_probabilities"][row]),
                "terminal_probability": float(
                    result["terminal_success_probabilities"][row]
                ),
                "threshold": self.threshold,
                "binary_label": binary_label,
                "unweighted_reward": float(binary_label),
                "ppo_reward_weight": self.ppo_reward_weight,
                "weighted_reward": float(binary_label) * self.ppo_reward_weight,
            }
            serialized = (
                json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="x",
                    encoding="utf-8",
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    dir=target.parent,
                    delete=False,
                ) as stream:
                    temporary_path = Path(stream.name)
                    stream.write(serialized)
                    stream.flush()
                    os.fsync(stream.fileno())
                if target.exists() or target.is_symlink():
                    raise FileExistsError(target)
                os.replace(temporary_path, target)
                temporary_path = None
            finally:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)

    def _compute_reward(
        self,
        observations: Mapping[str, Any],
        *,
        include_logits: bool,
    ) -> dict[str, torch.Tensor]:
        dones = self._as_tensor(observations.get("dones"), "dones").bool().reshape(-1)
        batch_size = int(dones.numel())
        if not dones.any():
            return {"rewards": torch.zeros(batch_size, dtype=torch.float32)}
        if not dones.all():
            raise ValueError("YAM RM requires synchronous terminal trajectories")
        complete = self._as_tensor(
            observations.get("rm_trajectory_complete"), "rm_trajectory_complete"
        ).bool()
        if complete.shape != (batch_size,) or not complete.all():
            raise ValueError("YAM RM terminal trajectory is incomplete")
        mosaics = self._as_tensor(
            observations.get("rm_mosaic_trajectory"), "rm_mosaic_trajectory"
        )
        self._validate_trajectories(mosaics)
        if int(mosaics.shape[0]) != batch_size:
            raise ValueError("YAM RM trajectory batch does not match dones")
        self._validate_native_timestamps(
            observations.get("rm_trajectory_native_timestamps"),
            batch_size=batch_size,
        )
        task_descriptions = observations.get("rm_task_descriptions")
        if task_descriptions is None:
            task_descriptions = observations.get("task_descriptions")
        if task_descriptions is None:
            raise ValueError("YAM RM requires rm_task_descriptions")
        task_ids = self._task_ids(task_descriptions, batch_size=batch_size)
        policy_versions = None
        if self.artifact_output_dir is not None:
            policy_versions = self._identity_vector(
                observations, "rm_policy_version", batch_size=batch_size
            )
        artifact_selected = policy_versions is not None and any(
            int(version) in self.artifact_policy_versions for version in policy_versions
        )
        logits, probabilities = self._score_trajectory_windows(
            mosaics, task_ids, include_logits=include_logits or artifact_selected
        )
        result = self._result_from_scores(
            logits=logits,
            probabilities=probabilities,
        )
        if artifact_selected:
            self._write_artifacts(
                observations,
                task_descriptions=task_descriptions,
                result=result,
            )
        for row, task in enumerate(task_descriptions):
            logger.info(
                "YAM_RM_TERMINAL task=%s window_count=%d max_probability=%.8f "
                "terminal_probability=%.8f threshold=%.8f reward=%.1f",
                task,
                len(_WINDOW_ENDS),
                float(result["max_success_probabilities"][row]),
                float(result["terminal_success_probabilities"][row]),
                self.threshold,
                float(result["rewards"][row]),
            )
        return result

    def compute_reward(self, observations: Mapping[str, Any]) -> torch.Tensor:
        return self._compute_reward(observations, include_logits=False)["rewards"]


__all__ = ["YamVideoMAERewardModel"]
