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

"""RLinf reward wrapper for the deployed Panda front+wrist VideoMAE."""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel

logger = logging.getLogger(__name__)

_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)
_IMAGE_SIZE = 224
_NUM_FRAMES = 8
_NUM_CLASSES = 2
_TRAJECTORY_FRAMES = 240
_WINDOW_ENDS = tuple(range(64, _TRAJECTORY_FRAMES + 1, 4))
if len(_WINDOW_ENDS) != 45:
    raise AssertionError("Panda RM must score exactly 45 terminal windows")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _preprocess_video_batch(frames: torch.Tensor) -> torch.Tensor:
    """Convert uint8 ``B,T,H,W,C`` clips to normalized VideoMAE pixels."""

    expected_tail = (_NUM_FRAMES, 256, 256, 3)
    if frames.ndim != 5 or tuple(frames.shape[1:]) != expected_tail:
        raise ValueError(f"expected B,8,256,256,3 frames, got {tuple(frames.shape)}")
    if frames.dtype != torch.uint8:
        raise TypeError(f"expected uint8 RGB frames, got {frames.dtype}")
    batch, time, height, width, channels = frames.shape
    pixels = (
        frames.float()
        .permute(0, 1, 4, 2, 3)
        .reshape(batch * time, channels, height, width)
    )
    pixels = F.interpolate(
        pixels,
        size=(_IMAGE_SIZE, _IMAGE_SIZE),
        mode="bicubic",
        align_corners=False,
    )
    pixels = pixels.reshape(batch, time, channels, _IMAGE_SIZE, _IMAGE_SIZE).div_(255.0)
    mean = pixels.new_tensor(_IMAGE_MEAN).view(1, 1, 3, 1, 1)
    std = pixels.new_tensor(_IMAGE_STD).view(1, 1, 3, 1, 1)
    return (pixels - mean) / std


class _DualViewVideoMAE(nn.Module):
    def __init__(self, backbone: nn.Module, hidden_size: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.fusion_norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, _NUM_CLASSES)

    def forward(self, front: torch.Tensor, wrist: torch.Tensor) -> torch.Tensor:
        if front.shape != wrist.shape:
            raise ValueError("front and wrist VideoMAE inputs must have equal shapes")
        hidden = self.backbone(
            pixel_values=torch.cat((front, wrist), dim=0)
        ).last_hidden_state.mean(dim=1)
        front_hidden, wrist_hidden = hidden.chunk(2, dim=0)
        fused = torch.cat((front_hidden, wrist_hidden), dim=-1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))


class PandaVideoMAERewardModel(BaseRewardModel):
    """Score a complete x1..x240 trajectory and emit one terminal reward."""

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        checkpoint_path = Path(str(cfg.model_path)).resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        expected_sha256 = str(cfg.checkpoint_sha256)
        actual_sha256 = _sha256(checkpoint_path)
        if actual_sha256 != expected_sha256:
            raise ValueError(
                f"Panda RM checkpoint SHA-256 {actual_sha256} != {expected_sha256}"
            )
        self.checkpoint_sha256 = actual_sha256
        self.model, payload = self._load_checkpoint(checkpoint_path)
        self.contract = dict(payload["contract"])
        self._validate_contract(payload)
        self.threshold = float(self.contract["threshold"])
        self.top_k = int(self.contract["online_episode_aggregator_k"])
        self.reward_value = float(cfg.get("reward_value", 1.0))
        self.inference_batch_size = int(cfg.get("inference_batch_size", 8))
        if self.inference_batch_size <= 0:
            raise ValueError("inference_batch_size must be positive")
        artifact_enabled = cfg.get("artifact_enabled", False)
        if not isinstance(artifact_enabled, bool):
            raise TypeError("artifact_enabled must be a boolean")
        artifact_output_dir = cfg.get("artifact_output_dir", None)
        if artifact_enabled and artifact_output_dir in (None, ""):
            raise ValueError(
                "artifact_output_dir is required when artifacts are enabled"
            )
        self.artifact_output_dir = (
            None if not artifact_enabled else Path(str(artifact_output_dir)).resolve()
        )
        self._artifact_cycles: set[int] = set()

    @staticmethod
    def _load_checkpoint(path: Path) -> tuple[nn.Module, dict[str, Any]]:
        from transformers import VideoMAEConfig, VideoMAEModel

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format_version") != 1:
            raise ValueError(
                f"unsupported Panda RM checkpoint format: "
                f"{payload.get('format_version')}"
            )
        config = VideoMAEConfig.from_dict(payload["videomae_config"])
        backbone = VideoMAEModel(config)
        model = _DualViewVideoMAE(
            backbone,
            int(config.hidden_size),
            float(getattr(config, "hidden_dropout_prob", 0.0)),
        )
        model.load_state_dict(payload["model_state_dict"], strict=True)
        return model.eval(), payload

    def _validate_contract(self, payload: dict[str, Any]) -> None:
        metadata = payload.get("metadata", {})
        if not metadata.get("deployment_approved", False):
            raise ValueError("Panda RM checkpoint is not deployment-approved")
        if metadata.get("checkpoint_role") != "deployment_final":
            raise ValueError("Panda RM checkpoint is not deployment_final")
        required = {
            "input_views": ["front", "wrist"],
            "view_fusion": "shared_videomae_concat_embeddings",
            "input_color_space": "RGB",
            "input_layout": "B,T,H,W,C",
            "fps": 20,
            "num_frames": 8,
            "image_size": 224,
            "resize_mode": "bicubic",
            "resize_align_corners": False,
            "image_mean": list(_IMAGE_MEAN),
            "image_std": list(_IMAGE_STD),
            "class_labels": {"0": "not_success", "1": "success"},
            "score_transform": "softmax_success_class_1",
            "window_stride": 4,
            "min_end_exclusive": 64,
            "reward_delivery_stride": 16,
            "episode_aggregation": "running_top_k_mean_window_probability",
            "sparse_reward_event": (
                "first_running_top_k_mean_threshold_crossing_latched_once"
            ),
            "online_episode_aggregator": "running_top_k_mean",
            "online_episode_aggregator_k": 2,
            "online_episode_aggregator_min_observations": 2,
            "online_episode_state": [
                "observed_window_count",
                "top_k_scores",
                "latched",
            ],
            "online_future_information": False,
        }
        for key, expected in required.items():
            if self.contract.get(key) != expected:
                raise ValueError(
                    f"Panda RM contract {key}={self.contract.get(key)!r}, "
                    f"expected {expected!r}"
                )
        threshold = float(self.contract.get("threshold", math.nan))
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("Panda RM threshold must be finite and in [0, 1]")

    def forward(
        self,
        input_data: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        del input_data, labels
        raise NotImplementedError("PandaVideoMAERewardModel is inference-only")

    def _score_windows(
        self,
        front: torch.Tensor,
        wrist: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        device = next(self.model.parameters()).device
        scores = []
        raw_logits = []
        for start in range(0, len(front), self.inference_batch_size):
            stop = start + self.inference_batch_size
            front_batch = _preprocess_video_batch(front[start:stop].to(device))
            wrist_batch = _preprocess_video_batch(wrist[start:stop].to(device))
            with (
                torch.inference_mode(),
                torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ),
            ):
                logits = self.model(front_batch, wrist_batch)
            if return_logits:
                raw_logits.append(logits.float().cpu())
            scores.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu())
        result = torch.cat(scores) if scores else torch.empty(0, dtype=torch.float32)
        if not torch.isfinite(result).all() or ((result < 0) | (result > 1)).any():
            raise RuntimeError("Panda RM returned an invalid success probability")
        if return_logits:
            logits_result = (
                torch.cat(raw_logits)
                if raw_logits
                else torch.empty((0, _NUM_CLASSES), dtype=torch.float32)
            )
            if logits_result.shape != (len(front), _NUM_CLASSES):
                raise RuntimeError("Panda RM returned the wrong raw logit shape")
            if not torch.isfinite(logits_result).all():
                raise RuntimeError("Panda RM returned a non-finite raw logit")
            return logits_result, result
        return result

    def _score_trajectory_windows(
        self,
        front: torch.Tensor,
        wrist: torch.Tensor,
        *,
        include_logits: bool,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        expected_tail = (_TRAJECTORY_FRAMES, 256, 256, 3)
        if front.shape != wrist.shape or front.ndim != 5:
            raise ValueError(
                "Panda RM trajectories must match B,240,256,256,3: "
                f"{tuple(front.shape)} vs {tuple(wrist.shape)}"
            )
        if tuple(front.shape[1:]) != expected_tail:
            raise ValueError(
                f"Panda RM trajectory has shape {tuple(front.shape)}, expected "
                f"B,{','.join(map(str, expected_tail))}"
            )
        if front.dtype != torch.uint8 or wrist.dtype != torch.uint8:
            raise TypeError("Panda RM trajectories must be uint8 RGB")

        batch = int(front.shape[0])
        window_count = len(_WINDOW_ENDS)
        result = torch.empty((batch, window_count), dtype=torch.float32)
        logits_result = (
            torch.empty((batch, window_count, _NUM_CLASSES), dtype=torch.float32)
            if include_logits
            else None
        )
        flat_count = batch * window_count
        for flat_start in range(0, flat_count, self.inference_batch_size):
            flat_stop = min(flat_start + self.inference_batch_size, flat_count)
            coordinates = [
                (flat // window_count, flat % window_count)
                for flat in range(flat_start, flat_stop)
            ]
            front_windows = torch.stack(
                [
                    front[row, _WINDOW_ENDS[slot] - _NUM_FRAMES : _WINDOW_ENDS[slot]]
                    for row, slot in coordinates
                ]
            )
            wrist_windows = torch.stack(
                [
                    wrist[row, _WINDOW_ENDS[slot] - _NUM_FRAMES : _WINDOW_ENDS[slot]]
                    for row, slot in coordinates
                ]
            )
            window_logits = None
            if include_logits:
                window_logits, scores = self._score_windows(
                    front_windows, wrist_windows, return_logits=True
                )
            else:
                scores = self._score_windows(front_windows, wrist_windows)
            if scores.shape != (len(coordinates),):
                raise RuntimeError(
                    "Panda RM returned the wrong number of window scores"
                )
            for index, ((row, slot), score) in enumerate(
                zip(coordinates, scores, strict=True)
            ):
                result[row, slot] = score
                if logits_result is not None:
                    logits_result[row, slot] = window_logits[index]
        return logits_result, result

    def _score_trajectories(
        self, front: torch.Tensor, wrist: torch.Tensor
    ) -> torch.Tensor:
        _, scores = self._score_trajectory_windows(front, wrist, include_logits=False)
        return scores

    def score_trajectories_for_audit(
        self, front: torch.Tensor, wrist: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Return raw logits and probabilities for all 45 trajectory windows.

        Args:
            front: Front-view uint8 RGB trajectories shaped ``B,240,256,256,3``.
            wrist: Wrist-view trajectories with the same shape as ``front``.

        Returns:
            CPU float32 tensors named ``logits`` with shape ``B,45,2`` and
            ``success_probabilities`` with shape ``B,45``.
        """

        logits, probabilities = self._score_trajectory_windows(
            front, wrist, include_logits=True
        )
        if logits is None:
            raise AssertionError("audit trajectory logits were not collected")
        return {
            "logits": logits,
            "success_probabilities": probabilities,
        }

    @staticmethod
    def _as_tensor(value: Any, name: str) -> torch.Tensor:
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if isinstance(value, torch.Tensor):
            return value
        raise TypeError(f"{name} must be a tensor or ndarray")

    def compute_reward(self, observations: dict[str, Any]) -> torch.Tensor:
        dones = self._as_tensor(observations.get("dones"), "dones").bool().reshape(-1)
        batch = int(dones.numel())
        if not dones.any():
            return torch.zeros(batch, dtype=torch.float32)
        if not dones.all():
            raise ValueError("Panda RM requires synchronous terminal trajectories")

        complete = self._as_tensor(
            observations.get("rm_trajectory_complete"), "rm_trajectory_complete"
        ).bool()
        if complete.shape != (batch,) or not complete.all():
            raise ValueError("Panda RM terminal trajectory is incomplete")
        front = self._as_tensor(
            observations.get("rm_front_trajectory"), "rm_front_trajectory"
        )
        wrist = self._as_tensor(
            observations.get("rm_wrist_trajectory"), "rm_wrist_trajectory"
        )
        tokens = self._as_tensor(
            observations.get("rm_episode_token"), "rm_episode_token"
        ).long()
        task_ids = self._as_tensor(observations.get("rm_task_id"), "rm_task_id").long()
        init_state_ids = self._as_tensor(
            observations.get("rm_init_state_id"), "rm_init_state_id"
        ).long()
        for name, value in (
            ("rm_episode_token", tokens),
            ("rm_task_id", task_ids),
            ("rm_init_state_id", init_state_ids),
        ):
            if value.shape != (batch,):
                raise ValueError(f"{name} must have shape ({batch},)")

        scores = self._score_trajectories(front, wrist)
        if scores.shape != (batch, len(_WINDOW_ENDS)):
            raise RuntimeError("Panda RM returned the wrong trajectory score shape")
        top_scores = scores.topk(self.top_k, dim=1).values
        aggregates = top_scores.mean(dim=1)
        rewards = torch.where(
            aggregates >= self.threshold,
            torch.full_like(aggregates, self.reward_value),
            torch.zeros_like(aggregates),
        )
        if self.artifact_output_dir is not None:
            self._write_artifacts(
                observations,
                scores=scores,
                task_ids=task_ids,
                init_state_ids=init_state_ids,
            )
        for row in range(batch):
            logger.info(
                "PANDA_RM_TERMINAL token=%d task_id=%d init_state_id=%d "
                "window_count=%d top_scores=%s aggregate=%.8f threshold=%.8f "
                "reward=%.4f",
                int(tokens[row]),
                int(task_ids[row]),
                int(init_state_ids[row]),
                len(_WINDOW_ENDS),
                [round(float(score), 8) for score in top_scores[row]],
                float(aggregates[row]),
                self.threshold,
                float(rewards[row]),
            )
        return rewards

    def _write_artifacts(
        self,
        observations: dict[str, Any],
        *,
        scores: torch.Tensor,
        task_ids: torch.Tensor,
        init_state_ids: torch.Tensor,
    ) -> None:
        from rlinf.utils.dreamdojo_smoke_artifacts import (
            write_trajectory_artifacts,
        )

        batch = int(scores.shape[0])

        def vector(name: str) -> torch.Tensor:
            value = self._as_tensor(observations.get(name), name).reshape(-1)
            if value.shape != (batch,):
                raise ValueError(f"{name} must have shape ({batch},)")
            return value

        initial_front = self._as_tensor(
            observations.get("rm_initial_front"), "rm_initial_front"
        )
        initial_wrist = self._as_tensor(
            observations.get("rm_initial_wrist"), "rm_initial_wrist"
        )
        front = self._as_tensor(
            observations.get("rm_front_trajectory"), "rm_front_trajectory"
        )
        wrist = self._as_tensor(
            observations.get("rm_wrist_trajectory"), "rm_wrist_trajectory"
        )
        actions = self._as_tensor(observations.get("rm_actions"), "rm_actions")
        replicas = vector("rm_replica").long()
        fifo_task_ids = vector("rm_fifo_task_id").long()
        fifo_init_state_ids = vector("rm_fifo_init_state_id").long()
        fifo_shuffle_rounds = vector("rm_fifo_shuffle_round").long()
        fifo_ordinals = vector("rm_fifo_ordinal").long()
        env_ranks = vector("rm_env_worker_rank").long()
        rollout_epochs = vector("rm_rollout_epoch").long()
        policy_versions = vector("rm_policy_version").long()
        if not torch.all(policy_versions == policy_versions[0]):
            raise RuntimeError(
                "one RM artifact batch contains multiple policy versions"
            )
        cycle = int(policy_versions[0])
        if cycle < 0:
            raise ValueError("RM artifact policy_version must be nonnegative")

        expected_batch_shapes = {
            "rm_initial_front": (batch, 256, 256, 3),
            "rm_initial_wrist": (batch, 256, 256, 3),
            "rm_front_trajectory": (batch, 240, 256, 256, 3),
            "rm_wrist_trajectory": (batch, 240, 256, 256, 3),
            "rm_actions": (batch, 240, 7),
        }
        for name, value in (
            ("rm_initial_front", initial_front),
            ("rm_initial_wrist", initial_wrist),
            ("rm_front_trajectory", front),
            ("rm_wrist_trajectory", wrist),
            ("rm_actions", actions),
        ):
            if tuple(value.shape) != expected_batch_shapes[name]:
                raise ValueError(
                    f"{name} has shape {tuple(value.shape)}, expected "
                    f"{expected_batch_shapes[name]}"
                )

        for row in range(batch):
            write_trajectory_artifacts(
                self.artifact_output_dir,
                cycle=cycle,
                x0_front=initial_front[row].cpu().numpy(),
                x0_wrist=initial_wrist[row].cpu().numpy(),
                front_frames=front[row].cpu().numpy(),
                wrist_frames=wrist[row].cpu().numpy(),
                actions=actions[row].cpu().numpy(),
                task_id=int(task_ids[row]),
                init_state_id=int(init_state_ids[row]),
                fifo_entry={
                    "task_id": int(fifo_task_ids[row]),
                    "init_state_id": int(fifo_init_state_ids[row]),
                    "shuffle_round": int(fifo_shuffle_rounds[row]),
                },
                fifo_ordinal=int(fifo_ordinals[row]),
                env_rank=int(env_ranks[row]),
                rollout_epoch=int(rollout_epochs[row]),
                replica=int(replicas[row]),
                policy_version=cycle,
                probabilities=scores[row].tolist(),
                threshold=self.threshold,
            )
        self._artifact_cycles.add(cycle)

    def finalize_artifact_cycles(self) -> list[dict[str, Any]]:
        if self.artifact_output_dir is None:
            return []
        from rlinf.utils.dreamdojo_smoke_artifacts import (
            finalize_cycle_artifacts,
            validate_cycle_artifacts,
        )

        manifests = []
        for cycle in sorted(self._artifact_cycles):
            finalize_cycle_artifacts(self.artifact_output_dir, cycle=cycle)
            manifests.append(
                validate_cycle_artifacts(self.artifact_output_dir, cycle=cycle)
            )
            self._artifact_cycles.remove(cycle)
        return manifests
