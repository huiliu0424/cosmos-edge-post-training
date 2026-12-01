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

"""Frozen wrapper for the unpromoted shared front+wrist VideoMAE candidate."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

from rlinf.models.embodiment.reward.base_reward_model import BaseRewardModel
from rlinf.utils.embodied_on_policy import fingerprint_named_state

logger = logging.getLogger(__name__)

_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)
_IMAGE_SIZE = 224
_NUM_FRAMES = 8
_NUM_CLASSES = 2
_TRAJECTORY_FRAMES = 240
_WINDOW_ENDS = tuple(range(64, _TRAJECTORY_FRAMES + 1, 4))
if len(_WINDOW_ENDS) != 45:
    raise AssertionError("shared experimental RM must score exactly 45 terminal windows")
_SHARED_RM_URI = (
    "s3://GearHome/release/INPUT_REQUIRED"
    "parity_policy_init/seed42/candidate/train/checkpoint.pt"
)
_SHARED_RM_SHA256 = (
    "ef27c8e70279ef57c63f387dfa358488a19ba9359fbc6c364d45cebcd73650d1"
)
_SHARED_RM_THRESHOLD = 0.869612455368042
_SHARED_RM_TOP_K = 2
_SHARED_RM_REWARD_VALUE = 5.0
_EXPERIMENTAL_CONTRACT = {
    "camera_order": ["front", "wrist"],
    "candidate_status": "candidate_not_promoted",
    "dense_stride": 4,
    "episode_aggregation": "lifetime_top2_mean",
    "frames_per_window": 8,
    "loss": "plain_cross_entropy",
    "reward_form": "binary_terminal",
    "reward_value": _SHARED_RM_REWARD_VALUE,
    "task_conditioned": False,
    "threshold": _SHARED_RM_THRESHOLD,
    "top_k": _SHARED_RM_TOP_K,
    "trajectory_frames": 240,
    "window_ends": list(_WINDOW_ENDS),
}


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


class SharedExperimentalVideoMAERewardModel(BaseRewardModel):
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
                f"shared experimental RM checkpoint SHA-256 {actual_sha256} != {expected_sha256}"
            )
        self.checkpoint_sha256 = actual_sha256
        self.checkpoint_path = checkpoint_path
        self.checkpoint_uri = str(cfg.get("checkpoint_uri", checkpoint_path))
        self.model, payload = self._load_checkpoint(checkpoint_path)
        self.checkpoint_contract = dict(payload["contract"])
        self._validate_contract(payload)
        self.experimental_contract = dict(_EXPERIMENTAL_CONTRACT)
        self.threshold = float(cfg.threshold)
        self.top_k = int(cfg.top_k)
        self.reward_value = float(cfg.reward_value)
        self.reward_output = str(cfg.reward_output)
        if (
            self.threshold != _SHARED_RM_THRESHOLD
            or self.top_k != _SHARED_RM_TOP_K
            or self.reward_value != _SHARED_RM_REWARD_VALUE
            or self.reward_output != "binary"
        ):
            raise ValueError("shared RM external binary-reward contract differs")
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
        self.requires_grad_(False)
        self.eval()
        self._assert_frozen()

    def train(self, mode: bool = True):
        """Keep this experimental inference-only model in eval mode."""

        del mode
        return super().train(False)

    def _assert_frozen(self) -> None:
        trainable = [
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        ]
        gradients = [
            name
            for name, parameter in self.named_parameters()
            if parameter.grad is not None
        ]
        training = [name for name, module in self.named_modules() if module.training]
        if trainable or gradients or training:
            raise RuntimeError(
                "shared experimental RM must remain frozen: "
                f"trainable={trainable[:3]} gradients={gradients[:3]} "
                f"training={training[:3]}"
            )

    def artifact_identity(self) -> dict[str, Any]:
        return {
            "candidate_status": "candidate_not_promoted",
            "checkpoint_contract_compatibility": (
                self.checkpoint_contract_compatibility
            ),
            "checkpoint_uri": self.checkpoint_uri,
            "checkpoint_sha256": self.checkpoint_sha256,
            "experimental": True,
            "experimental_contract": dict(self.experimental_contract),
            "local_path": str(self.checkpoint_path),
        }

    def fingerprint(self) -> dict[str, Any]:
        state = self.model.state_dict()
        names = tuple(sorted(state))
        if not names:
            raise RuntimeError("shared experimental RM has no model state to fingerprint")
        result = fingerprint_named_state(
            state,
            names,
            hash_full_tensor=True,
        )
        result.update(
            {
                "checkpoint_sha256": self.checkpoint_sha256,
                "coverage": "full_all_named_state",
                "experimental_contract_sha256": hashlib.sha256(
                    json.dumps(
                        self.experimental_contract,
                        ensure_ascii=True,
                        separators=(",", ":"),
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
                "state_count": len(names),
            }
        )
        return result

    def frozen_report(self) -> dict[str, Any]:
        self._assert_frozen()
        return {
            "artifact": self.artifact_identity(),
            "fingerprint": self.fingerprint(),
            "frozen": True,
            "optimizer_created": False,
        }

    @staticmethod
    def _load_checkpoint(path: Path) -> tuple[nn.Module, dict[str, Any]]:
        from transformers import VideoMAEConfig, VideoMAEModel

        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format_version") != 1:
            raise ValueError(
                f"unsupported shared experimental RM checkpoint format: "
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
        if metadata.get("deployment_approved") is not False:
            raise ValueError("shared RM candidate must remain unapproved")
        if metadata.get("checkpoint_role") != "deployment_calibration_candidate":
            raise ValueError("shared RM checkpoint role differs from candidate")
        if (
            metadata.get("seed") != 42
            or metadata.get("sampling_mode") != "dense_stride4"
            or float(metadata.get("focal_gamma", math.nan)) != 0.0
        ):
            raise ValueError("shared RM training identity differs")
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
            "episode_aggregation": "max_window_probability",
            "sparse_reward_event": "first_window_threshold_crossing_latched_once",
            "online_episode_aggregator": "running_max",
            "online_episode_aggregator_k": 1,
            "online_episode_aggregator_min_observations": 1,
            "online_episode_state": [
                "observed_window_count",
                "top_k_scores",
                "latched",
            ],
        }
        for key, expected in required.items():
            if self.checkpoint_contract.get(key) != expected:
                raise ValueError(
                    "shared experimental RM embedded contract "
                    f"{key}={self.checkpoint_contract.get(key)!r}, "
                    f"expected {expected!r}"
                )
        missing = object()
        online_future_information = self.checkpoint_contract.get(
            "online_future_information", missing
        )
        if online_future_information is missing:
            if self.checkpoint_sha256 != _SHARED_RM_SHA256:
                raise ValueError(
                    "only the sealed shared RM checkpoint may use the legacy "
                    "contract without online_future_information"
                )
            self.checkpoint_contract_compatibility = (
                "sealed_sha256_legacy_missing_online_future_information_as_false"
            )
        elif online_future_information is False:
            self.checkpoint_contract_compatibility = (
                "explicit_online_future_information_false"
            )
        else:
            raise ValueError(
                "shared experimental RM embedded contract "
                f"online_future_information={online_future_information!r}, "
                "expected False"
            )
        if float(self.checkpoint_contract.get("threshold", math.nan)) != 0.5:
            raise ValueError("shared RM embedded candidate threshold changed")
        state_keys = tuple(payload.get("model_state_dict", {}))
        if not state_keys or any("task_embedding" in key for key in state_keys):
            raise ValueError("shared RM must be task-unconditioned")

    def forward(
        self,
        input_data: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> dict[str, Any]:
        del input_data, labels
        raise NotImplementedError("SharedExperimentalVideoMAERewardModel is inference-only")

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
            raise RuntimeError("shared experimental RM returned an invalid success probability")
        if return_logits:
            logits_result = (
                torch.cat(raw_logits)
                if raw_logits
                else torch.empty((0, _NUM_CLASSES), dtype=torch.float32)
            )
            if logits_result.shape != (len(front), _NUM_CLASSES):
                raise RuntimeError("shared experimental RM returned the wrong raw logit shape")
            if not torch.isfinite(logits_result).all():
                raise RuntimeError("shared experimental RM returned a non-finite raw logit")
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
                "shared experimental RM trajectories must match B,240,256,256,3: "
                f"{tuple(front.shape)} vs {tuple(wrist.shape)}"
            )
        if tuple(front.shape[1:]) != expected_tail:
            raise ValueError(
                f"shared experimental RM trajectory has shape {tuple(front.shape)}, expected "
                f"B,{','.join(map(str, expected_tail))}"
            )
        if front.dtype != torch.uint8 or wrist.dtype != torch.uint8:
            raise TypeError("shared experimental RM trajectories must be uint8 RGB")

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
                    "shared experimental RM returned the wrong number of window scores"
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

    def _terminal_inputs(
        self, observations: Mapping[str, Any]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        dones = self._as_tensor(observations.get("dones"), "dones").bool().reshape(-1)
        batch = int(dones.numel())
        if batch == 0 or not dones.all():
            raise ValueError("shared experimental RM requires synchronous terminal trajectories")
        complete = self._as_tensor(
            observations.get("rm_trajectory_complete"), "rm_trajectory_complete"
        ).bool()
        if complete.shape != (batch,) or not complete.all():
            raise ValueError("shared experimental RM terminal trajectory is incomplete")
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
        return front, wrist, tokens, task_ids, init_state_ids

    def score_terminal_trajectories(
        self,
        observations: Mapping[str, Any],
        *,
        write_artifacts: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Return 45-window diagnostics and the frozen external binary label."""

        if not isinstance(write_artifacts, bool):
            raise TypeError("write_artifacts must be a boolean")
        self._assert_frozen()
        front, wrist, tokens, task_ids, init_state_ids = self._terminal_inputs(
            observations
        )
        batch = int(front.shape[0])
        scores = self._score_trajectories(front, wrist)
        if scores.shape != (batch, len(_WINDOW_ENDS)):
            raise RuntimeError("shared experimental RM returned the wrong trajectory score shape")
        if (
            not torch.isfinite(scores).all()
            or bool(((scores < 0) | (scores > 1)).any())
        ):
            raise RuntimeError("shared experimental RM window scores must be finite and in [0, 1]")
        top_scores = scores.topk(self.top_k, dim=1).values
        aggregates = top_scores.mean(dim=1)
        binary_triggers = aggregates >= self.threshold
        if write_artifacts and self.artifact_output_dir is not None:
            self._write_artifacts(
                observations,
                scores=scores,
                task_ids=task_ids,
                init_state_ids=init_state_ids,
            )
        for row in range(batch):
            logger.info(
                "SHARED_EXPERIMENTAL_RM_TERMINAL token=%d task_id=%d init_state_id=%d "
                "window_count=%d top_scores=%s aggregate=%.8f threshold=%.8f "
                "binary_trigger=%s",
                int(tokens[row]),
                int(task_ids[row]),
                int(init_state_ids[row]),
                len(_WINDOW_ENDS),
                [round(float(score), 8) for score in top_scores[row]],
                float(aggregates[row]),
                self.threshold,
                bool(binary_triggers[row]),
            )
        return {
            "window_ends": torch.tensor(_WINDOW_ENDS, dtype=torch.int64),
            "window_scores": scores.detach().float().cpu(),
            "top_scores": top_scores.detach().float().cpu(),
            "episode_scores": aggregates.detach().float().cpu(),
            "binary_triggers": binary_triggers.detach().bool().cpu(),
        }

    @staticmethod
    def _score_digest(details: Mapping[str, torch.Tensor]) -> str:
        digest = hashlib.sha256()
        for name in (
            "window_ends",
            "window_scores",
            "top_scores",
            "episode_scores",
            "binary_triggers",
        ):
            value = details[name].detach().contiguous().cpu()
            digest.update(name.encode("utf-8"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(json.dumps(list(value.shape)).encode("ascii"))
            digest.update(value.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()

    def verify_repeat_consistency(
        self, observations: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Score the same terminal input twice and require bitwise equality."""

        self._assert_frozen()
        fingerprint_before = self.fingerprint()
        first = self.score_terminal_trajectories(
            observations, write_artifacts=False
        )
        second = self.score_terminal_trajectories(
            observations, write_artifacts=False
        )
        consistent = all(
            torch.equal(first[name], second[name])
            for name in (
                "window_ends",
                "window_scores",
                "top_scores",
                "episode_scores",
                "binary_triggers",
            )
        )
        fingerprint_after = self.fingerprint()
        if not consistent:
            raise RuntimeError("shared experimental RM repeated scoring produced different outputs")
        if fingerprint_before != fingerprint_after:
            raise RuntimeError("shared experimental RM fingerprint changed during repeated scoring")
        report = {
            "consistent": True,
            "score_sha256": self._score_digest(first),
            "window_count": len(_WINDOW_ENDS),
            "fingerprint": fingerprint_after,
        }
        json.dumps(report, allow_nan=False, sort_keys=True)
        return report

    def compute_reward(self, observations: dict[str, Any]) -> torch.Tensor:
        dones = self._as_tensor(observations.get("dones"), "dones").bool().reshape(-1)
        batch = int(dones.numel())
        if not dones.any():
            return torch.zeros(batch, dtype=torch.float32)
        details = self.score_terminal_trajectories(
            observations, write_artifacts=True
        )
        return torch.where(
            details["binary_triggers"],
            torch.full_like(details["episode_scores"], self.reward_value),
            torch.zeros_like(details["episode_scores"]),
        )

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


def create_frozen_shared_experimental_reward_model(
    *, cfg: DictConfig, **kwargs: Any
) -> SharedExperimentalVideoMAERewardModel:
    """Build the immutable Task2 RM used inside the imagined environment."""

    if kwargs:
        raise ValueError(
            f"unexpected Task2 reward-model factory kwargs: {sorted(kwargs)}"
        )
    expected = {
        "checkpoint_uri": _SHARED_RM_URI,
        "checkpoint_sha256": _SHARED_RM_SHA256,
        "threshold": _SHARED_RM_THRESHOLD,
        "camera_order": ["front", "wrist"],
        "trajectory_frames": 240,
        "frames_per_window": 8,
        "window_end_start": 64,
        "window_end_stop": 240,
        "window_stride": 4,
        "window_count": 45,
        "episode_aggregation": "lifetime_top2_mean",
        "top_k": 2,
        "task_conditioned": False,
        "loss": "plain_cross_entropy",
        "candidate_status": "candidate_not_promoted",
        "reward_output": "binary",
        "reward_value": 5.0,
    }
    for name, required in expected.items():
        actual = cfg.get(name)
        if OmegaConf.is_list(actual):
            actual = list(actual)
        if actual != required:
            raise ValueError(
                f"Task2 RM factory {name}={actual!r}, expected {required!r}"
            )
    runtime = SharedExperimentalVideoMAERewardModel(cfg)
    if (
        runtime.threshold != _SHARED_RM_THRESHOLD
        or runtime.top_k != _SHARED_RM_TOP_K
        or runtime.reward_value != _SHARED_RM_REWARD_VALUE
        or runtime.reward_output != "binary"
        or runtime.checkpoint_uri != _SHARED_RM_URI
        or runtime.checkpoint_sha256 != _SHARED_RM_SHA256
    ):
        raise RuntimeError("loaded Task2 reward-model identity differs")
    runtime._assert_frozen()
    return runtime


__all__ = [
    "SharedExperimentalVideoMAERewardModel",
    "create_frozen_shared_experimental_reward_model",
]

# The release uses the current deployment's resource identity.
_SHARED_RM_URI = __import__("os").environ.get("EDGE_RELEASE_RM_URI", "unconfigured")
