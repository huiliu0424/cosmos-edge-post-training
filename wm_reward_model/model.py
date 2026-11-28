"""Shared-backbone dual-view VideoMAE classifier."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
NUM_FRAMES = 8
NUM_LABELS = 2
SCORE_TRANSFORM = "softmax_success_class_1"
RUNNING_MAX_EVENT = "first_window_threshold_crossing_latched_once"
RUNNING_TOP_K_MEAN_EVENT = (
    "first_running_top_k_mean_threshold_crossing_latched_once"
)


def preprocess_video_batch(frames: torch.Tensor, image_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Convert ``B,T,H,W,C`` uint8 RGB to normalized VideoMAE pixels."""

    if frames.ndim != 5 or frames.shape[-1] != 3:
        raise ValueError(f"expected B,T,H,W,3 frames, got {tuple(frames.shape)}")
    batch, time, height, width, channels = frames.shape
    pixels = frames.to(dtype=torch.float32).permute(0, 1, 4, 2, 3).reshape(
        batch * time, channels, height, width
    )
    pixels = F.interpolate(
        pixels, size=(image_size, image_size), mode="bicubic", align_corners=False
    )
    pixels = pixels.reshape(batch, time, channels, image_size, image_size).div_(255.0)
    mean = pixels.new_tensor(IMAGE_MEAN).view(1, 1, 3, 1, 1)
    std = pixels.new_tensor(IMAGE_STD).view(1, 1, 3, 1, 1)
    return (pixels - mean) / std


class DualViewVideoMAE(nn.Module):
    """Encode full-resolution front and wrist clips with one shared backbone."""

    def __init__(self, backbone: nn.Module, hidden_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.backbone = backbone
        self.fusion_norm = nn.LayerNorm(hidden_size * 2)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, NUM_LABELS)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str) -> DualViewVideoMAE:
        """Initialize the shared encoder from the WMPO VideoMAE base."""

        from transformers import VideoMAEConfig, VideoMAEForVideoClassification

        config = VideoMAEConfig.from_pretrained(
            model_name_or_path,
            num_frames=NUM_FRAMES,
            num_labels=NUM_LABELS,
        )
        source_model = VideoMAEForVideoClassification.from_pretrained(
            model_name_or_path, config=config
        )
        dropout = float(getattr(config, "hidden_dropout_prob", 0.0))
        return cls(source_model.videomae, int(config.hidden_size), dropout)

    @classmethod
    def from_config_dict(cls, config_dict: dict[str, Any]) -> DualViewVideoMAE:
        """Instantiate without network access before loading a full checkpoint."""

        from transformers import VideoMAEConfig, VideoMAEModel

        config = VideoMAEConfig.from_dict(config_dict)
        backbone = VideoMAEModel(config)
        dropout = float(getattr(config, "hidden_dropout_prob", 0.0))
        return cls(backbone, int(config.hidden_size), dropout)

    def forward(self, front: torch.Tensor, wrist: torch.Tensor) -> torch.Tensor:
        if front.shape != wrist.shape:
            raise ValueError(
                f"front and wrist shapes differ: {tuple(front.shape)} vs {tuple(wrist.shape)}"
            )
        joined = torch.cat((front, wrist), dim=0)
        hidden = self.backbone(pixel_values=joined).last_hidden_state.mean(dim=1)
        front_hidden, wrist_hidden = hidden.chunk(2, dim=0)
        fused = torch.cat((front_hidden, wrist_hidden), dim=-1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))

    def videomae_config_dict(self) -> dict[str, Any]:
        return self.backbone.config.to_dict()


def success_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """The single score transform used by train, eval, WM scoring, and PPO."""

    return torch.softmax(logits.float(), dim=-1)[:, 1]


def checkpoint_contract(*, threshold: float, fps: int = 20) -> dict[str, Any]:
    """Serializable deployment semantics pinned alongside model weights."""

    return {
        "input_views": ["front", "wrist"],
        "view_fusion": "shared_videomae_concat_embeddings",
        "input_color_space": "RGB",
        "input_layout": "B,T,H,W,C",
        "fps": fps,
        "num_frames": NUM_FRAMES,
        "image_size": IMAGE_SIZE,
        "resize_mode": "bicubic",
        "resize_align_corners": False,
        "image_mean": list(IMAGE_MEAN),
        "image_std": list(IMAGE_STD),
        "class_labels": {"0": "not_success", "1": "success"},
        "score_transform": SCORE_TRANSFORM,
        "episode_aggregation": "max_window_probability",
        "sparse_reward_event": RUNNING_MAX_EVENT,
        "online_episode_aggregator": "running_max",
        "online_episode_aggregator_k": 1,
        "online_episode_aggregator_min_observations": 1,
        "online_episode_state": [
            "observed_window_count",
            "top_k_scores",
            "latched",
        ],
        "premature_reward_definition": "first_crossing_before_reference_first_success",
        "window_stride": 4,
        "min_end_exclusive": 64,
        "threshold": float(threshold),
    }


def save_checkpoint(
    path: str,
    model: DualViewVideoMAE,
    *,
    threshold: float,
    metadata: dict[str, Any],
) -> None:
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": model.state_dict(),
            "videomae_config": model.videomae_config_dict(),
            "contract": checkpoint_contract(threshold=threshold),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path: str, *, map_location: str | torch.device = "cpu") -> tuple[DualViewVideoMAE, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format_version')}")
    model = DualViewVideoMAE.from_config_dict(payload["videomae_config"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model, payload
