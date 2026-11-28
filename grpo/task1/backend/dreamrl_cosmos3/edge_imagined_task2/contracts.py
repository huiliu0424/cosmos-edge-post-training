# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Fail-closed tensor and identity contracts for Task2 imagined rollouts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from dreamrl_cosmos3.constants import (
    LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS,
    spatial_language_ids,
)


@dataclass(frozen=True)
class Task2Identity:
    """Immutable zero-based LIBERO Spatial Task2 identity."""

    task_id: int
    task: str
    prompt: str
    language_cache_id: int


_TASK2_PROMPT = "pick up the black bowl next to the ramekin and place it on the plate"
TASK2 = Task2Identity(
    task_id=1,
    task=(
        "libero_sim/"
        "pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"
    ),
    prompt=LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS[1],
    language_cache_id=5,
)
if TASK2.prompt != _TASK2_PROMPT:
    raise RuntimeError("LIBERO Spatial Task2 prompt identity changed")
if spatial_language_ids((TASK2.prompt,)) != (TASK2.language_cache_id,):
    raise RuntimeError("LIBERO Spatial Task2 language-cache identity changed")


ACTION_CHUNK_FRAMES = 16
POLICY_ACTION_DIM = 64
FD_ACTION_DIM = 10
IMAGE_HEIGHT = 256
CAMERA_WIDTH = 256
CONCAT_WIDTH = CAMERA_WIDTH * 2
FD_VIDEO_FRAMES = ACTION_CHUNK_FRAMES + 1
IMAGINED_CHUNKS_PER_EPISODE = 15
IMAGINED_SUCCESSOR_FRAMES = IMAGINED_CHUNKS_PER_EPISODE * ACTION_CHUNK_FRAMES

FD_ACTION_SHAPE = (ACTION_CHUNK_FRAMES, FD_ACTION_DIM)
FD_CONDITION_SHAPE = (3, IMAGE_HEIGHT, CONCAT_WIDTH)
FD_VIDEO_SHAPE = (3, FD_VIDEO_FRAMES, IMAGE_HEIGHT, CONCAT_WIDTH)
FD_SUCCESSOR_CHUNK_SHAPE = (
    3,
    ACTION_CHUNK_FRAMES,
    IMAGE_HEIGHT,
    CONCAT_WIDTH,
)
FD_EPISODE_SHAPE = (
    3,
    IMAGINED_SUCCESSOR_FRAMES,
    IMAGE_HEIGHT,
    CONCAT_WIDTH,
)

RM_CAMERA_ORDER = ("front", "wrist")
RM_WINDOW_FRAMES = 8
RM_WINDOW_ENDS = tuple(range(64, IMAGINED_SUCCESSOR_FRAMES + 1, 4))
RM_AGGREGATION = "running_lifetime_top_2_mean"
RM_TOP_K = 2
RM_THRESHOLD = 0.869612455368042
TERMINAL_SUCCESS_REWARD = 5.0
if len(RM_WINDOW_ENDS) != 45 or RM_WINDOW_ENDS[-1] != 240:
    raise RuntimeError("Task2 reward-model window schedule changed")


def _tensor(value: Any, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value


def _uint8_shape(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
) -> torch.Tensor:
    tensor = _tensor(value, name)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.dtype != torch.uint8:
        raise ValueError(f"{name} must be uint8, got {tensor.dtype}")
    return tensor


def validate_fd_condition(condition: Any) -> torch.Tensor:
    """Validate one front-left/wrist-right FD condition request."""

    return _uint8_shape(
        condition,
        name="FD condition",
        shape=FD_CONDITION_SHAPE,
    )


def validate_fd_condition_batch(condition: Any) -> torch.Tensor:
    """Validate the batched runtime condition contract."""

    tensor = _tensor(condition, "batched FD condition")
    if tensor.ndim != 4 or tuple(tensor.shape[1:]) != FD_CONDITION_SHAPE:
        raise ValueError(
            "batched FD condition must have shape "
            f"[B,{','.join(str(value) for value in FD_CONDITION_SHAPE)}], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] <= 0:
        raise ValueError("batched FD condition must contain at least one request")
    if tensor.dtype != torch.uint8:
        raise ValueError(f"batched FD condition must be uint8, got {tensor.dtype}")
    return tensor


def _finite_floating(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
) -> torch.Tensor:
    tensor = _tensor(value, name)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if not tensor.is_floating_point():
        raise ValueError(f"{name} must be floating point, got {tensor.dtype}")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must contain only finite values")
    return tensor


def validate_fd_action(action: Any) -> torch.Tensor:
    """Validate one raw 10D action chunk sent to frozen FD."""

    return _finite_floating(action, name="FD action", shape=FD_ACTION_SHAPE)


def validate_fd_action_batch(action: Any) -> torch.Tensor:
    """Validate batched raw model actions without accepting 7D env actions."""

    tensor = _tensor(action, "batched FD action")
    if tensor.ndim != 3 or tuple(tensor.shape[1:]) != FD_ACTION_SHAPE:
        raise ValueError(
            "batched FD action must have shape [B,16,10], " f"got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] <= 0:
        raise ValueError("batched FD action must contain at least one request")
    if not tensor.is_floating_point():
        raise ValueError(
            f"batched FD action must be floating point, got {tensor.dtype}"
        )
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("batched FD action must contain only finite values")
    return tensor


def fd_action_from_rollout(
    rollout: Mapping[str, Any],
    *,
    executed_libero_action: Any,
) -> torch.Tensor:
    """Convert executed LIBERO 7D actions to canonical raw rot6d10 for FD.

    The complete 64D model-space chain remains in ``rollout`` exclusively for
    GRPO replay. It is validated here but is never sliced or mutated for FD.
    """

    if not isinstance(rollout, Mapping):
        raise TypeError("rollout must be a mapping")
    action_chain = _tensor(rollout.get("action_chain"), "rollout action_chain")
    if (
        action_chain.ndim != 4
        or action_chain.shape[0] <= 0
        or action_chain.shape[1] <= 0
        or tuple(action_chain.shape[2:]) != (ACTION_CHUNK_FRAMES, POLICY_ACTION_DIM)
    ):
        raise ValueError(
            "rollout action_chain must have shape [B,K,16,64], "
            f"got {tuple(action_chain.shape)}"
        )
    if not action_chain.is_floating_point():
        raise ValueError(
            f"rollout action_chain must be floating point, got {action_chain.dtype}"
        )
    if not bool(torch.isfinite(action_chain).all()):
        raise ValueError("rollout action_chain must contain only finite values")

    executed = _tensor(executed_libero_action, "executed LIBERO action")
    if (
        executed.ndim != 3
        or executed.shape[0] != action_chain.shape[0]
        or tuple(executed.shape[1:]) != (ACTION_CHUNK_FRAMES, 7)
    ):
        raise ValueError(
            "executed LIBERO action must have shape [B,16,7] matching the "
            f"replay batch, got {tuple(executed.shape)}"
        )
    if not executed.is_floating_point():
        raise ValueError(
            "executed LIBERO action must be floating point, "
            f"got {executed.dtype}"
        )
    if not bool(torch.isfinite(executed).all()):
        raise ValueError("executed LIBERO action must contain only finite values")
    gripper = executed[..., 6]
    if not bool(torch.all((gripper == -1.0) | (gripper == 1.0))):
        raise ValueError("executed LIBERO gripper must use exact -1/+1 semantics")

    from dreamrl_cosmos3.joint_policy_fd.dataset import _axisangle7_to_rot6d10

    raw7 = executed.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    fd_action = torch.stack(
        [
            _axisangle7_to_rot6d10(np.ascontiguousarray(chunk))
            for chunk in raw7
        ],
        dim=0,
    )
    validate_fd_action_batch(fd_action)
    if not torch.equal(fd_action[..., 9], torch.from_numpy(raw7[..., 6])):
        raise RuntimeError("canonical FD gripper differs from executed LIBERO action")
    return fd_action


def validate_fd_video(video: Any) -> torch.Tensor:
    """Validate one decoded uint8 FD response including duplicate frame0."""

    return _uint8_shape(video, name="FD video", shape=FD_VIDEO_SHAPE)


def validate_fd_video_batch(video: Any) -> torch.Tensor:
    """Validate batched decoded FD responses."""

    tensor = _tensor(video, "batched FD video")
    if tensor.ndim != 5 or tuple(tensor.shape[1:]) != FD_VIDEO_SHAPE:
        raise ValueError(
            "batched FD video must have shape [B,3,17,256,512], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] <= 0:
        raise ValueError("batched FD video must contain at least one request")
    if tensor.dtype != torch.uint8:
        raise ValueError(f"batched FD video must be uint8, got {tensor.dtype}")
    return tensor


def successor_frames_from_fd_video(video: Any) -> torch.Tensor:
    """Drop the duplicated frame0 and retain successor frames 1 through 16."""

    tensor = _tensor(video, "FD video")
    if tensor.ndim == 4:
        validate_fd_video(tensor)
        successors = tensor[:, 1:, :, :]
        if tuple(successors.shape) != FD_SUCCESSOR_CHUNK_SHAPE:
            raise RuntimeError("FD successor-frame slicing changed")
        return successors
    if tensor.ndim == 5:
        validate_fd_video_batch(tensor)
        successors = tensor[:, :, 1:, :, :]
        if tuple(successors.shape[1:]) != FD_SUCCESSOR_CHUNK_SHAPE:
            raise RuntimeError("batched FD successor-frame slicing changed")
        return successors
    raise ValueError(
        "FD video must have per-request or batched rank 4/5, " f"got rank {tensor.ndim}"
    )


def next_policy_observation(
    successor_chunk: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the final successor into uint8 front/wrist BHWC observations."""

    tensor = _tensor(successor_chunk, "batched FD successor chunk")
    if (
        tensor.ndim != 5
        or tuple(tensor.shape[1:]) != FD_SUCCESSOR_CHUNK_SHAPE
        or tensor.shape[0] <= 0
    ):
        raise ValueError(
            "batched FD successor chunk must have shape [B,3,16,256,512], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.uint8:
        raise ValueError(
            f"batched FD successor chunk must be uint8, got {tensor.dtype}"
        )
    final_concat = tensor[:, :, -1, :, :]
    front_chw = final_concat[..., :CAMERA_WIDTH]
    wrist_chw = final_concat[..., CAMERA_WIDTH:]
    expected_chw = (tensor.shape[0], 3, IMAGE_HEIGHT, CAMERA_WIDTH)
    if tuple(front_chw.shape) != expected_chw or tuple(wrist_chw.shape) != expected_chw:
        raise RuntimeError("front/wrist horizontal split changed")
    front = front_chw.permute(0, 2, 3, 1).contiguous()
    wrist = wrist_chw.permute(0, 2, 3, 1).contiguous()
    return front, wrist


def assemble_successor_episode(
    successor_chunks: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Join exactly 15 batched 16-frame successor chunks into 240 frames."""

    chunks = tuple(successor_chunks)
    if len(chunks) != IMAGINED_CHUNKS_PER_EPISODE:
        raise ValueError(
            "Task2 imagined episode requires exactly "
            f"{IMAGINED_CHUNKS_PER_EPISODE} chunks, got {len(chunks)}"
        )
    batch_size: int | None = None
    first_device: torch.device | None = None
    for index, chunk in enumerate(chunks):
        tensor = _tensor(chunk, f"successor chunk {index}")
        if (
            tensor.ndim != 5
            or tuple(tensor.shape[1:]) != FD_SUCCESSOR_CHUNK_SHAPE
            or tensor.shape[0] <= 0
        ):
            raise ValueError(
                f"successor chunk {index} must have shape [B,3,16,256,512], "
                f"got {tuple(tensor.shape)}"
            )
        if tensor.dtype != torch.uint8:
            raise ValueError(
                f"successor chunk {index} must be uint8, got {tensor.dtype}"
            )
        if batch_size is None:
            batch_size = int(tensor.shape[0])
            first_device = tensor.device
        elif tensor.shape[0] != batch_size or tensor.device != first_device:
            raise ValueError("all successor chunks must share batch size and device")
    episode = torch.cat(chunks, dim=2)
    if batch_size is None or tuple(episode.shape) != (batch_size, *FD_EPISODE_SHAPE):
        raise RuntimeError("Task2 imagined episode did not produce 15x16=240 frames")
    return episode


def split_episode_for_reward_model(
    episode: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return front then wrist uint8 ``[B,240,256,256,3]`` RM inputs."""

    tensor = _tensor(episode, "batched imagined episode")
    if (
        tensor.ndim != 5
        or tuple(tensor.shape[1:]) != FD_EPISODE_SHAPE
        or tensor.shape[0] <= 0
    ):
        raise ValueError(
            "batched imagined episode must have shape [B,3,240,256,512], "
            f"got {tuple(tensor.shape)}"
        )
    if tensor.dtype != torch.uint8:
        raise ValueError(f"batched imagined episode must be uint8, got {tensor.dtype}")
    front = tensor[..., :CAMERA_WIDTH].permute(0, 2, 3, 4, 1).contiguous()
    wrist = tensor[..., CAMERA_WIDTH:].permute(0, 2, 3, 4, 1).contiguous()
    expected = (
        tensor.shape[0],
        IMAGINED_SUCCESSOR_FRAMES,
        IMAGE_HEIGHT,
        CAMERA_WIDTH,
        3,
    )
    if tuple(front.shape) != expected or tuple(wrist.shape) != expected:
        raise RuntimeError("reward-model front/wrist episode split changed")
    return front, wrist


def terminal_reward_from_episode_score(score: Any) -> torch.Tensor:
    """Map frozen RM probabilities to the only train-time reward signal."""

    tensor = _tensor(score, "RM episode score")
    if not tensor.is_floating_point():
        raise ValueError(f"RM episode score must be floating point, got {tensor.dtype}")
    if tensor.ndim != 1 or tensor.shape[0] <= 0:
        raise ValueError("RM episode score must have shape [B]")
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError("RM episode score must contain only finite values")
    if bool(((tensor < 0) | (tensor > 1)).any()):
        raise ValueError("RM episode score must be in [0,1]")
    return (tensor >= RM_THRESHOLD).to(dtype=torch.float32).mul_(
        TERMINAL_SUCCESS_REWARD
    )


__all__ = [
    "ACTION_CHUNK_FRAMES",
    "FD_ACTION_DIM",
    "FD_ACTION_SHAPE",
    "FD_CONDITION_SHAPE",
    "FD_EPISODE_SHAPE",
    "FD_SUCCESSOR_CHUNK_SHAPE",
    "FD_VIDEO_SHAPE",
    "IMAGINED_CHUNKS_PER_EPISODE",
    "IMAGINED_SUCCESSOR_FRAMES",
    "POLICY_ACTION_DIM",
    "RM_AGGREGATION",
    "RM_CAMERA_ORDER",
    "RM_THRESHOLD",
    "RM_TOP_K",
    "RM_WINDOW_ENDS",
    "RM_WINDOW_FRAMES",
    "TASK2",
    "Task2Identity",
    "TERMINAL_SUCCESS_REWARD",
    "assemble_successor_episode",
    "fd_action_from_rollout",
    "next_policy_observation",
    "split_episode_for_reward_model",
    "successor_frames_from_fd_video",
    "terminal_reward_from_episode_score",
    "validate_fd_action",
    "validate_fd_action_batch",
    "validate_fd_condition",
    "validate_fd_condition_batch",
    "validate_fd_video",
    "validate_fd_video_batch",
]
