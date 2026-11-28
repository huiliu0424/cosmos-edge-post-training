# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Decode the current Cosmos3 LIBERO action-policy representation."""

import torch


def cosmos_action_to_libero(
    action: torch.Tensor,
    *,
    q01: torch.Tensor | None = None,
    q99: torch.Tensor | None = None,
    action_normalization: str | None = "quantile_rot",
    binarize_gripper: bool = False,
) -> torch.Tensor:
    """Convert model ``[dpos, rot6d, gripper]`` output into LIBERO 7D actions."""

    if not isinstance(action, torch.Tensor):
        raise TypeError("action must be a torch.Tensor")
    if action.ndim < 1 or action.shape[-1] != 10:
        raise ValueError(
            f"Cosmos3 LIBERO action must end in 10 dims, got {tuple(action.shape)}"
        )
    if action_normalization not in (None, "quantile_rot"):
        raise ValueError("action_normalization must be None or 'quantile_rot'")
    if not isinstance(binarize_gripper, bool):
        raise TypeError("binarize_gripper must be a boolean")

    raw = action.detach().float()
    if action_normalization == "quantile_rot":
        if q01 is None or q99 is None:
            raise ValueError("quantile_rot requires q01 and q99 tensors")
        if tuple(q01.shape) != (10,) or tuple(q99.shape) != (10,):
            raise ValueError("LIBERO quantile tensors must each have shape [10]")
        low = q01.to(device=raw.device, dtype=raw.dtype)
        high = q99.to(device=raw.device, dtype=raw.dtype)
        raw = 0.5 * (raw + 1.0) * (high - low) + low

    from cosmos_framework.data.generator.action.pose_utils import convert_rotation

    rotation_matrix = convert_rotation(
        raw[..., 3:9],
        input_format="rot6d",
        output_format="matrix",
        normalize_matrix=True,
    )
    if not isinstance(rotation_matrix, torch.Tensor):
        raise TypeError("Cosmos3 rotation conversion did not return a tensor")
    from scipy.spatial.transform import Rotation

    rotation_shape = (*rotation_matrix.shape[:-2], 3)
    rotation = torch.from_numpy(
        Rotation.from_matrix(
            rotation_matrix.detach().reshape(-1, 3, 3).cpu().numpy()
        )
        .as_rotvec()
        .reshape(rotation_shape)
    ).to(device=raw.device, dtype=torch.float32)
    gripper = (1.0 - 2.0 * raw[..., 9:10]).clamp(-1.0, 1.0)
    if binarize_gripper:
        gripper = torch.where(
            gripper < 0, -torch.ones_like(gripper), torch.ones_like(gripper)
        )
    return torch.cat((raw[..., :3], rotation.float(), gripper), dim=-1)
