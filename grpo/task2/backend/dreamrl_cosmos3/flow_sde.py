# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Replayable flow-SDE transition used by actor-only DreamRL PPO."""

import math

import torch


def shifted_flow_schedule(
    num_steps: int = 4,
    shift: float = 5.0,
    *,
    sigma_max: float = 0.999,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return the Cosmos3 UniPC-compatible RF sigma grid, including zero."""

    if type(num_steps) is not int or num_steps < 2:
        raise ValueError("num_steps must be an integer >= 2")
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be finite and positive")
    if not 0 < sigma_max < 1:
        raise ValueError("sigma_max must be in (0, 1)")

    sigmas = torch.linspace(
        sigma_max,
        0.0,
        num_steps + 1,
        dtype=torch.float32,
        device=device,
    )
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def wam_g2_flow_schedule(
    num_steps: int = 4,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return WAM G2's native first-order action sigma grid, including zero."""

    if type(num_steps) is not int or num_steps < 2:
        raise ValueError("num_steps must be an integer >= 2")
    return torch.linspace(
        1.0,
        0.0,
        num_steps + 1,
        dtype=torch.float32,
        device=device,
    )


def _batch_scalar(value: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(value, dtype=torch.float32, device=reference.device)
    if value.ndim == 0:
        value = value.expand(reference.shape[0])
    if value.ndim != 1 or value.shape[0] != reference.shape[0]:
        raise ValueError(
            f"transition time must be scalar or [B={reference.shape[0]}], got {tuple(value.shape)}"
        )
    return value.reshape(value.shape[0], *([1] * (reference.ndim - 1)))


def flow_ode_step(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor | float,
    s: torch.Tensor | float,
) -> torch.Tensor:
    """Take one first-order deterministic flow step from noise time ``t`` to ``s``."""

    if x_t.shape != velocity.shape:
        raise ValueError("x_t and velocity must have identical shapes")
    t_b = _batch_scalar(t, x_t)
    s_b = _batch_scalar(s, x_t)
    if torch.any(t_b <= s_b):
        raise ValueError("flow transition requires t > s")
    return x_t.float() - (t_b - s_b) * velocity.float()


def flow_sde_mean_std(
    x_t: torch.Tensor,
    velocity: torch.Tensor,
    t: torch.Tensor | float,
    s: torch.Tensor | float,
    *,
    noise_level: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the DreamRL joint-N2 flow-SDE transition parameters."""

    if x_t.shape != velocity.shape:
        raise ValueError("x_t and velocity must have identical shapes")
    if not math.isfinite(noise_level) or noise_level <= 0:
        raise ValueError("noise_level must be finite and positive")

    x = x_t.float()
    velocity = velocity.float()
    t_b = _batch_scalar(t, x)
    s_b = _batch_scalar(s, x)
    if torch.any(t_b <= s_b) or torch.any(s_b < 0) or torch.any(t_b > 1):
        raise ValueError("flow-SDE transition requires 0 <= s < t <= 1")

    delta = t_b - s_b
    data_time = 1.0 - t_b
    next_data_time = 1.0 - s_b
    x_noise = x - velocity * data_time
    x_clean = x + velocity * t_b
    sde_sigma = noise_level * t_b
    noise_weight = s_b - sde_sigma.square() * delta / (2.0 * t_b)
    mean = x_noise * noise_weight + x_clean * next_data_time
    std = torch.sqrt(delta) * sde_sigma
    return mean, std


def flow_sde_std(
    reference: torch.Tensor,
    t: torch.Tensor | float,
    s: torch.Tensor | float,
    *,
    noise_level: float = 0.5,
) -> torch.Tensor:
    """Return the joint-N2 transition scale for an externally computed mean."""

    if not math.isfinite(noise_level) or noise_level <= 0:
        raise ValueError("noise_level must be finite and positive")
    reference = reference.float()
    t_b = _batch_scalar(t, reference)
    s_b = _batch_scalar(s, reference)
    if torch.any(t_b <= s_b) or torch.any(s_b < 0) or torch.any(t_b > 1):
        raise ValueError("flow-SDE transition requires 0 <= s < t <= 1")
    return torch.sqrt(t_b - s_b) * noise_level * t_b


def gaussian_log_prob(
    sample: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Elementwise float32 log-probability under a diagonal Gaussian."""

    if sample.shape != mean.shape:
        raise ValueError("sample and mean must have identical shapes")
    if torch.any(std <= 0) or not torch.isfinite(std).all():
        raise ValueError("std must be finite and strictly positive")
    sample = sample.float()
    mean = mean.float()
    std = std.float()
    return (
        -torch.log(std)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((sample - mean) / std).square()
    )
