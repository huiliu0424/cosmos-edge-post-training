# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Task2 admission wrapper for the sealed historical Euler4 sampler."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from dreamrl_cosmos3.joint_policy_fd_eval import euler4 as historical_euler4


EULER4_ORACLE_SHA256 = (
    "ff4c667c9c8f1a4554144d07c03550c370d8be0980098abae23d0854a66436fc"
)
EULER4_SOLVER_IDENTITY = {
    "forward_calls_per_action_chunk": 4,
    "guidance": 1.0,
    "implementation": (
        "dreamrl_cosmos3.joint_policy_fd_eval.euler4.make_euler4_sampler"
    ),
    "initial_latent_noise": "deterministic_seed_42_historical_contract",
    "name": "first_order_rectified_flow_euler",
    "oracle_sha256": EULER4_ORACLE_SHA256,
    "renoising": False,
    "sample_type": "ode",
    "seed": 42,
    "time_grid": [1.0, 0.75, 0.5, 0.25, 0.0],
}


def euler4_solver_identity() -> dict[str, Any]:
    """Return an independent JSON-compatible copy of the solver contract."""

    return {
        key: list(value) if isinstance(value, list) else value
        for key, value in EULER4_SOLVER_IDENTITY.items()
    }


def _verify_oracle_source() -> Path:
    unresolved = Path(str(historical_euler4.__file__))
    if unresolved.is_symlink():
        raise RuntimeError(
            f"historical Euler4 oracle must not be a symlink: {unresolved}"
        )
    path = unresolved.resolve(strict=True)
    if not path.is_file():
        raise RuntimeError(f"historical Euler4 oracle is not a regular file: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EULER4_ORACLE_SHA256:
        raise RuntimeError(
            "historical Euler4 oracle SHA256 changed: "
            f"{digest} != {EULER4_ORACLE_SHA256}"
        )
    return path


def assert_task2_euler4_sampler(sampler: Any) -> None:
    """Fail closed unless ``sampler`` is the exact historical Euler4 type."""

    _verify_oracle_source()
    expected = EULER4_SOLVER_IDENTITY
    if sampler.__class__.__module__ != historical_euler4.__name__:
        raise RuntimeError("Task2 FD sampler did not come from the historical oracle")
    if sampler.__class__.__name__ != "Euler4Sampler":
        raise RuntimeError("Task2 FD sampler has the wrong historical class")
    if list(getattr(sampler, "t_list", ())) != expected["time_grid"]:
        raise RuntimeError("Task2 FD Euler4 time grid changed")
    if getattr(sampler, "sample_type", None) != expected["sample_type"]:
        raise RuntimeError("Task2 FD Euler4 sample_type changed")
    if getattr(sampler, "num_train_timesteps", None) != 1000.0:
        raise RuntimeError("Task2 FD Euler4 timestep scale changed")
    if type(getattr(sampler, "forward_calls", None)) is not int:
        raise RuntimeError("Task2 FD Euler4 forward counter is unavailable")


def make_task2_euler4_sampler() -> Any:
    """Return the byte-verified historical sampler without reimplementing it."""

    _verify_oracle_source()
    sampler = historical_euler4.make_euler4_sampler()
    assert_task2_euler4_sampler(sampler)
    return sampler


__all__ = [
    "EULER4_ORACLE_SHA256",
    "EULER4_SOLVER_IDENTITY",
    "assert_task2_euler4_sampler",
    "euler4_solver_identity",
    "make_task2_euler4_sampler",
]
