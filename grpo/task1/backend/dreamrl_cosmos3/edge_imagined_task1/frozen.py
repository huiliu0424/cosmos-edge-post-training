# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Generic freeze and value-fingerprint helpers for immutable model services."""

from __future__ import annotations

import hashlib
import json
from typing import Any, TypeVar

import torch
from torch import nn


_ModuleT = TypeVar("_ModuleT", bound=nn.Module)


def freeze_module(module: _ModuleT) -> _ModuleT:
    """Put a module in eval mode, disable gradients, and discard stale grads."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return module


def _materialize_fingerprint_tensor(value: Any, name: str) -> torch.Tensor:
    to_local = getattr(value, "to_local", None)
    if callable(to_local):
        value = to_local()
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"module state {name!r} is not a tensor")
    if value.device.type == "meta":
        raise ValueError(f"module state {name!r} is still on the meta device")
    if value.layout != torch.strided:
        value = value.to_dense()
    value = value.detach().to(device="cpu").contiguous()
    needs_versioned_copy = torch.is_inference(value)
    if not needs_versioned_copy:
        try:
            _ = value._version
        except RuntimeError as error:
            if "Inference tensors do not track version counter" not in str(error):
                raise RuntimeError(
                    f"module state {name!r} version counter check failed"
                ) from error
            needs_versioned_copy = True
    if needs_versioned_copy:
        # NumPy may query the version counter that inference tensors omit.
        # Clone outside inference mode without mutating the frozen source state.
        with torch.inference_mode(False):
            value = value.clone()
    if torch.is_inference(value):
        raise RuntimeError(
            f"module state {name!r} fingerprint snapshot is still an inference tensor"
        )
    try:
        _ = value._version
    except RuntimeError as error:
        raise RuntimeError(
            f"module state {name!r} fingerprint snapshot has no version counter"
        ) from error
    return value


def _update_length_prefixed(digest: Any, payload: bytes) -> None:
    digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
    digest.update(payload)


def module_state_fingerprint(module: nn.Module) -> str:
    """Hash every named parameter and buffer value in deterministic name order."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    digest = hashlib.sha256()
    state = module.state_dict(keep_vars=True)
    for name in sorted(state):
        tensor = _materialize_fingerprint_tensor(state[name], name)
        metadata = json.dumps(
            {
                "dtype": str(tensor.dtype),
                "name": name,
                "shape": list(tensor.shape),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        _update_length_prefixed(digest, metadata)
        raw = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        _update_length_prefixed(digest, raw)
    return digest.hexdigest()


def frozen_module_status(
    module: nn.Module,
    *,
    include_fingerprint: bool = True,
) -> dict[str, Any]:
    """Return a JSON-compatible immutable-module status receipt."""

    if not isinstance(module, nn.Module):
        raise TypeError("module must be a torch.nn.Module")
    parameters = tuple(module.named_parameters())
    modules_in_train_mode = tuple(
        name or "<root>" for name, child in module.named_modules() if child.training
    )
    trainable = tuple(name for name, value in parameters if value.requires_grad)
    gradients = tuple(name for name, value in parameters if value.grad is not None)
    status: dict[str, Any] = {
        "all_modules_eval": not modules_in_train_mode,
        "modules_in_train_mode": list(modules_in_train_mode),
        "parameter_count": sum(value.numel() for _, value in parameters),
        "parameter_tensors": len(parameters),
        "parameters_with_grad": list(gradients),
        "state_tensors": len(module.state_dict()),
        "trainable_parameters": list(trainable),
    }
    if include_fingerprint:
        status["fingerprint"] = module_state_fingerprint(module)
    return status


def assert_module_frozen(
    module: nn.Module,
    *,
    expected_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Fail if any module/parameter is trainable or its state fingerprint changed."""

    if expected_fingerprint is not None and (
        len(expected_fingerprint) != 64
        or any(value not in "0123456789abcdef" for value in expected_fingerprint)
    ):
        raise ValueError("expected_fingerprint must be a lowercase SHA256")
    status = frozen_module_status(
        module,
        include_fingerprint=expected_fingerprint is not None,
    )
    if (
        not status["all_modules_eval"]
        or status["trainable_parameters"]
        or status["parameters_with_grad"]
    ):
        raise RuntimeError(f"module is not frozen: {status}")
    if (
        expected_fingerprint is not None
        and status["fingerprint"] != expected_fingerprint
    ):
        raise RuntimeError(
            "frozen module fingerprint changed: "
            f"{status['fingerprint']} != {expected_fingerprint}"
        )
    return status


__all__ = [
    "assert_module_frozen",
    "freeze_module",
    "frozen_module_status",
    "module_state_fingerprint",
]
