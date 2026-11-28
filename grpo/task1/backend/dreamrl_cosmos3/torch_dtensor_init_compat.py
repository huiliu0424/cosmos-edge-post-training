# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Bridge the pinned Torch 2.7 DTensor embedding initialization gap."""

from __future__ import annotations

from typing import Any


def install_torch_dtensor_embedding_init_compat() -> bool:
    from torch import nn
    from transformers import PreTrainedModel

    original = PreTrainedModel._init_weights
    if getattr(original, "_dreamrl_dtensor_embedding_compat", False):
        return False

    def _init_weights(self: Any, module: nn.Module) -> None:
        try:
            original(self, module)
            return
        except NotImplementedError as error:
            if (
                not isinstance(module, nn.Embedding)
                or module.padding_idx is None
                or "aten.select.int" not in str(error)
            ):
                raise

        padding_idx = module.padding_idx
        module.padding_idx = None
        try:
            original(self, module)
        finally:
            module.padding_idx = padding_idx

    _init_weights._dreamrl_dtensor_embedding_compat = True  # type: ignore[attr-defined]
    PreTrainedModel._init_weights = _init_weights
    return True
