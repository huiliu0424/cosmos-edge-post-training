# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Provide the Torch 2.10 HF checkpoint reader API on the pinned Torch 2.7 image."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner, ReadItem
from torch.futures import Future

CUSTOM_METADATA_KEY = "DCP_SHARDING_INFO"
SAVED_OFFSETS_KEY = "saved_offsets"


@dataclass
class _HFStorageInfo:
    relative_path: str
    shape: torch.Size
    dtype: torch.dtype


class HuggingFaceStorageReader(FileSystemReader):
    """Read safetensors using the interface consumed by Cosmos Framework."""

    def __init__(self, path: str, thread_count: int = 1) -> None:
        super().__init__(path)
        self.thread_count = thread_count

    @staticmethod
    def _copy_read_item(
        stream: object, request: ReadItem, planner: LoadPlanner
    ) -> None:
        slices = tuple(
            slice(offset, offset + length)
            for offset, length in zip(request.storage_offsets, request.lengths)
        )
        tensor = stream.get_slice(request.storage_index.fqn)[slices]
        target = planner.resolve_tensor(request).detach()
        if target.size() != tensor.size():
            raise RuntimeError(
                f"safetensors read size mismatch for {request.storage_index.fqn}: "
                f"{target.size()} != {tensor.size()}"
            )
        target.copy_(tensor)
        planner.commit_tensor(request, target)

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        from safetensors import safe_open

        requests_by_file: dict[str, list[ReadItem]] = {}
        for request in plan.items:
            storage = self.storage_data[request.storage_index]
            if not isinstance(storage, _HFStorageInfo):
                raise TypeError("Hugging Face storage metadata has an invalid type")
            path = Path(storage.relative_path)
            if not path.is_absolute():
                path = Path(self.path) / path
            requests_by_file.setdefault(str(path), []).append(request)

        for filename, requests in requests_by_file.items():
            with safe_open(filename=filename, framework="pt") as stream:
                for request in requests:
                    self._copy_read_item(stream, request, planner)

        future: Future[None] = Future()
        future.set_result(None)
        return future


def install_torch_hf_storage_compat() -> bool:
    """Install the missing module without replacing a native Torch implementation."""

    module_name = "torch.distributed.checkpoint.hf_storage"
    try:
        importlib.import_module(module_name)
        return False
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise

    module = ModuleType(module_name)
    module.CUSTOM_METADATA_KEY = CUSTOM_METADATA_KEY
    module.SAVED_OFFSETS_KEY = SAVED_OFFSETS_KEY
    module.HuggingFaceStorageReader = HuggingFaceStorageReader
    module._HFStorageInfo = _HFStorageInfo
    sys.modules[module_name] = module
    checkpoint = importlib.import_module("torch.distributed.checkpoint")
    checkpoint.hf_storage = module
    return True
