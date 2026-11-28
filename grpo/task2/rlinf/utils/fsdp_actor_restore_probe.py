# Copyright 2025 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read-only receipts for a fully materialized actor DCP restore probe."""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
from pathlib import Path
from typing import Any

import torch
from torch.distributed import checkpoint as dcp
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    TensorStorageMetadata,
)
from torch.distributed.tensor import DTensor

from rlinf.hybrid_engines.fsdp.strategy.base import _make_fsspec_reader
from rlinf.utils.checkpoint_storage import (
    is_s3_checkpoint_uri,
    join_checkpoint_path,
    validate_s3_checkpoint_uri,
)
from rlinf.utils.s3_transfer import S3_ENDPOINT_URL, S3_TRANSFER_PART_SIZE_BYTES

try:
    from torch.distributed._shard.sharded_tensor import ShardedTensor
except ImportError:  # pragma: no cover - supported torch versions provide this
    ShardedTensor = ()  # type: ignore[assignment,misc]


_ROOT_KEY = "fsdp_checkpoint"
_MODEL_PREFIX = f"{_ROOT_KEY}.model."
_OPTIMIZER_STATE_PREFIX = f"{_ROOT_KEY}.optimizers.state."
_OPTIMIZER_GROUP_PREFIX = f"{_ROOT_KEY}.optimizers.param_groups."
_SCHEDULER_PREFIX = f"{_ROOT_KEY}.lr_schedulers."
_LEGACY_RNG_PREFIX = f"{_ROOT_KEY}.rng."
_RANK_LOCAL_RNG_PREFIX = f"{_ROOT_KEY}.rng_by_rank."
_FSDP_VERSION_KEY = f"{_ROOT_KEY}.fsdp_version"
_REQUIRED_RNG_NAMES = ("cpu", "numpy", "random", "cuda")
_MAX_PROBE_TENSOR_BYTES = 64 * 1024
_OPTIMIZER_SAMPLE_NAMES = ("step", "exp_avg", "exp_avg_sq")
_SCHEDULER_STATE_NAMES = ("last_epoch", "_step_count")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_value(value: Any) -> str:
    """Return a deterministic SHA-256 for tensor and scheduler/RNG state."""

    digest = hashlib.sha256()
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    else:
        digest.update(pickle.dumps(value, protocol=5))
    return digest.hexdigest()


def fingerprint_local_optimizer_state(
    optimizer: torch.optim.Optimizer,
) -> dict[str, Any]:
    """Hash all owned optimizer state, excluding FSDP's empty local shards.

    With use_orig_params, warmup creates AdamW placeholders even for parameters
    with no elements on this rank. FSDP legitimately omits those placeholders
    on restore; their scalar step is not owned by this rank. Nonempty shards,
    every optimizer group, and the ownership map must still match exactly.
    """
    saved = optimizer.state_dict()
    owned, empty = set(), set()
    for stored_group, live_group in zip(
        saved["param_groups"], optimizer.param_groups, strict=True
    ):
        for index, parameter in zip(
            stored_group["params"], live_group["params"], strict=True
        ):
            local = (
                parameter.to_local() if isinstance(parameter, DTensor) else parameter
            )
            (owned if local.numel() else empty).add(index)
    missing = owned.difference(saved["state"])
    if missing:
        raise RuntimeError(f"Owned optimizer shards have no state: {sorted(missing)}")
    entries = {}
    for index in sorted(owned):
        entries[str(index)] = {
            name: fingerprint_value(
                value.to_local() if isinstance(value, DTensor) else value
            )
            for name, value in saved["state"][index].items()
        }
    return {
        "state": entries,
        "param_groups": saved["param_groups"],
        "owned_parameter_indices": sorted(owned),
        "empty_parameter_indices": sorted(empty),
    }


def resolve_actor_checkpoint_root(checkpoint_root: str | Path) -> Path:
    """Resolve either a global-step root or its native ``actor`` directory."""

    raw = Path(checkpoint_root)
    if not raw.is_absolute():
        raise ValueError("actor checkpoint root must be absolute")
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError("actor checkpoint root must be a nonsymlink directory")
    root = raw.resolve(strict=True)
    candidates = []
    if (root / "dcp_checkpoint").is_dir():
        candidates.append(root)
    if (root / "actor" / "dcp_checkpoint").is_dir():
        candidates.append(root / "actor")
    if len(candidates) != 1:
        raise ValueError(
            "checkpoint root must contain exactly one native actor/dcp_checkpoint"
        )
    actor_root = candidates[0]
    dcp_root = actor_root / "dcp_checkpoint"
    if actor_root.is_symlink() or dcp_root.is_symlink():
        raise ValueError("actor DCP checkpoint must not contain a symlink root")
    return actor_root


def _tensor_numel(metadata: TensorStorageMetadata) -> int:
    return math.prod(metadata.size) if len(metadata.size) else 1


def _tensor_nbytes(metadata: TensorStorageMetadata) -> int:
    element_size = torch.empty((), dtype=metadata.properties.dtype).element_size()
    return _tensor_numel(metadata) * element_size


def _metadata_path(metadata: Any, key: str) -> tuple[Any, ...]:
    planner_data = metadata.planner_data
    if not isinstance(planner_data, dict):
        raise RuntimeError("DCP metadata is missing planner paths")
    path = planner_data.get(key)
    if not isinstance(path, tuple) or not path or path[0] != _ROOT_KEY:
        raise RuntimeError(f"DCP metadata has an invalid planner path for {key}")
    return path


def _model_candidates(metadata: Any) -> list[tuple[int, str, str]]:
    candidates = []
    for key, record in metadata.state_dict_metadata.items():
        if not key.startswith(_MODEL_PREFIX) or not isinstance(
            record, TensorStorageMetadata
        ):
            continue
        nbytes = _tensor_nbytes(record)
        if nbytes > _MAX_PROBE_TENSOR_BYTES:
            continue
        path = _metadata_path(metadata, key)
        candidates.append((nbytes, str(path[-1]), key))
    return candidates


def _select_model_key(metadata: Any) -> str:
    candidates = [
        (not model_name.endswith("bias"), nbytes, key)
        for nbytes, model_name, key in _model_candidates(metadata)
    ]
    if not candidates:
        raise RuntimeError(
            "DCP model state has no tensor small enough for the restore probe"
        )
    return min(candidates)[-1]


def _optimizer_sample_candidates(
    metadata: Any,
) -> list[tuple[int, str, dict[str, str]]]:
    candidates = []
    model_keys = {
        model_name: key for _, model_name, key in _model_candidates(metadata)
    }
    for model_name, model_key in model_keys.items():
        optimizer_prefix = f"{_OPTIMIZER_STATE_PREFIX}{model_name}."
        keys = {
            name: f"{optimizer_prefix}{name}" for name in _OPTIMIZER_SAMPLE_NAMES
        }
        records = {
            name: metadata.state_dict_metadata.get(key) for name, key in keys.items()
        }
        if not all(isinstance(record, TensorStorageMetadata) for record in records.values()):
            continue
        if _tensor_numel(records["step"]) != 1:
            continue
        moment_nbytes = sum(
            _tensor_nbytes(records[name]) for name in ("exp_avg", "exp_avg_sq")
        )
        if any(
            _tensor_nbytes(records[name]) > _MAX_PROBE_TENSOR_BYTES
            for name in ("exp_avg", "exp_avg_sq")
        ):
            continue
        candidates.append(
            (
                moment_nbytes,
                model_name,
                {"model": model_key, **keys},
            )
        )
    return candidates


def _select_optimizer_sample_keys(
    metadata: Any, *, preferred_parameters: set[str] | None = None
) -> dict[str, str]:
    candidates = _optimizer_sample_candidates(metadata)
    if preferred_parameters is not None:
        candidates = [
            candidate for candidate in candidates if candidate[1] in preferred_parameters
        ]
    if not candidates:
        scope = " in optimizer group 0" if preferred_parameters is not None else ""
        raise RuntimeError(
            "DCP optimizer state has no complete sampled Adam state" + scope
        )
    return min(candidates)[-1]


def _select_optimizer_step_key(metadata: Any, model_key: str) -> str:
    """Backward-compatible helper retained for callers and tests."""

    model_name = str(_metadata_path(metadata, model_key)[-1])
    for _, candidate_name, keys in _optimizer_sample_candidates(metadata):
        if candidate_name == model_name:
            return keys["step"]
    raise RuntimeError("DCP optimizer state has no scalar step tensor for model sample")


def _optimizer_group_keys(metadata: Any, field: str) -> dict[str, str]:
    result: dict[str, str] = {}
    index = 0
    while True:
        key = f"{_OPTIMIZER_GROUP_PREFIX}{index}.{field}"
        if key not in metadata.state_dict_metadata:
            break
        result[str(index)] = key
        index += 1
    if not result:
        raise RuntimeError(f"DCP optimizer param groups are missing {field}")
    return result


def _nested_value(path: tuple[Any, ...], value: Any) -> Any:
    if not path:
        return value
    head, *tail = path
    child = _nested_value(tuple(tail), value)
    if isinstance(head, int):
        result = [None] * (head + 1)
        result[head] = child
        return result
    return {head: child}


def _lookup_path(value: Any, path: tuple[Any, ...]) -> Any:
    current = value
    for item in path:
        current = current[item]
    return current


def _placeholder(record: Any) -> Any:
    if isinstance(record, TensorStorageMetadata):
        return torch.empty(tuple(record.size), dtype=record.properties.dtype)
    if isinstance(record, BytesStorageMetadata):
        return None
    raise TypeError(f"unsupported DCP storage metadata: {type(record)!r}")


def _merge_selected_targets(left: Any, right: Any) -> Any:
    if isinstance(left, dict) and isinstance(right, dict):
        result = dict(left)
        for key, value in right.items():
            result[key] = (
                _merge_selected_targets(result[key], value) if key in result else value
            )
        return result
    if isinstance(left, list) and isinstance(right, list):
        result = list(left)
        if len(result) < len(right):
            result.extend([None] * (len(right) - len(result)))
        for index, value in enumerate(right):
            if value is not None:
                result[index] = (
                    _merge_selected_targets(result[index], value)
                    if result[index] is not None
                    else value
                )
        return result
    raise RuntimeError("selected DCP planner paths overlap")


def _load_selected_values(
    dcp_root: str | Path,
    metadata: Any,
    keys: list[str],
    *,
    storage_reader: Any | None = None,
) -> dict[str, Any]:
    target: dict[str, Any] = {}
    for key in keys:
        record = metadata.state_dict_metadata[key]
        path = _metadata_path(metadata, key)
        target = _merge_selected_targets(
            target, _nested_value(path, _placeholder(record))
        )
    if storage_reader is None:
        dcp.load(target, checkpoint_id=dcp_root)
    else:
        dcp.load(target, storage_reader=storage_reader)
    return {key: _lookup_path(target, _metadata_path(metadata, key)) for key in keys}


def _resolve_s3_actor_checkpoint(
    checkpoint_root: str,
) -> tuple[str, str, Any, dict[str, int], str]:
    root = validate_s3_checkpoint_uri(checkpoint_root)
    name = root.rsplit("/", 1)[-1]
    if name == "actor":
        actor_root = root
    elif name.startswith("global_step_"):
        actor_root = join_checkpoint_path(root, "actor")
    else:
        raise ValueError(
            "S3 checkpoint root must be a global_step directory or its actor child"
        )
    dcp_root = join_checkpoint_path(actor_root, "dcp_checkpoint")

    from fsspec.core import url_to_fs

    filesystem, path = url_to_fs(
        dcp_root,
        endpoint_url=S3_ENDPOINT_URL,
        skip_instance_cache=True,
        default_block_size=S3_TRANSFER_PART_SIZE_BYTES,
        default_cache_type="none",
        max_concurrency=1,
    )
    normalized_root = str(path).strip("/")
    found = filesystem.find(path, detail=True)
    if not isinstance(found, dict):
        found = {item: filesystem.info(item) for item in found}
    files: dict[str, int] = {}
    for raw_name, raw_record in found.items():
        record = dict(raw_record)
        if record.get("type") == "directory":
            continue
        object_name = str(record.get("name", raw_name)).strip("/")
        if not object_name.startswith(f"{normalized_root}/"):
            raise RuntimeError("S3 actor DCP inventory escaped its prefix")
        relative = object_name[len(normalized_root) + 1 :]
        if not relative or "/" in relative or relative in files:
            raise RuntimeError("S3 actor DCP inventory contains an invalid key")
        files[relative] = int(record.get("size", -1))
    metadata_path = f"{str(path).rstrip('/')}/.metadata"
    try:
        metadata_payload = filesystem.cat_file(metadata_path)
    except FileNotFoundError:
        raise RuntimeError("actor DCP metadata is missing") from None
    metadata_sha256 = hashlib.sha256(metadata_payload).hexdigest()
    storage_reader = _make_fsspec_reader(dcp_root)
    return actor_root, dcp_root, storage_reader, files, metadata_sha256


def _selection_record(metadata: Any, key: str, value: Any) -> dict[str, Any]:
    record = metadata.state_dict_metadata[key]
    result = {
        "key": key,
        "path": list(_metadata_path(metadata, key)),
        "sha256": fingerprint_value(value),
    }
    if isinstance(record, TensorStorageMetadata):
        tensor = value.detach().cpu()
        result.update(
            {
                "dtype": str(record.properties.dtype),
                "shape": list(record.size),
                "finite": bool(torch.isfinite(tensor).all().item())
                if tensor.is_floating_point() or tensor.is_complex()
                else True,
                "nonzero_count": int(torch.count_nonzero(tensor).item()),
            }
        )
        if _tensor_numel(record) == 1:
            result["scalar"] = value.detach().cpu().item()
    elif isinstance(value, (bool, int, float, str)) or value is None:
        result["scalar"] = value
    return result


def inspect_actor_dcp(
    actor_root: str | Path,
    *,
    expected_shards: int = 32,
    load_source_values: bool = False,
    load_rng_values_only: bool = False,
    selected_keys: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail closed on the native actor DCP layout and training-state metadata."""

    expected_names = {f"__{rank}_0.distcp" for rank in range(expected_shards)}
    remote = is_s3_checkpoint_uri(str(actor_root))
    if remote:
        (
            actor_root,
            dcp_root,
            storage_reader,
            dcp_files,
            metadata_sha256,
        ) = _resolve_s3_actor_checkpoint(str(actor_root))
        if dcp_files.get(".metadata", 0) <= 0:
            raise RuntimeError("actor DCP metadata is missing or empty")
        observed_names = {name for name in dcp_files if name.endswith(".distcp")}
        unexpected = sorted(set(dcp_files) - {".metadata", *observed_names})
        if unexpected:
            raise RuntimeError(
                f"actor DCP contains unexpected objects: {unexpected}"
            )
        files = {name: dcp_files[name] for name in sorted(observed_names)}
        metadata = storage_reader.read_metadata()
    else:
        actor_root = resolve_actor_checkpoint_root(actor_root)
        dcp_root = actor_root / "dcp_checkpoint"
        metadata_path = dcp_root / ".metadata"
        if (
            metadata_path.is_symlink()
            or not metadata_path.is_file()
            or metadata_path.stat().st_size <= 0
        ):
            raise RuntimeError("actor DCP metadata is missing or empty")
        shard_paths = sorted(dcp_root.glob("*.distcp"))
        observed_names = {path.name for path in shard_paths}
        if any(
            path.is_symlink() or not path.is_file() or path.stat().st_size <= 0
            for path in shard_paths
        ):
            raise RuntimeError("actor DCP contains a non-regular or empty shard")
        files = {path.name: path.stat().st_size for path in shard_paths}
        metadata_sha256 = _sha256_file(metadata_path)
        storage_reader = None
        metadata = FileSystemReader(dcp_root).read_metadata()

    if observed_names != expected_names:
        raise RuntimeError(
            "actor DCP shard set mismatch: "
            f"missing={sorted(expected_names - observed_names)}, "
            f"extra={sorted(observed_names - expected_names)}"
        )
    if any(size <= 0 for size in files.values()):
        raise RuntimeError("actor DCP contains an empty shard")
    keys = tuple(sorted(metadata.state_dict_metadata))
    legacy_rng_keys = {
        name: f"{_LEGACY_RNG_PREFIX}{name}" for name in _REQUIRED_RNG_NAMES
    }
    rank_local_rng_keys = {
        str(rank): {
            name: f"{_RANK_LOCAL_RNG_PREFIX}{rank}.{name}"
            for name in _REQUIRED_RNG_NAMES
        }
        for rank in range(expected_shards)
    }
    has_legacy_rng = any(key.startswith(_LEGACY_RNG_PREFIX) for key in keys)
    has_rank_local_rng = any(key.startswith(_RANK_LOCAL_RNG_PREFIX) for key in keys)
    if has_legacy_rng == has_rank_local_rng:
        raise RuntimeError(
            "actor DCP must contain exactly one supported RNG state format"
        )
    rng_restore_semantics = "canonical_legacy" if has_legacy_rng else "rank_local"
    selected_rng_keys: dict[str, Any]
    if has_legacy_rng:
        missing_rng = [name for name, key in legacy_rng_keys.items() if key not in keys]
        selected_rng_keys = legacy_rng_keys
    else:
        missing_rng = [
            f"{rank}.{name}"
            for rank, rank_keys in rank_local_rng_keys.items()
            for name, key in rank_keys.items()
            if key not in keys
        ]
        selected_rng_keys = rank_local_rng_keys
    if missing_rng:
        raise RuntimeError(f"actor DCP is missing RNG state: {missing_rng}")

    required_counts = {
        "model": sum(key.startswith(_MODEL_PREFIX) for key in keys),
        "optimizer_state": sum(key.startswith(_OPTIMIZER_STATE_PREFIX) for key in keys),
        "optimizer_param_groups": sum(
            key.startswith(_OPTIMIZER_GROUP_PREFIX) for key in keys
        ),
        "lr_schedulers": sum(key.startswith(_SCHEDULER_PREFIX) for key in keys),
        "rng": sum(
            key.startswith((_LEGACY_RNG_PREFIX, _RANK_LOCAL_RNG_PREFIX)) for key in keys
        ),
        "fsdp_version": int(_FSDP_VERSION_KEY in keys),
    }
    if any(count <= 0 for count in required_counts.values()):
        raise RuntimeError(
            f"actor DCP lacks complete training state: {required_counts}"
        )
    if load_source_values and load_rng_values_only:
        raise RuntimeError("source-value and RNG-only probes are mutually exclusive")
    if (load_source_values or load_rng_values_only) and torch.distributed.is_initialized():
        raise RuntimeError(
            "source fingerprints must be read before actor distributed init"
        )

    optimizer_group_lr_keys = _optimizer_group_keys(metadata, "lr")
    optimizer_group_param_keys = _optimizer_group_keys(metadata, "params")
    if set(optimizer_group_lr_keys) != set(optimizer_group_param_keys):
        raise RuntimeError("DCP optimizer param-group fields are inconsistent")

    sampled_optimizer_groups: list[int] = []
    if selected_keys is None:
        optimizer_group_samples: dict[str, dict[str, str]] = {}
        group_parameter_values = _load_selected_values(
            dcp_root,
            metadata,
            list(optimizer_group_param_keys.values()),
            storage_reader=storage_reader,
        )
        for index, key in optimizer_group_param_keys.items():
            value = group_parameter_values[key]
            if not isinstance(value, list) or not all(
                isinstance(name, str) for name in value
            ):
                raise RuntimeError(
                    f"DCP optimizer group {index} has invalid parameters"
                )
            optimizer_group_samples[index] = _select_optimizer_sample_keys(
                metadata, preferred_parameters=set(value)
            )
            sampled_optimizer_groups.append(int(index))
        primary_sample = optimizer_group_samples["0"]
        selected_keys = {
            "model": primary_sample["model"],
            "optimizer": primary_sample["step"],
            "optimizer_exp_avg": primary_sample["exp_avg"],
            "optimizer_exp_avg_sq": primary_sample["exp_avg_sq"],
            "optimizer_group_samples": optimizer_group_samples,
            "scheduler": f"{_SCHEDULER_PREFIX}0.last_epoch",
            "scheduler_step_count": f"{_SCHEDULER_PREFIX}0._step_count",
            "optimizer_group_lrs": optimizer_group_lr_keys,
            "rng": selected_rng_keys,
        }
    else:
        selected_keys = dict(selected_keys)
        if selected_keys.get("rng") != selected_rng_keys:
            raise RuntimeError("selected DCP RNG keys do not match checkpoint format")

    flat_selected_keys = [
        selected_keys.get("model"),
        selected_keys.get("optimizer"),
        selected_keys.get("optimizer_exp_avg"),
        selected_keys.get("optimizer_exp_avg_sq"),
        selected_keys.get("scheduler"),
        selected_keys.get("scheduler_step_count"),
    ]
    group_sample_selection = selected_keys.get("optimizer_group_samples")
    if not isinstance(group_sample_selection, dict) or not group_sample_selection:
        raise RuntimeError("selected DCP optimizer group samples are malformed")
    if set(group_sample_selection) != set(optimizer_group_lr_keys):
        raise RuntimeError("selected DCP optimizer group samples are incomplete")
    for sample in group_sample_selection.values():
        if not isinstance(sample, dict) or set(sample) != {
            "model",
            "step",
            "exp_avg",
            "exp_avg_sq",
        }:
            raise RuntimeError("selected DCP optimizer group sample is malformed")
        flat_selected_keys.extend(sample.values())
    group_lr_selection = selected_keys.get("optimizer_group_lrs")
    if not isinstance(group_lr_selection, dict):
        raise RuntimeError("selected DCP optimizer group LR keys are malformed")
    flat_selected_keys.extend(group_lr_selection.values())
    if any(
        not isinstance(key, str) or key not in metadata.state_dict_metadata
        for key in flat_selected_keys
    ):
        raise RuntimeError("selected DCP training-state key is missing")
    if group_lr_selection != optimizer_group_lr_keys:
        raise RuntimeError("selected DCP optimizer group LR keys are incomplete")

    inventory_payload = json.dumps(files, sort_keys=True, separators=(",", ":"))
    receipt = {
        "schema_version": 2,
        "actor_root": str(actor_root),
        "dcp_root": str(dcp_root),
        "metadata_sha256": metadata_sha256,
        "size_inventory_sha256": hashlib.sha256(inventory_payload.encode()).hexdigest(),
        "shard_count": len(files),
        "shard_sizes": files,
        "state_counts": required_counts,
        "selected_keys": selected_keys,
        "sampled_optimizer_group": (
            sampled_optimizer_groups[0] if sampled_optimizer_groups else None
        ),
        "sampled_optimizer_groups": sampled_optimizer_groups,
        "rng_restore_semantics": rng_restore_semantics,
        "state_validation_scope": "metadata_and_sampled_fingerprints",
    }
    if not load_source_values and not load_rng_values_only:
        return receipt

    if load_rng_values_only:
        rng_keys = (
            list(legacy_rng_keys.values())
            if has_legacy_rng
            else [
                key
                for rank_keys in rank_local_rng_keys.values()
                for key in rank_keys.values()
            ]
        )
        loaded_values = _load_selected_values(
            dcp_root,
            metadata,
            rng_keys,
            storage_reader=storage_reader,
        )
        if has_legacy_rng:
            selected_rng = {
                name: _selection_record(metadata, key, loaded_values[key])
                for name, key in legacy_rng_keys.items()
            }
            receipt["selected"] = {"rng": selected_rng}
        else:
            receipt["selected"] = {
                "rng_by_rank": {
                    rank: {
                        name: _selection_record(metadata, key, loaded_values[key])
                        for name, key in rank_keys.items()
                    }
                    for rank, rank_keys in rank_local_rng_keys.items()
                }
            }
        receipt["state_validation_scope"] = "metadata_and_exact_rng_fingerprints"
        return receipt

    component_keys = (
        ("model", selected_keys["model"]),
        ("optimizer", selected_keys["optimizer"]),
        ("optimizer_exp_avg", selected_keys["optimizer_exp_avg"]),
        ("optimizer_exp_avg_sq", selected_keys["optimizer_exp_avg_sq"]),
        ("scheduler", selected_keys["scheduler"]),
        ("scheduler_step_count", selected_keys["scheduler_step_count"]),
    )
    all_selected_keys = [key for _, key in component_keys]
    all_selected_keys.extend(
        key
        for sample in group_sample_selection.values()
        for key in sample.values()
    )
    all_selected_keys.extend(group_lr_selection.values())
    if has_legacy_rng:
        all_selected_keys.extend(legacy_rng_keys.values())
    else:
        all_selected_keys.extend(
            key
            for rank_keys in rank_local_rng_keys.values()
            for key in rank_keys.values()
        )
    all_selected_keys = list(dict.fromkeys(all_selected_keys))
    loaded_values = _load_selected_values(
        dcp_root,
        metadata,
        all_selected_keys,
        storage_reader=storage_reader,
    )

    selected = {}
    for name, key in component_keys:
        value = loaded_values[key]
        selected[name] = _selection_record(metadata, key, value)
    selected["optimizer_group_samples"] = {}
    for index, sample in group_sample_selection.items():
        selected["optimizer_group_samples"][index] = {
            name: _selection_record(metadata, key, loaded_values[key])
            for name, key in sample.items()
        }
    selected["optimizer_group_lrs"] = {}
    for index, key in group_lr_selection.items():
        selected["optimizer_group_lrs"][index] = _selection_record(
            metadata, key, loaded_values[key]
        )
    if has_legacy_rng:
        selected["rng"] = {}
        for name, key in legacy_rng_keys.items():
            value = loaded_values[key]
            selected["rng"][name] = _selection_record(metadata, key, value)
    else:
        selected["rng_by_rank"] = {}
        for rank, rank_keys in rank_local_rng_keys.items():
            selected["rng_by_rank"][rank] = {}
            for name, key in rank_keys.items():
                value = loaded_values[key]
                selected["rng_by_rank"][rank][name] = _selection_record(
                    metadata, key, value
                )
    receipt["selected"] = selected
    return receipt


def assert_same_dcp_inventory(
    source_receipt: dict[str, Any], local_receipt: dict[str, Any]
) -> None:
    """Require the complete source inventory on every actor node."""

    fields = (
        "metadata_sha256",
        "size_inventory_sha256",
        "shard_count",
        "shard_sizes",
        "state_counts",
        "selected_keys",
        "rng_restore_semantics",
    )
    mismatches = [
        field
        for field in fields
        if local_receipt.get(field) != source_receipt.get(field)
    ]
    if mismatches:
        raise RuntimeError(f"actor-node DCP inventory mismatch: {mismatches}")


def _materialize_runtime_value(
    value: Any, *, gather_device: torch.device
) -> tuple[Any | None, str]:
    if isinstance(value, DTensor):
        return value.full_tensor().detach().cpu(), "dtensor_full"
    if ShardedTensor and isinstance(value, ShardedTensor):
        process_group = value._process_group
        group_rank = torch.distributed.get_rank(process_group)
        metadata = value.metadata()
        world_size = torch.distributed.get_world_size(process_group)
        rank_sizes = [0] * world_size
        shard_placements = {}
        max_rank_size = 0
        for shard_metadata in metadata.shards_metadata:
            shard_rank = shard_metadata.placement.rank()
            if shard_rank is None or not 0 <= shard_rank < world_size:
                raise RuntimeError("ShardedTensor has an invalid subgroup placement")
            shard_size = math.prod(shard_metadata.shard_sizes)
            shard_placements[shard_metadata] = (
                shard_rank,
                rank_sizes[shard_rank],
            )
            rank_sizes[shard_rank] += shard_size
            max_rank_size = max(max_rank_size, rank_sizes[shard_rank])
        if max_rank_size <= 0:
            raise RuntimeError("ShardedTensor restore sample is empty")

        local_data = torch.empty(
            max_rank_size,
            dtype=metadata.tensor_properties.dtype,
            device=value._get_preferred_device(),
        )
        with torch.no_grad():
            for shard in value.local_shards():
                flattened = shard.tensor.flatten()
                _, offset = shard_placements[shard.metadata]
                local_data[offset : offset + flattened.numel()].copy_(flattened)

        gathered = (
            [
                torch.empty(
                    max_rank_size,
                    dtype=metadata.tensor_properties.dtype,
                    device=gather_device,
                )
                for _ in range(world_size)
            ]
            if group_rank == 0
            else None
        )
        # ShardedTensor.gather() compares its subgroup rank with ``dst`` but
        # forwards that same value to dist.gather() as a global rank. Those
        # semantics cannot address HSDP shard subgroups whose leader is not
        # global rank 0, so perform the collective and reconstruction directly.
        group_leader = torch.distributed.get_global_rank(process_group, 0)
        torch.distributed.gather(
            local_data,
            gather_list=gathered,
            dst=group_leader,
            group=process_group,
        )
        if gathered is None:
            return None, "sharded_tensor_nonleader"
        output = torch.empty(
            tuple(metadata.size),
            dtype=metadata.tensor_properties.dtype,
            device=gather_device,
        )
        for shard_metadata in metadata.shards_metadata:
            shard_rank, offset = shard_placements[shard_metadata]
            shard_size = math.prod(shard_metadata.shard_sizes)
            shard_value = gathered[shard_rank][offset : offset + shard_size].view(
                shard_metadata.shard_sizes
            )
            target = output
            for dimension, shard_offset in enumerate(
                shard_metadata.shard_offsets
            ):
                target = target.narrow(
                    dimension,
                    shard_offset,
                    shard_metadata.shard_sizes[dimension],
                )
            target.copy_(shard_value)
        return output.detach().cpu(), "sharded_tensor_group_leader"
    return value, "replicated"


def verify_runtime_components(
    source_receipt: dict[str, Any],
    *,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any],
    rng_state: dict[str, Any],
    gather_device: torch.device,
    rank: int | None = None,
) -> dict[str, Any]:
    """Compare the restored in-memory states with the selected DCP values."""

    selected = source_receipt.get("selected")
    if not isinstance(selected, dict):
        raise RuntimeError("source DCP receipt has no selected fingerprints")
    containers = {
        "model": model_state,
        "optimizer": optimizer_state,
        "scheduler": [scheduler_state],
    }
    component_containers = {
        "model": "model",
        "optimizer": "optimizer",
        "optimizer_exp_avg": "optimizer",
        "optimizer_exp_avg_sq": "optimizer",
        "scheduler": "scheduler",
        "scheduler_step_count": "scheduler",
    }
    prefix_lengths = {"model": 2, "optimizer": 2, "scheduler": 2}
    result: dict[str, Any] = {}
    for component, container_name in component_containers.items():
        if component not in selected:
            continue
        record = selected[component]
        path = tuple(record["path"])[prefix_lengths[container_name] :]
        value = _lookup_path(containers[container_name], path)
        materialized, mode = _materialize_runtime_value(
            value, gather_device=gather_device
        )
        if materialized is None:
            result[component] = {"compared": False, "mode": mode}
            continue
        observed = fingerprint_value(materialized)
        if observed != record["sha256"]:
            raise RuntimeError(f"restored {component} fingerprint mismatch")
        result[component] = {
            "compared": True,
            "mode": mode,
            "sha256": observed,
        }

    selected_group_samples = selected.get("optimizer_group_samples")
    if not isinstance(selected_group_samples, dict) or not selected_group_samples:
        raise RuntimeError("source DCP receipt has no optimizer group samples")
    result["optimizer_group_samples"] = {}
    primary_names = {
        "model": "model",
        "step": "optimizer",
        "exp_avg": "optimizer_exp_avg",
        "exp_avg_sq": "optimizer_exp_avg_sq",
    }
    for index, sample in selected_group_samples.items():
        result["optimizer_group_samples"][index] = {}
        for name, record in sample.items():
            primary_name = primary_names[name]
            if index == "0" and record["sha256"] == selected[primary_name]["sha256"]:
                result["optimizer_group_samples"][index][name] = result[
                    primary_name
                ]
                continue
            container_name = "model" if name == "model" else "optimizer"
            path = tuple(record["path"])[prefix_lengths[container_name] :]
            value = _lookup_path(containers[container_name], path)
            materialized, mode = _materialize_runtime_value(
                value, gather_device=gather_device
            )
            if materialized is None:
                result["optimizer_group_samples"][index][name] = {
                    "compared": False,
                    "mode": mode,
                }
                continue
            observed = fingerprint_value(materialized)
            if observed != record["sha256"]:
                raise RuntimeError(
                    f"restored optimizer group {index} {name} fingerprint mismatch"
                )
            result["optimizer_group_samples"][index][name] = {
                "compared": True,
                "mode": mode,
                "sha256": observed,
            }

    selected_group_lrs = selected.get("optimizer_group_lrs", {})
    if not isinstance(selected_group_lrs, dict) or not selected_group_lrs:
        raise RuntimeError("source DCP receipt has no optimizer group LR fingerprints")
    result["optimizer_group_lrs"] = {}
    for index, record in selected_group_lrs.items():
        path = tuple(record["path"])[2:]
        value = _lookup_path(optimizer_state, path)
        observed = fingerprint_value(value)
        if observed != record["sha256"]:
            raise RuntimeError(
                f"restored optimizer group {index} LR fingerprint mismatch"
            )
        result["optimizer_group_lrs"][index] = {
            "compared": True,
            "mode": "replicated",
            "sha256": observed,
            "scalar": value,
        }

    rng_restore_semantics = source_receipt.get("rng_restore_semantics")
    if rng_restore_semantics == "canonical_legacy":
        selected_rng = selected["rng"]
    elif rng_restore_semantics == "rank_local":
        if rank is None:
            raise RuntimeError("rank-local RNG verification requires an actor rank")
        selected_rng = selected["rng_by_rank"][str(rank)]
    else:
        raise RuntimeError("source DCP receipt has unknown RNG restore semantics")

    result["rng"] = {}
    for name, record in selected_rng.items():
        path = tuple(record["path"])[2:]
        if rng_restore_semantics == "rank_local":
            path = path[1:]
        value = _lookup_path(rng_state, path)
        observed = fingerprint_value(value)
        if observed != record["sha256"]:
            raise RuntimeError(f"restored RNG fingerprint mismatch for {name}")
        result["rng"][name] = {
            "compared": True,
            "sha256": observed,
        }
    result["rng_restore_semantics"] = rng_restore_semantics
    return result


def validate_spatial_resume_source_receipt(
    source_receipt: dict[str, Any],
    *,
    expected_step: int,
    expected_actor_lr: float,
    expected_critic_lr: float,
) -> dict[str, Any]:
    """Validate the immutable step/LR contract before a production restore."""

    if isinstance(expected_step, bool) or not isinstance(expected_step, int):
        raise TypeError("resume-state expected_step must be an integer")
    if expected_step <= 0:
        raise ValueError("resume-state expected_step must be positive")
    actor_root = Path(str(source_receipt.get("actor_root", "")))
    if actor_root.name != "actor" or actor_root.parent.name != f"global_step_{expected_step}":
        raise RuntimeError("resume-state checkpoint path does not match expected step")
    if source_receipt.get("schema_version") != 2:
        raise RuntimeError("resume-state source receipt schema mismatch")
    if source_receipt.get("shard_count") != 32:
        raise RuntimeError("spatial resume-state gate requires exactly 32 DCP shards")
    if source_receipt.get("sampled_optimizer_groups") != [0, 1]:
        raise RuntimeError(
            "resume-state Adam samples were not selected from groups 0 and 1"
        )

    selected = source_receipt.get("selected")
    if not isinstance(selected, dict):
        raise RuntimeError("resume-state source receipt has no sampled values")
    required = {
        "model",
        "optimizer",
        "optimizer_exp_avg",
        "optimizer_exp_avg_sq",
        "optimizer_group_samples",
        "scheduler",
        "scheduler_step_count",
        "optimizer_group_lrs",
    }
    missing = sorted(required - set(selected))
    if missing:
        raise RuntimeError(f"resume-state source receipt is incomplete: {missing}")

    group_samples = selected["optimizer_group_samples"]
    if not isinstance(group_samples, dict) or set(group_samples) != {"0", "1"}:
        raise RuntimeError("resume-state receipt lacks both optimizer group samples")
    optimizer_steps = {}
    for index, sample in group_samples.items():
        if not isinstance(sample, dict) or set(sample) != {
            "model",
            "step",
            "exp_avg",
            "exp_avg_sq",
        }:
            raise RuntimeError(
                f"resume-state optimizer group {index} sample is incomplete"
            )
        optimizer_step = sample["step"].get("scalar")
        if (
            isinstance(optimizer_step, bool)
            or not isinstance(optimizer_step, (int, float))
            or not math.isfinite(float(optimizer_step))
            or float(optimizer_step) <= 0
        ):
            raise RuntimeError(
                f"resume-state optimizer group {index} step is invalid"
            )
        optimizer_steps[index] = float(optimizer_step)
        if sample["model"].get("finite") is not True:
            raise RuntimeError(
                f"resume-state optimizer group {index} model sample is nonfinite"
            )
        for name in ("exp_avg", "exp_avg_sq"):
            record = sample[name]
            if record.get("finite") is not True:
                raise RuntimeError(
                    f"resume-state optimizer group {index} {name} is nonfinite"
                )
            if int(record.get("nonzero_count", 0)) <= 0:
                raise RuntimeError(
                    f"resume-state optimizer group {index} {name} is reset or empty"
                )

    if selected["scheduler"].get("scalar") != expected_step:
        raise RuntimeError("resume-state scheduler last_epoch mismatch")
    if selected["scheduler_step_count"].get("scalar") != expected_step + 1:
        raise RuntimeError("resume-state scheduler _step_count mismatch")

    group_lrs = selected["optimizer_group_lrs"]
    if not isinstance(group_lrs, dict) or set(group_lrs) != {"0", "1"}:
        raise RuntimeError("resume-state gate requires actor and critic optimizer groups")
    observed_lrs = {
        "actor": group_lrs["0"].get("scalar"),
        "critic": group_lrs["1"].get("scalar"),
    }
    expected_lrs = {
        "actor": expected_actor_lr,
        "critic": expected_critic_lr,
    }
    for name in ("actor", "critic"):
        observed = observed_lrs[name]
        expected = expected_lrs[name]
        if (
            isinstance(observed, bool)
            or not isinstance(observed, (int, float))
            or not math.isfinite(float(observed))
            or float(observed) != float(expected)
        ):
            raise RuntimeError(f"resume-state {name} optimizer LR mismatch")

    return {
        "expected_step": expected_step,
        "optimizer_steps": optimizer_steps,
        "scheduler_last_epoch": expected_step,
        "scheduler_step_count": expected_step + 1,
        "actor_lr": float(expected_actor_lr),
        "critic_lr": float(expected_critic_lr),
        "optimizer_reset": False,
    }


def validate_actor_restore_reports(
    reports: list[dict[str, Any]], source_receipt: dict[str, Any]
) -> dict[str, Any]:
    """Validate exact 32-rank, four-replica HSDP restore evidence."""

    if len(reports) != 32:
        raise RuntimeError(
            f"restore probe expected 32 actor reports, got {len(reports)}"
        )
    ordered = sorted(reports, key=lambda report: int(report["rank"]))
    if [int(report["rank"]) for report in ordered] != list(range(32)):
        raise RuntimeError("restore probe actor rank set is incomplete")
    expected_nodes = dict.fromkeys(range(4), 8)
    node_counts = {
        rank: sum(int(report["cluster_node_rank"]) == rank for report in ordered)
        for rank in range(4)
    }
    if node_counts != expected_nodes or any(
        int(report["cluster_node_rank"]) not in expected_nodes for report in ordered
    ):
        raise RuntimeError(f"restore probe actor node geometry mismatch: {node_counts}")
    for node_rank in expected_nodes:
        local_ranks = sorted(
            int(report["node_local_rank"])
            for report in ordered
            if int(report["cluster_node_rank"]) == node_rank
        )
        if local_ranks != list(range(8)):
            raise RuntimeError(
                f"restore probe node {node_rank} local-rank mismatch: {local_ranks}"
            )
    for report in ordered:
        if report.get("world_size") != 32:
            raise RuntimeError("restore probe actor world size mismatch")
        if report.get("mesh_shape") != [4, 8] or report.get("mesh_names") != [
            "ddp",
            "fsdp",
        ]:
            raise RuntimeError("restore probe HSDP mesh mismatch")
        if (
            report.get("size_inventory_sha256")
            != source_receipt["size_inventory_sha256"]
        ):
            raise RuntimeError("restore probe actor used a different DCP inventory")
        if report["components"].get("rng_restore_semantics") != source_receipt.get(
            "rng_restore_semantics"
        ):
            raise RuntimeError("restore probe RNG semantics mismatch")
        if set(report["components"]["rng"]) != set(_REQUIRED_RNG_NAMES):
            raise RuntimeError("restore probe RNG receipt is incomplete")
        if any(
            not item.get("compared", False)
            for item in report["components"]["rng"].values()
        ):
            raise RuntimeError("restore probe RNG comparison is incomplete")

    sampled_components = (
        "model",
        "optimizer",
        "optimizer_exp_avg",
        "optimizer_exp_avg_sq",
        "scheduler",
        "scheduler_step_count",
    )
    for component in sampled_components:
        if component not in source_receipt.get("selected", {}):
            continue
        compared = [
            report for report in ordered if report["components"][component]["compared"]
        ]
        if not compared:
            raise RuntimeError(f"restore probe did not compare {component} state")
        replicated = component in {"scheduler", "scheduler_step_count"}
        if replicated and len(compared) != 32:
            raise RuntimeError(
                f"restore probe {component} comparison is incomplete"
            )
        if not replicated and len(compared) < 4:
            raise RuntimeError(
                f"restore probe lacks one {component} comparison per HSDP replica"
            )
        if not replicated and {
            int(report["cluster_node_rank"]) for report in compared
        } != set(expected_nodes):
            raise RuntimeError(
                f"restore probe lacks one {component} comparison on each actor node"
            )
    source_group_samples = source_receipt.get("selected", {}).get(
        "optimizer_group_samples"
    )
    if source_group_samples is not None:
        if not isinstance(source_group_samples, dict) or not source_group_samples:
            raise RuntimeError("restore probe source optimizer groups are malformed")
        for index, sample in source_group_samples.items():
            for component in sample:
                compared = [
                    report
                    for report in ordered
                    if report["components"]["optimizer_group_samples"][index][
                        component
                    ]["compared"]
                ]
                if len(compared) < 4:
                    raise RuntimeError(
                        "restore probe lacks one optimizer group "
                        f"{index} {component} comparison per HSDP replica"
                    )
                if {
                    int(report["cluster_node_rank"]) for report in compared
                } != set(expected_nodes):
                    raise RuntimeError(
                        "restore probe lacks one optimizer group "
                        f"{index} {component} comparison on each actor node"
                    )
    source_group_lrs = source_receipt.get("selected", {}).get(
        "optimizer_group_lrs"
    )
    if source_group_lrs is not None:
        for report in ordered:
            group_lrs = report["components"].get("optimizer_group_lrs")
            if not isinstance(group_lrs, dict) or set(group_lrs) != set(
                source_group_lrs
            ):
                raise RuntimeError(
                    "restore probe optimizer group LR receipt is incomplete"
                )
            if any(not item.get("compared", False) for item in group_lrs.values()):
                raise RuntimeError(
                    "restore probe optimizer group LR comparison is incomplete"
                )

    return {
        "schema_version": 2,
        "status": "sampled_restore_verified",
        "actor_world_size": 32,
        "hsdp_mesh": {"ddp": 4, "fsdp": 8},
        "actor_nodes": node_counts,
        "source": source_receipt,
        "ranks": ordered,
        "rng_restore_semantics": source_receipt.get("rng_restore_semantics"),
        "state_validation": "sampled_fingerprints",
        "optimizer_validation": (
            "sampled_both_groups_model_step_exp_avg_exp_avg_sq_and_lr_fingerprints"
        ),
        "rng_validation": (
            "canonical_legacy_fingerprint_not_rank_local"
            if source_receipt.get("rng_restore_semantics") == "canonical_legacy"
            else "rank_local_fingerprints"
        ),
    }


def validate_spatial_resume_reports(
    reports: list[dict[str, Any]],
    source_receipt: dict[str, Any],
    *,
    expected_step: int,
    expected_actor_lr: float,
    expected_critic_lr: float,
) -> dict[str, Any]:
    """Validate production restore receipts before startup evaluation."""

    contract = validate_spatial_resume_source_receipt(
        source_receipt,
        expected_step=expected_step,
        expected_actor_lr=expected_actor_lr,
        expected_critic_lr=expected_critic_lr,
    )
    if any(report.get("optimizer_reset") is not False for report in reports):
        raise RuntimeError("production resume-state report permits optimizer reset")
    result = validate_actor_restore_reports(reports, source_receipt)
    result.update(
        {
            "status": "production_resume_state_verified",
            "contract": contract,
            "gate_position": "after_restore_before_startup_eval",
        }
    )
    return result


def write_json_exclusive(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path)
    if not output.is_absolute():
        raise ValueError("restore report path must be absolute")
    if not output.parent.is_dir():
        raise FileNotFoundError(
            f"restore report parent does not exist: {output.parent}"
        )
    serialized = json.dumps(payload, indent=2, sort_keys=True) + os.linesep
    with output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
