# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from rlinf.hybrid_engines.fsdp.strategy.base import _make_fsspec_reader
from rlinf.utils.checkpoint_storage import (
    finalize_s3_eval_weights,
    join_checkpoint_path,
    read_s3_json,
    require_empty_s3_checkpoint_prefix,
    validate_s3_checkpoint,
    validate_s3_eval_weights,
)
from rlinf.utils.s3_transfer import (
    S3_DOWNLOAD_CONCURRENCY,
    S3_UPLOAD_CONCURRENCY,
    download_s3_file_ranged,
    make_s3_client,
    upload_s3_file_multipart,
)

_MODEL_STATE_KEY = "fsdp_checkpoint.model"
_DCP_MANIFEST_NAME = "CHECKPOINT_MANIFEST.json"
_EVAL_WEIGHTS_FILE_NAME = "full_weights.safetensors"
_LEGACY_MODEL_FILE_NAME = "model.safetensors"
_LOGGER = logging.getLogger(__name__)


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as stream:
        raw_header_size = stream.read(8)
        if len(raw_header_size) != 8:
            raise ValueError(f"invalid safetensors header: {path}")
        header_size = int.from_bytes(raw_header_size, "little")
        if header_size <= 0 or header_size > 128 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header size: {path}")
        header = json.loads(stream.read(header_size))
    if not isinstance(header, dict):
        raise TypeError(f"invalid safetensors header object: {path}")
    return header_size, header


def _rewrite_safetensors_format_metadata(
    path: Path,
    *,
    expected_metadata: dict[str, str],
    target_format: str,
) -> None:
    header_size, header = _read_safetensors_header(path)
    metadata = header.get("__metadata__")
    if metadata != expected_metadata:
        raise RuntimeError(f"safetensors metadata mismatch before rewrite: {path}")
    metadata["format"] = target_format
    encoded = json.dumps(header, separators=(",", ":")).encode()
    if len(encoded) > header_size:
        raise RuntimeError("rewritten safetensors header no longer fits in place")
    with path.open("r+b") as stream:
        stream.seek(8)
        stream.write(encoded)
        stream.write(b" " * (header_size - len(encoded)))
        stream.flush()
        os.fsync(stream.fileno())


def _load_model_state_from_reader(storage_reader) -> dict[str, torch.Tensor]:
    from torch.distributed.checkpoint.default_planner import (
        _EmptyStateDictLoadPlanner,
    )
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

    state: dict[str, Any] = {}
    _load_state_dict(
        state,
        storage_reader=storage_reader,
        planner=_EmptyStateDictLoadPlanner(keys={_MODEL_STATE_KEY}),
        no_dist=True,
    )
    checkpoint = state.get("fsdp_checkpoint")
    if not isinstance(checkpoint, dict) or set(checkpoint) != {"model"}:
        raise RuntimeError("DCP model-only load returned an unexpected state tree")
    model = checkpoint["model"]
    if not isinstance(model, dict) or not model:
        raise RuntimeError("DCP model-only load returned an empty model state")
    if any(not isinstance(key, str) for key in model):
        raise RuntimeError("DCP model state contains a non-string key")
    if any(not isinstance(value, torch.Tensor) for value in model.values()):
        raise RuntimeError("DCP model state contains a non-tensor value")
    return model


def _resolve_staging_root(staging_root: str | Path | None) -> Path:
    staging_root_value = staging_root or os.environ.get(
        "RLINF_EVAL_WEIGHTS_STAGING_ROOT"
    )
    if not staging_root_value:
        raise RuntimeError("RLINF_EVAL_WEIGHTS_STAGING_ROOT is required")
    resolved = Path(staging_root_value).resolve(strict=True)
    if not resolved.is_dir() or not resolved.is_relative_to("/tmp"):
        raise RuntimeError("eval-weight staging root must be an existing /tmp directory")
    return resolved


def _prefetch_s3_dcp(
    source_dcp_uri: str,
    *,
    staging_root: Path,
) -> tuple[tempfile.TemporaryDirectory[str], Path]:
    manifest = read_s3_json(
        join_checkpoint_path(source_dcp_uri, _DCP_MANIFEST_NAME)
    )
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("sealed S3 DCP manifest has an invalid file inventory")
    dcp_records = {
        name: record
        for name, record in files.items()
        if name == "actor/dcp_checkpoint/.metadata"
        or (
            name.startswith("actor/dcp_checkpoint/__")
            and name.endswith(".distcp")
        )
    }
    if "actor/dcp_checkpoint/.metadata" not in dcp_records or len(dcp_records) < 2:
        raise RuntimeError("sealed S3 DCP manifest is missing DCP objects")
    total_size_bytes = 0
    for name, record in dcp_records.items():
        if (
            not isinstance(record, dict)
            or type(record.get("size_bytes")) is not int
            or record["size_bytes"] <= 0
            or not isinstance(record.get("etag"), str)
            or not record["etag"].strip('"')
        ):
            raise RuntimeError(f"sealed S3 DCP object identity is invalid: {name}")
        total_size_bytes += record["size_bytes"]

    headroom = max(1024**3, total_size_bytes // 10)
    if shutil.disk_usage(staging_root).free < total_size_bytes + headroom:
        raise RuntimeError("insufficient node-local /tmp space for DCP prefetch")

    temporary_dir = tempfile.TemporaryDirectory(
        prefix="rlinf-dcp-prefetch-",
        dir=staging_root,
    )
    dcp_root = Path(temporary_dir.name) / "dcp_checkpoint"
    dcp_root.mkdir()
    client = make_s3_client(concurrency=S3_DOWNLOAD_CONCURRENCY)
    downloaded_bytes = 0
    started = time.monotonic()
    try:
        for name, record in sorted(dcp_records.items()):
            local_path = dcp_root / Path(name).name
            descriptor = os.open(
                local_path,
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            try:
                download_s3_file_ranged(
                    join_checkpoint_path(source_dcp_uri, *Path(name).parts),
                    descriptor,
                    expected_size_bytes=record["size_bytes"],
                    # PDX LIST and HEAD ETags differ for encrypted multipart objects.
                    expected_etag=None,
                    concurrency=S3_DOWNLOAD_CONCURRENCY,
                    client=client,
                )
            finally:
                os.close(descriptor)
            downloaded_bytes += record["size_bytes"]
            _LOGGER.info(
                "DCP prefetch progress: %.1f/%.1f GiB",
                downloaded_bytes / 1024**3,
                total_size_bytes / 1024**3,
            )
    except BaseException:
        temporary_dir.cleanup()
        raise
    _LOGGER.info(
        "DCP prefetch complete: %.1f GiB in %.1f seconds",
        total_size_bytes / 1024**3,
        time.monotonic() - started,
    )
    return temporary_dir, dcp_root


def load_model_state_from_s3_dcp(
    source_dcp_uri: str,
    *,
    staging_root: str | Path | None = None,
) -> dict[str, torch.Tensor]:
    if staging_root is not None:
        from torch.distributed.checkpoint import FileSystemReader

        temporary_dir, dcp_root = _prefetch_s3_dcp(
            source_dcp_uri,
            staging_root=_resolve_staging_root(staging_root),
        )
        try:
            return _load_model_state_from_reader(FileSystemReader(dcp_root))
        finally:
            temporary_dir.cleanup()
    dcp_uri = join_checkpoint_path(source_dcp_uri, "actor", "dcp_checkpoint")
    reader = _make_fsspec_reader(dcp_uri)
    return _load_model_state_from_reader(reader)


def _bf16_inference_state(
    model_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    exported: dict[str, torch.Tensor] = {}
    for key, value in model_state.items():
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=torch.bfloat16)
        exported[key] = tensor.contiguous()
    return exported


def _merge_groot_n2_base_weights(
    model_state: dict[str, torch.Tensor],
    *,
    base_model_path: str | Path | None,
    expected_export_key_count: int | None,
) -> dict[str, torch.Tensor]:
    if (
        expected_export_key_count is None
        or len(model_state) == expected_export_key_count
    ):
        return model_state
    if base_model_path is None:
        raise RuntimeError(
            "groot_n2 export is missing frozen weights and base_model_path "
            "is not configured"
        )

    base_root = Path(base_model_path).resolve(strict=True)
    if not base_root.is_dir():
        raise ValueError("groot_n2 base model path must be a directory")
    index_path = base_root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(
            f"groot_n2 base model index is missing: {index_path}"
        )
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (
        not isinstance(weight_map, dict)
        or not weight_map
        or any(
            not isinstance(key, str) or not isinstance(shard, str)
            for key, shard in weight_map.items()
        )
    ):
        raise RuntimeError("groot_n2 base model index has an invalid weight_map")
    if len(weight_map) != expected_export_key_count:
        raise RuntimeError(
            "groot_n2 base model key-count mismatch: "
            f"{len(weight_map)} != {expected_export_key_count}"
        )

    unexpected = sorted(set(model_state) - set(weight_map))
    if unexpected:
        raise RuntimeError(
            f"trained GrootN2 state contains keys absent from base model: {unexpected}"
        )

    from safetensors import safe_open

    keys_by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        keys_by_shard.setdefault(shard, []).append(key)
    for shard_name, shard_keys in sorted(keys_by_shard.items()):
        shard_path = (base_root / shard_name).resolve(strict=True)
        if not shard_path.is_file() or not shard_path.is_relative_to(base_root):
            raise RuntimeError(
                f"invalid GrootN2 base model shard path: {shard_name}"
            )
        with safe_open(shard_path, framework="pt", device="cpu") as handle:
            observed_keys = set(handle.keys())
            missing_from_shard = sorted(set(shard_keys) - observed_keys)
            if missing_from_shard:
                raise RuntimeError(
                    f"GrootN2 base model shard is missing keys: {missing_from_shard}"
                )
            for key in shard_keys:
                if key in model_state:
                    if tuple(model_state[key].shape) != tuple(
                        handle.get_slice(key).get_shape()
                    ):
                        raise RuntimeError(
                            f"trained GrootN2 tensor shape mismatch: {key}"
                        )
                    continue
                model_state[key] = handle.get_tensor(key)

    if set(model_state) != set(weight_map):
        raise RuntimeError("merged GrootN2 state does not match the base model index")
    return model_state


def _wait_for_complete_dcp(
    source_dcp_uri: str,
    *,
    expected_dcp_shards: int,
    timeout_seconds: float,
    poll_seconds: float,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            return validate_s3_checkpoint(
                source_dcp_uri,
                expected_dcp_shards=expected_dcp_shards,
            )
        except RuntimeError as error:
            if "not sealed by manifest and COMPLETE.json" not in str(error):
                raise
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"timed out waiting for sealed S3 DCP: {source_dcp_uri}"
                ) from error
            time.sleep(poll_seconds)


def export_s3_dcp_eval_weights(
    *,
    source_dcp_uri: str,
    output_uri: str | None,
    global_step: int,
    expected_dcp_shards: int,
    expected_key_count: int,
    weight_source: str,
    export_contract: str = "rlinf",
    expected_export_key_count: int | None = None,
    source_world_size: int | None = None,
    wait_timeout_seconds: float = 3600.0,
    wait_poll_seconds: float = 2.0,
    staging_root: str | Path | None = None,
    code_provenance_uri: str | None = None,
    upload_concurrency: int = S3_UPLOAD_CONCURRENCY,
    legacy_model_output_uri: str | None = None,
    base_model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build one eval-only safetensors file without a live training process group."""

    if isinstance(global_step, bool) or not isinstance(global_step, int):
        raise TypeError("global_step must be an integer")
    if global_step < 0:
        raise ValueError("global_step must be nonnegative")
    if expected_dcp_shards <= 0:
        raise ValueError("expected_dcp_shards must be positive")
    if expected_key_count <= 0:
        raise ValueError("expected_key_count must be positive")
    if export_contract not in {"rlinf", "groot_n2"}:
        raise ValueError("eval-weight export contract must be rlinf or groot_n2")
    if output_uri is None and legacy_model_output_uri is None:
        raise ValueError("an eval-weight or legacy model output URI is required")
    if legacy_model_output_uri is not None and export_contract != "groot_n2":
        raise ValueError("legacy model export requires export_contract=groot_n2")
    if export_contract == "rlinf" and weight_source != "raw_actor":
        raise ValueError("only raw_actor eval-weight export is implemented")
    if export_contract == "groot_n2" and weight_source != "raw_model":
        raise ValueError("groot_n2 eval-weight export requires raw_model")
    if (
        expected_export_key_count is not None
        and expected_export_key_count <= 0
    ):
        raise ValueError("expected_export_key_count must be positive")
    if source_world_size is not None and source_world_size <= 0:
        raise ValueError("source_world_size must be positive")
    if wait_timeout_seconds <= 0 or wait_poll_seconds <= 0:
        raise ValueError("DCP wait intervals must be positive")
    if type(upload_concurrency) is not int or upload_concurrency <= 0:
        raise ValueError("eval-weight upload concurrency must be positive")
    if output_uri is not None:
        require_empty_s3_checkpoint_prefix(output_uri)
    resolved_staging_root = _resolve_staging_root(staging_root)
    dcp_receipt = _wait_for_complete_dcp(
        source_dcp_uri,
        expected_dcp_shards=expected_dcp_shards,
        timeout_seconds=wait_timeout_seconds,
        poll_seconds=wait_poll_seconds,
    )
    if dcp_receipt["global_step"] != global_step:
        raise RuntimeError("DCP global step does not match eval export request")
    if code_provenance_uri is not None:
        source_provenance = dcp_receipt.get("code_provenance")
        if (
            not isinstance(source_provenance, dict)
            or source_provenance.get("provenance_uri") != code_provenance_uri
        ):
            raise RuntimeError(
                "DCP code provenance does not match eval export request"
            )

    model_state = load_model_state_from_s3_dcp(
        source_dcp_uri,
        staging_root=resolved_staging_root,
    )
    if len(model_state) != expected_key_count:
        raise RuntimeError(
            "DCP model key-count mismatch: "
            f"{len(model_state)} != {expected_key_count}"
        )
    if export_contract == "groot_n2":
        model_state = {
            key: value
            for key, value in model_state.items()
            if not key.startswith("rl_head.")
        }
        if not model_state:
            raise RuntimeError("groot_n2 eval export has no model weights")
        model_state = _merge_groot_n2_base_weights(
            model_state,
            base_model_path=base_model_path,
            expected_export_key_count=expected_export_key_count,
        )
    export_key_count = (
        expected_key_count
        if export_contract == "rlinf"
        else len(model_state)
    )
    if (
        expected_export_key_count is not None
        and export_key_count != expected_export_key_count
    ):
        raise RuntimeError(
            "safetensors export key-count mismatch: "
            f"{export_key_count} != {expected_export_key_count}"
        )
    export_state = _bf16_inference_state(model_state)
    del model_state

    from safetensors import safe_open
    from safetensors.torch import save_file

    if export_contract == "groot_n2":
        metadata = {
            "format": "groot_eval_weights",
            "global_step": str(global_step),
            "model_state_key": "n2_checkpoint.model",
            "source_dcp_uri": source_dcp_uri,
            "weight_source": weight_source,
        }
    else:
        metadata = {
            "format": "rlinf_eval_weights",
            "global_step": str(global_step),
            "source_dcp_uri": source_dcp_uri,
            "weight_source": weight_source,
        }
    with tempfile.TemporaryDirectory(
        prefix=f"rlinf-eval-weights-{global_step:08d}-",
        dir=resolved_staging_root,
    ) as temporary_dir:
        local_path = Path(temporary_dir) / _EVAL_WEIGHTS_FILE_NAME
        partial_path = local_path.with_name(
            f".{local_path.name}.{os.getpid()}.partial"
        )
        save_file(export_state, partial_path, metadata=metadata)
        del export_state
        with partial_path.open("r+b") as stream:
            os.fsync(stream.fileno())
        os.replace(partial_path, local_path)
        directory_descriptor = os.open(temporary_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)

        with safe_open(local_path, framework="pt", device="cpu") as handle:
            export_state_keys = list(handle.keys())
            if len(export_state_keys) != export_key_count:
                raise RuntimeError("safetensors export key-count mismatch")
            if handle.metadata() != metadata:
                raise RuntimeError("safetensors export metadata mismatch")
            for key in export_state_keys:
                tensor = handle.get_tensor(key)
                if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                    raise RuntimeError(
                        f"safetensors floating tensor is not BF16: {key}"
                    )

        expected_size_bytes = local_path.stat().st_size
        upload_receipt = None
        if output_uri is not None:
            destination = join_checkpoint_path(output_uri, _EVAL_WEIGHTS_FILE_NAME)
            upload_receipt = upload_s3_file_multipart(
                local_path,
                destination,
                concurrency=upload_concurrency,
                verify_readback=True,
            )
        legacy_upload_receipt = None
        if legacy_model_output_uri is not None:
            legacy_metadata = dict(metadata)
            legacy_metadata["format"] = "pt"
            _rewrite_safetensors_format_metadata(
                local_path,
                expected_metadata=metadata,
                target_format="pt",
            )
            with safe_open(local_path, framework="pt", device="cpu") as handle:
                if handle.metadata() != legacy_metadata:
                    raise RuntimeError("legacy safetensors metadata mismatch")
                if len(handle.keys()) != export_key_count:
                    raise RuntimeError("legacy safetensors key-count mismatch")
            legacy_upload_receipt = upload_s3_file_multipart(
                local_path,
                legacy_model_output_uri,
                concurrency=upload_concurrency,
                verify_readback=True,
            )

    if output_uri is not None:
        if upload_receipt is None:
            raise RuntimeError("eval-weight upload receipt is missing")
        finalize_s3_eval_weights(
            output_uri,
            global_step=global_step,
            expected_key_count=export_key_count,
            expected_size_bytes=expected_size_bytes,
            source_dcp_uri=source_dcp_uri,
            weight_source=weight_source,
            code_provenance_uri=code_provenance_uri,
            expected_etag=upload_receipt["etag"],
            contract=export_contract,
            source_world_size=source_world_size or expected_dcp_shards,
        )
        receipt = validate_s3_eval_weights(
            output_uri,
            expected_global_step=global_step,
            expected_key_count=export_key_count,
            expected_weight_source=weight_source,
            contract=export_contract,
        )
        if receipt.get("etag") != upload_receipt["etag"]:
            raise RuntimeError("sealed eval-weight ETag changed after multipart upload")
        result = {**receipt, "upload": upload_receipt}
    else:
        result = {
            "eval_weights_uri": None,
            "global_step": global_step,
            "key_count": export_key_count,
            "source_dcp_uri": source_dcp_uri,
            "source_world_size": source_world_size or expected_dcp_shards,
            "weight_source": weight_source,
        }
    if legacy_upload_receipt is not None:
        result["legacy_model"] = {
            **legacy_upload_receipt,
            "model_uri": legacy_model_output_uri,
            "size_bytes": expected_size_bytes,
            "key_count": export_key_count,
        }
    return result
