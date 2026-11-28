# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Seal native Cosmos3 DCP checkpoints and export BF16 evaluation weights."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import torch

from rlinf.utils.checkpoint_storage import (
    join_checkpoint_path,
    read_s3_json,
    require_empty_s3_checkpoint_prefix,
    validate_s3_checkpoint_uri,
    validate_s3_code_provenance,
    write_s3_json_exclusive,
)
from rlinf.utils.s3_transfer import (
    make_s3_client,
    upload_s3_file_multipart,
)

_COMPONENTS = ("model", "optim", "scheduler", "trainer")
_DIGEST = frozenset("0123456789abcdef")


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _require_digest(value: str, field: str) -> str:
    if len(value) != 64 or any(character not in _DIGEST for character in value):
        raise ValueError(f"{field} must be a lowercase SHA-256")
    return value


def _s3_filesystem(uri: str):
    from fsspec.core import url_to_fs

    from rlinf.utils.s3_transfer import S3_ENDPOINT_URL

    return url_to_fs(
        validate_s3_checkpoint_uri(uri),
        endpoint_url=S3_ENDPOINT_URL,
        skip_instance_cache=True,
    )


def _read_bytes(uri: str) -> bytes:
    filesystem, path = _s3_filesystem(uri)
    return filesystem.cat_file(path)


def _inventory(uri: str) -> dict[str, dict[str, Any]]:
    filesystem, path = _s3_filesystem(uri)
    records = filesystem.find(path, detail=True)
    prefix = path.rstrip("/") + "/"
    inventory: dict[str, dict[str, Any]] = {}
    for name, record in records.items():
        if not name.startswith(prefix):
            raise RuntimeError("Cosmos3 S3 inventory escaped its prefix")
        relative = name[len(prefix) :]
        if not relative or relative in inventory:
            raise RuntimeError("Cosmos3 S3 inventory contains an invalid key")
        etag = record.get("ETag", record.get("etag"))
        if isinstance(etag, str):
            etag = etag.strip('"')
        size = record.get("size", record.get("Size"))
        if not isinstance(etag, str) or not etag:
            raise RuntimeError(f"Cosmos3 S3 object has no ETag: {relative}")
        if type(size) is not int or size < 0:
            raise RuntimeError(f"Cosmos3 S3 object has invalid size: {relative}")
        inventory[relative] = {"etag": etag, "size": size}
    return dict(sorted(inventory.items()))


def _component_record(
    component_uri: str,
    *,
    component_name: str,
    credential_path: str,
    expected_shards: int,
) -> dict[str, Any]:
    from cosmos_framework.checkpoint.s3_filesystem import S3StorageReader

    reader = S3StorageReader(credential_path=credential_path, path=component_uri)
    metadata = reader.read_metadata()
    state_names = sorted(metadata.state_dict_metadata)
    if component_name == "model":
        net_names = {
            name.removeprefix("net.")
            for name in state_names
            if name.startswith("net.")
        }
        ema_names = {
            name.removeprefix("net_ema.")
            for name in state_names
            if name.startswith("net_ema.")
        }
        if not net_names or net_names != ema_names:
            raise RuntimeError("Cosmos3 DCP net and net_ema inventories differ")
    storage_data = metadata.storage_data or {}
    referenced_shards = {
        str(storage.relative_path)
        for storage in storage_data.values()
        if getattr(storage, "relative_path", None)
    }
    inventory = _inventory(component_uri)
    expected_names = {
        ".metadata",
        *(f"__{rank}_0.distcp" for rank in range(expected_shards)),
    }
    if set(inventory) != expected_names:
        raise RuntimeError(
            f"Cosmos3 {component_uri} DCP inventory mismatch: "
            f"{sorted(inventory)}"
        )
    entries = [
        {"etag": record["etag"], "path": name, "size": record["size"]}
        for name, record in inventory.items()
    ]
    metadata_bytes = inventory[".metadata"]["size"]
    record = {
        "declared_state_entries": len(state_names),
        "declared_state_names_sha256": hashlib.sha256(
            "\n".join(state_names).encode("utf-8")
        ).hexdigest(),
        "inventory": entries,
        "metadata_bytes": metadata_bytes,
        "referenced_shard_count": len(referenced_shards),
        "shard_bytes": sum(
            record["size"]
            for name, record in inventory.items()
            if name.endswith(".distcp")
        ),
        "shard_count": expected_shards,
        "storage_extent_count": len(storage_data),
    }
    if component_name == "trainer":
        from torch.distributed.checkpoint.default_planner import (
            _EmptyStateDictLoadPlanner,
        )
        from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

        trainer_state: dict[str, Any] = {}
        _load_state_dict(
            trainer_state,
            storage_reader=reader,
            planner=_EmptyStateDictLoadPlanner(keys={"iteration"}),
            no_dist=True,
        )
        iteration = trainer_state.get("iteration")
        if type(iteration) is not int:
            raise RuntimeError("Cosmos3 trainer DCP has no integer iteration")
        record["trainer_iteration"] = iteration
    return record


def finalize_cosmos3_s3_dcp(
    dcp_uri: str,
    *,
    global_step: int,
    expected_shards: int,
    expected_model_state_entries: int,
    credential_path: str,
    code_provenance_uri: str,
    source_checkpoint_identity: dict[str, Any],
) -> dict[str, Any]:
    """Commit one native Cosmos3 DCP manifest and completion marker."""

    root = validate_s3_checkpoint_uri(dcp_uri)
    if global_step <= 0:
        raise ValueError("Cosmos3 SFT global_step must be positive")
    if expected_shards <= 0:
        raise ValueError("expected_shards must be positive")
    provenance = validate_s3_code_provenance(code_provenance_uri)
    components = {
        name: _component_record(
            join_checkpoint_path(root, name),
            component_name=name,
            credential_path=credential_path,
            expected_shards=expected_shards,
        )
        for name in _COMPONENTS
    }
    if components["model"]["declared_state_entries"] != expected_model_state_entries:
        raise RuntimeError(
            "Cosmos3 model DCP state-entry mismatch: "
            f"{components['model']['declared_state_entries']} != "
            f"{expected_model_state_entries}"
        )
    if components["trainer"].get("trainer_iteration") != global_step:
        raise RuntimeError("Cosmos3 trainer iteration does not match final step")
    expected_objects = {
        f"{component}/{entry['path']}"
        for component, record in components.items()
        for entry in record["inventory"]
    }
    if set(_inventory(root)) != expected_objects:
        raise RuntimeError("Cosmos3 DCP changed before manifest commit")

    manifest = {
        "attestor_code_manifest_sha256": provenance["manifest_sha256"],
        "attestor_code_provenance_prefix": provenance["provenance_uri"],
        "auxiliary_inventory": [],
        "checkpoint": f"iter_{global_step:09d}",
        "components": components,
        "dcp_uri": root,
        "kind": "cosmos_dcp",
        "producer_code_manifest_sha256": provenance["manifest_sha256"],
        "producer_code_provenance_prefix": provenance["provenance_uri"],
        "schema_version": 1,
        "source_checkpoint_identity": source_checkpoint_identity,
        "step": global_step,
    }
    manifest_uri = join_checkpoint_path(root, "dcp_manifest.json")
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "kind": "cosmos_dcp",
        "manifest": "dcp_manifest.json",
        "manifest_sha256": manifest_sha256,
        "schema_version": 1,
        "status": "complete",
    }
    complete_uri = join_checkpoint_path(root, "DCP_COMPLETE")
    write_s3_json_exclusive(complete_uri, complete)
    if read_s3_json(manifest_uri) != manifest or read_s3_json(complete_uri) != complete:
        raise RuntimeError("Cosmos3 DCP completion readback mismatch")
    return {
        "dcp_manifest_sha256": manifest_sha256,
        "dcp_uri": root,
        "metadata_sha256": hashlib.sha256(
            _read_bytes(join_checkpoint_path(root, "model", ".metadata"))
        ).hexdigest(),
        "model_state_entries": components["model"]["declared_state_entries"],
        "status": "complete",
        "step": global_step,
    }


def validate_cosmos3_s3_training_run(
    run_uri: str,
    *,
    dcp_uri: str,
    global_step: int,
) -> dict[str, Any]:
    """Require one native final checkpoint and no intermediate checkpoints."""

    root = validate_s3_checkpoint_uri(run_uri)
    dcp = validate_s3_checkpoint_uri(dcp_uri)
    expected_dcp = join_checkpoint_path(
        root,
        "checkpoints",
        f"iter_{global_step:09d}",
    )
    if global_step <= 0 or dcp != expected_dcp:
        raise ValueError("Cosmos3 native DCP does not match its training run")
    dcp_inventory = _inventory(dcp)
    expected = {
        "checkpoints/latest_checkpoint.txt",
        *(
            f"checkpoints/iter_{global_step:09d}/{name}"
            for name in dcp_inventory
        ),
    }
    observed = _inventory(root)
    checkpoint_objects = {
        name: record
        for name, record in observed.items()
        if name.startswith("checkpoints/")
    }
    if set(checkpoint_objects) != expected:
        raise RuntimeError(
            "Cosmos3 SFT run must contain exactly one final checkpoint"
        )
    auxiliary_inventory = [
        {"etag": record["etag"], "path": name, "size": record["size"]}
        for name, record in observed.items()
        if not name.startswith("checkpoints/")
    ]
    latest = _read_bytes(
        join_checkpoint_path(root, "checkpoints", "latest_checkpoint.txt")
    )
    expected_latest = f"iter_{global_step:09d}\n".encode("ascii")
    if latest != expected_latest:
        raise RuntimeError("Cosmos3 SFT latest-checkpoint pointer mismatch")
    return {
        "auxiliary_inventory": auxiliary_inventory,
        "auxiliary_inventory_sha256": hashlib.sha256(
            _canonical_json(auxiliary_inventory)
        ).hexdigest(),
        "checkpoint_object_count": len(checkpoint_objects),
        "dcp_object_count": len(dcp_inventory),
        "dcp_uri": dcp,
        "latest_checkpoint_sha256": hashlib.sha256(latest).hexdigest(),
        "run_object_count": len(observed),
        "run_uri": root,
        "status": "single_final_checkpoint",
        "step": global_step,
    }


def _load_net_state(
    dcp_uri: str,
    *,
    credential_path: str,
    expected_key_count: int,
) -> dict[str, torch.Tensor]:
    from cosmos_framework.checkpoint.s3_filesystem import S3StorageReader
    from torch.distributed.checkpoint.default_planner import (
        _EmptyStateDictLoadPlanner,
    )
    from torch.distributed.checkpoint.state_dict_loader import _load_state_dict

    reader = S3StorageReader(
        credential_path=credential_path,
        path=join_checkpoint_path(dcp_uri, "model"),
    )
    metadata = reader.read_metadata()
    keys = {
        name
        for name in metadata.state_dict_metadata
        if name.startswith("net.") and not name.startswith("net_ema.")
    }
    if len(keys) != expected_key_count:
        raise RuntimeError(
            f"Cosmos3 net key-count mismatch: {len(keys)} != {expected_key_count}"
        )
    state: dict[str, Any] = {}
    _load_state_dict(
        state,
        storage_reader=reader,
        planner=_EmptyStateDictLoadPlanner(keys=keys),
        no_dist=True,
    )
    if set(state) == keys:
        net = {
            name.removeprefix("net."): value for name, value in state.items()
        }
    elif set(state) == {"net"} and isinstance(state["net"], dict):
        net = state["net"]
    else:
        raise RuntimeError("Cosmos3 model-only load returned an unexpected state tree")
    if len(net) != expected_key_count or any(
        not isinstance(name, str) or not isinstance(value, torch.Tensor)
        for name, value in net.items()
    ):
        raise RuntimeError("Cosmos3 model-only load returned invalid tensors")
    converted = {}
    for name, value in net.items():
        if value.layout != torch.strided:
            raise RuntimeError(f"Cosmos3 tensor is not strided storage: {name}")
        target_dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
        converted[name] = value.detach().to(
            device="cpu",
            dtype=target_dtype,
            copy=True,
        ).contiguous()
    return converted


def _delete_object(uri: str) -> None:
    parsed = urlsplit(validate_s3_checkpoint_uri(uri))
    bucket = parsed.netloc
    key = unquote(parsed.path).lstrip("/")
    client = make_s3_client(concurrency=1)
    try:
        client.delete_object(Bucket=bucket, Key=key)
        try:
            client.head_object(Bucket=bucket, Key=key)
        except Exception as error:
            response = getattr(error, "response", {})
            status = response.get("ResponseMetadata", {}).get(
                "HTTPStatusCode"
            )
            if status in {404, 405}:
                return
            code = response.get("Error", {}).get("Code")
            if code in {"404", "NoSuchKey", "NotFound"}:
                return
            raise
        raise RuntimeError(
            "Cosmos3 S3 benchmark object still exists after deletion"
        )
    finally:
        client.close()


def _benchmark_upload(eval_uri: str, staging_root: Path) -> dict[str, Any]:
    benchmark_size = 256 * 1024 * 1024
    with tempfile.NamedTemporaryFile(
        prefix="cosmos3-s3-benchmark-",
        dir=staging_root,
        delete=False,
    ) as stream:
        benchmark_path = Path(stream.name)
        stream.truncate(benchmark_size)
    candidates = []
    try:
        for concurrency in (16, 32):
            destination = join_checkpoint_path(
                eval_uri,
                f".transfer-benchmark-{concurrency}-{uuid.uuid4().hex}",
            )
            started = time.monotonic()
            receipt = upload_s3_file_multipart(
                benchmark_path,
                destination,
                concurrency=concurrency,
                part_size_bytes=8 * 1024 * 1024,
                verify_readback=False,
            )
            elapsed = max(time.monotonic() - started, 1e-9)
            _delete_object(destination)
            candidates.append(
                {
                    "concurrency": concurrency,
                    "elapsed_seconds": elapsed,
                    "multipart_parts": 32,
                    "retries": receipt["retries"],
                    "throughput_bps": benchmark_size / elapsed,
                }
            )
    finally:
        benchmark_path.unlink(missing_ok=True)
    selected = max(candidates, key=lambda row: row["throughput_bps"])
    return {
        "benchmark_bytes": benchmark_size,
        "candidates": candidates,
        "cleanup_verified": True,
        "kind": "s3_transfer_benchmark",
        "retries": sum(row["retries"] for row in candidates),
        "schema_version": 1,
        "selected_concurrency": selected["concurrency"],
        "throughput_bps": selected["throughput_bps"],
    }


def export_cosmos3_s3_eval_weights(
    dcp_uri: str,
    eval_uri: str,
    *,
    global_step: int,
    expected_key_count: int,
    credential_path: str,
    staging_root: str | Path,
    code_provenance_uri: str,
    run_id: str,
) -> dict[str, Any]:
    """Export one native Cosmos3 ``net`` state as a sealed BF16 safetensors."""

    from safetensors import safe_open
    from safetensors.torch import save_file

    source = validate_s3_checkpoint_uri(dcp_uri)
    output = validate_s3_checkpoint_uri(eval_uri)
    staging = Path(staging_root).resolve(strict=True)
    if not staging.is_dir() or not staging.is_relative_to("/tmp"):
        raise ValueError("Cosmos3 eval staging root must be an existing /tmp directory")
    if torch.distributed.is_initialized() or torch.cuda.device_count() != 0:
        raise RuntimeError("Cosmos3 eval export must run in a CPU-only process")
    require_empty_s3_checkpoint_prefix(output)
    dcp_manifest_bytes = _read_bytes(
        join_checkpoint_path(source, "dcp_manifest.json")
    )
    dcp_manifest_sha256 = hashlib.sha256(dcp_manifest_bytes).hexdigest()
    dcp_manifest = read_s3_json(
        join_checkpoint_path(source, "dcp_manifest.json")
    )
    source_provenance = dcp_manifest.get(
        "producer_code_provenance_prefix"
    )
    if not isinstance(source_provenance, str):
        raise RuntimeError("Cosmos3 source DCP has no producer provenance")
    dcp_complete_inventory = _inventory(source)["DCP_COMPLETE"]
    provenance = validate_s3_code_provenance(code_provenance_uri)
    intent = {
        "code_manifest_sha256": provenance["manifest_sha256"],
        "code_provenance_prefix": provenance["provenance_uri"],
        "dcp_manifest_sha256": dcp_manifest_sha256,
        "eval_export_prefix": output,
        "kind": "cosmos_eval_export_intent",
        "run_id": run_id,
        "schema_version": 1,
        "source_dcp_uri": source,
        "step": global_step,
        "task_id": run_id,
    }
    intent_sha256 = write_s3_json_exclusive(
        join_checkpoint_path(output, "export_intent.json"), intent
    )
    benchmark = _benchmark_upload(output, staging)

    state = _load_net_state(
        source,
        credential_path=credential_path,
        expected_key_count=expected_key_count,
    )
    tensor_inventory = [
        {
            "dtype": str(value.dtype).removeprefix("torch."),
            "key": name,
            "numel": value.numel(),
            "shape": list(value.shape),
        }
        for name, value in sorted(state.items())
    ]
    tensor_names = [record["key"] for record in tensor_inventory]
    tensor_names_sha256 = hashlib.sha256(
        "\n".join(tensor_names).encode("utf-8")
    ).hexdigest()
    total_numel = sum(int(record["numel"]) for record in tensor_inventory)
    with tempfile.TemporaryDirectory(
        prefix=f"cosmos3-eval-{global_step:09d}-", dir=staging
    ) as temporary:
        weights_path = Path(temporary) / "full_weights.safetensors"
        save_file(
            state,
            weights_path,
            metadata={
                "format": "cosmos3_eval_weights",
                "global_step": str(global_step),
                "source_dcp_uri": source,
                "weight_source": "net",
            },
        )
        del state
        with weights_path.open("r+b") as stream:
            os.fsync(stream.fileno())
        with safe_open(weights_path, framework="pt", device="cpu") as handle:
            if len(handle.keys()) != expected_key_count:
                raise RuntimeError("Cosmos3 eval safetensors key-count mismatch")
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                if tensor.is_floating_point() and tensor.dtype != torch.bfloat16:
                    raise RuntimeError(
                        f"Cosmos3 eval floating tensor is not BF16: {key}"
                    )
        selected_concurrency = int(benchmark["selected_concurrency"])
        file_size = weights_path.stat().st_size
        benchmark = {
            **benchmark,
            "estimated_full_upload_seconds": (
                file_size / max(float(benchmark["throughput_bps"]), 1.0)
            ),
        }
        write_s3_json_exclusive(
            join_checkpoint_path(output, "transfer_benchmark.json"),
            benchmark,
        )
        upload = upload_s3_file_multipart(
            weights_path,
            join_checkpoint_path(output, "full_weights.safetensors"),
            concurrency=selected_concurrency,
            verify_readback=True,
        )

    import safetensors.torch as safetensors_torch
    from cosmos_framework.checkpoint.s3_filesystem import S3StorageReader

    weights = {
        "file_sha256": upload["sha256"],
        "file_size": file_size,
        "floating_dtype": "bfloat16",
        "s3_storage_reader_source": str(
            Path(inspect.getfile(S3StorageReader)).resolve(strict=True)
        ),
        "safetensors_source": str(
            Path(inspect.getfile(safetensors_torch)).resolve(strict=True)
        ),
        "schema_version": 1,
        "tensor_count": expected_key_count,
        "tensor_inventory": tensor_inventory,
        "tensor_names_sha256": tensor_names_sha256,
        "total_numel": total_numel,
        "worker_cuda_device_count": 0,
    }
    manifest = {
        "checkpoint": f"iter_{global_step:09d}",
        "code_manifest_sha256": provenance["manifest_sha256"],
        "code_provenance_prefix": provenance["provenance_uri"],
        "dcp_manifest_sha256": dcp_manifest_sha256,
        "eval_export_prefix": output,
        "export_intent_sha256": intent_sha256,
        "kind": "cosmos_eval_export",
        "run_id": run_id,
        "schema_version": 1,
        "source_dcp_completion_marker_identity": {
            "etag": dcp_complete_inventory["etag"],
            "manifest_sha256": dcp_manifest_sha256,
            "size": dcp_complete_inventory["size"],
        },
        "source_dcp_uri": source,
        "source_producer_code_provenance_prefix": source_provenance,
        "step": global_step,
        "transfer_benchmark": benchmark,
        "upload": {
            "etag": upload["etag"],
            "key": unquote(urlsplit(upload["uri"]).path).lstrip("/"),
            "mode": "multipart",
            "multipart_part_bytes": upload["part_size_bytes"],
            "multipart_parts": upload["parts"],
            "multipart_workers": selected_concurrency,
            "sha256": upload["sha256"],
            "size": file_size,
        },
        "weights": weights,
    }
    manifest_uri = join_checkpoint_path(output, "eval_manifest.json")
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "kind": "cosmos_eval_export",
        "manifest": "eval_manifest.json",
        "manifest_sha256": manifest_sha256,
        "schema_version": 1,
        "status": "complete",
    }
    complete_uri = join_checkpoint_path(output, "EVAL_COMPLETE")
    write_s3_json_exclusive(complete_uri, complete)
    if read_s3_json(manifest_uri) != manifest or read_s3_json(complete_uri) != complete:
        raise RuntimeError("Cosmos3 eval completion readback mismatch")
    return {
        "eval_manifest_sha256": manifest_sha256,
        "eval_uri": output,
        "file_sha256": upload["sha256"],
        "key_count": expected_key_count,
        "size_bytes": file_size,
        "status": "complete",
        "step": global_step,
    }
