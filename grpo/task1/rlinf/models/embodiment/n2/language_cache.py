# Copyright 2026 The RLinf Authors.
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

"""Strict runtime loader for offline Groot N2 language caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import struct
import sys
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import NamedTuple

import safetensors.torch
import torch
from safetensors import SafetensorError

from rlinf.utils.n2_secure_hash import secure_regular_file_inventory

_FORMAT = "groot_n2_language_cache"
_FORMAT_VERSION = 2
_LEGACY_FORMAT_VERSION = 1
_HASH_CHUNK_SIZE = 1024 * 1024
_SAFETENSORS_HEADER_LENGTH_SIZE = 8
_SAFETENSORS_MAX_HEADER_SIZE = 100_000_000
_SAFETENSORS_TENSOR_KEYS = {"data_offsets", "dtype", "shape"}
_TENSOR_LOAD_ERROR = "language cache tensor file could not be loaded"
_FORMAL_CACHE_ROWS = 11
_MAX_LANGUAGE_LENGTH = 512
_MANIFEST_KEYS = {
    "entries",
    "format",
    "format_version",
    "source",
    "tensor_file",
    "tensor_file_sha256",
    "tensors",
}
_TENSOR_NAMES = {"input_ids", "prompt_embs"}
_TENSOR_METADATA_KEYS = {"dtype", "shape"}
_ENTRY_KEYS = {
    "cache_id",
    "input_ids_sha256",
    "kind",
    "task_id",
    "task_name",
    "task_suite",
    "text",
    "text_utf8_sha256",
}
_LEGACY_ENTRY_KEYS = _ENTRY_KEYS - {"text_utf8_sha256"}
_SOURCE_KEYS = {"checkpoint_manifest_sha256", "generator"}
_LEGACY_SOURCE_KEYS = {
    "model_path",
    "null_prompt",
    "task_suite",
    "text_encoder_path",
}
_GENERATOR_KEYS = {
    "groot",
    "max_language_length",
    "output_dtype",
    "text_encoder",
}
_GROOT_KEYS = {"bundle_manifest_sha256", "commit"}
_INVENTORY_KEYS = {"files", "inventory_sha256", "root"}
_INVENTORY_ENTRY_KEYS = {"path", "sha256", "size"}


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_exact_keys(value: object, keys: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"language cache {label} schema does not match the contract")
    return value


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _resolved_directory(value: object, label: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"language cache {label} root must be absolute")
    root = Path(value)
    try:
        root_stat = os.lstat(root)
        resolved = root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"language cache {label} root is unavailable") from error
    if resolved != root or not stat.S_ISDIR(root_stat.st_mode):
        raise ValueError(
            f"language cache {label} root must be resolved and nonsymlinked"
        )
    return root


def _validate_inventory(value: object, label: str) -> Path:
    inventory = _require_exact_keys(value, _INVENTORY_KEYS, f"{label} inventory")
    root = _resolved_directory(inventory["root"], label)
    records = inventory["files"]
    if not isinstance(records, list) or not records:
        raise ValueError(f"language cache {label} inventory must be nonempty")

    expected: list[dict[str, object]] = []
    previous = ""
    for item in records:
        record = _require_exact_keys(
            item, _INVENTORY_ENTRY_KEYS, f"{label} inventory entry"
        )
        relative = record["path"]
        if (
            not isinstance(relative, str)
            or not relative
            or PurePosixPath(relative).is_absolute()
            or PureWindowsPath(relative).is_absolute()
            or bool(PureWindowsPath(relative).drive)
            or ".." in PurePosixPath(relative).parts
            or ".." in PureWindowsPath(relative).parts
            or relative != PurePosixPath(relative).as_posix()
            or relative <= previous
        ):
            raise ValueError(
                f"language cache {label} inventory paths must be sorted relative paths"
            )
        if (
            type(record["size"]) is not int
            or record["size"] < 0
            or not _is_sha256(record["sha256"])
        ):
            raise ValueError(f"language cache {label} inventory metadata is invalid")
        previous = relative
        expected.append(record)
    if inventory["inventory_sha256"] != _canonical_sha256(expected):
        raise ValueError(f"language cache {label} inventory hash mismatch")

    actual = secure_regular_file_inventory(
        root, label=f"language cache {label} inventory"
    )
    if actual != expected:
        raise ValueError(
            f"language cache {label} inventory does not match the current tree"
        )
    return root


def _validate_generator(value: object) -> Path:
    generator = _require_exact_keys(value, _GENERATOR_KEYS, "generator")
    groot = _require_exact_keys(generator["groot"], _GROOT_KEYS, "generator Groot")
    commit = groot["commit"]
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
    ):
        raise ValueError("language cache generator Groot commit is invalid")
    if not _is_sha256(groot["bundle_manifest_sha256"]):
        raise ValueError("language cache generator Groot bundle SHA256 is invalid")
    if generator["max_language_length"] != _MAX_LANGUAGE_LENGTH:
        raise ValueError("language cache generator max language length must be 512")
    if generator["output_dtype"] != "bfloat16":
        raise ValueError("language cache generator output dtype must be bfloat16")
    return _validate_inventory(generator["text_encoder"], "text encoder")


def verify_generator_provenance(manifest: dict) -> Path:
    """Rewalk the manifest-bound generator tree and return its verified root."""
    source = _require_exact_keys(manifest.get("source"), _SOURCE_KEYS, "source")
    return _validate_generator(source["generator"])


def _validate_tensor_metadata(
    value: object, *, name: str, dtype: str, rank: int
) -> tuple[int, ...]:
    metadata = _require_exact_keys(value, _TENSOR_METADATA_KEYS, "tensor metadata")
    if metadata["dtype"] != dtype:
        raise ValueError(f"language cache {name} metadata must use dtype {dtype}")
    shape = metadata["shape"]
    if (
        not isinstance(shape, list)
        or len(shape) != rank
        or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
    ):
        raise ValueError(f"language cache {name} shape must have rank {rank}")
    return tuple(shape)


def _validate_entries(
    entries: object, expected_count: int, *, legacy_v1: bool = False
) -> tuple[int, str]:
    if not isinstance(entries, list) or len(entries) != expected_count:
        raise ValueError("language cache entries must match the tensor batch dimension")

    null_ids = []
    task_texts = set()
    first_task_text = None
    for expected_cache_id, value in enumerate(entries):
        entry = _require_exact_keys(
            value, _LEGACY_ENTRY_KEYS if legacy_v1 else _ENTRY_KEYS, "entry"
        )
        if type(entry["cache_id"]) is not int or entry["cache_id"] != expected_cache_id:
            raise ValueError(
                "language cache cache_id values must be contiguous from zero"
            )
        if not isinstance(entry["text"], str):
            raise ValueError("language cache entry text must be a string")
        if not legacy_v1 and (
            hashlib.sha256(entry["text"].encode("utf-8")).hexdigest()
            != entry["text_utf8_sha256"]
        ):
            raise ValueError("language cache entry UTF-8 SHA256 does not match")
        if not _is_sha256(entry["input_ids_sha256"]):
            raise ValueError("language cache input_ids SHA256 is invalid")

        metadata = (
            entry["task_suite"],
            entry["task_id"],
            entry["task_name"],
        )
        if entry["kind"] == "task":
            if (
                not isinstance(entry["task_suite"], str)
                or type(entry["task_id"]) is not int
                or not isinstance(entry["task_name"], str)
            ):
                raise ValueError("language cache task metadata is invalid")
            if entry["text"] in task_texts:
                raise ValueError("language cache contains duplicate task text")
            task_texts.add(entry["text"])
            if first_task_text is None:
                first_task_text = entry["text"]
        elif entry["kind"] == "null":
            if any(item is not None for item in metadata):
                raise ValueError("language cache null metadata must all be null")
            null_ids.append(expected_cache_id)
        else:
            raise ValueError("language cache entry kind must be task or null")

    if len(null_ids) != 1:
        raise ValueError("language cache must contain exactly one null entry")
    if first_task_text is None:
        raise ValueError("language cache must contain at least one task entry")
    return null_ids[0], first_task_text


def _validate_legacy_manifest(
    manifest: object,
) -> tuple[str, str, tuple[int, ...], tuple[int, ...]]:
    manifest = _require_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    if manifest["format"] != _FORMAT:
        raise ValueError(f"language cache format must be {_FORMAT}")
    if (
        type(manifest["format_version"]) is not int
        or manifest["format_version"] != _LEGACY_FORMAT_VERSION
    ):
        raise ValueError(
            f"legacy language cache format version must be {_LEGACY_FORMAT_VERSION}"
        )
    source = _require_exact_keys(manifest["source"], _LEGACY_SOURCE_KEYS, "source")
    if any(not isinstance(source[name], str) or not source[name] for name in source):
        raise ValueError("legacy language cache source fields must be nonempty strings")
    if not _is_sha256(manifest["tensor_file_sha256"]):
        raise ValueError("language cache tensor SHA256 is invalid")

    tensors = _require_exact_keys(manifest["tensors"], _TENSOR_NAMES, "tensors")
    input_shape = _validate_tensor_metadata(
        tensors["input_ids"], name="input_ids", dtype="int64", rank=2
    )
    embedding_shape = _validate_tensor_metadata(
        tensors["prompt_embs"], name="prompt_embs", dtype="bfloat16", rank=3
    )
    if input_shape[0] != embedding_shape[0]:
        raise ValueError("language cache tensor batch dimensions must match")
    if input_shape[1] != _MAX_LANGUAGE_LENGTH or embedding_shape[1] != _MAX_LANGUAGE_LENGTH:
        raise ValueError("language cache token dimensions must be exactly 512")
    if input_shape[0] != _FORMAL_CACHE_ROWS:
        raise ValueError("language cache must contain exactly 11 rows")
    _validate_entries(manifest["entries"], input_shape[0], legacy_v1=True)
    return (
        manifest["tensor_file"],
        manifest["tensor_file_sha256"],
        input_shape,
        embedding_shape,
    )


def _validate_manifest(
    manifest: object,
) -> tuple[str, str, tuple[int, ...], tuple[int, ...], Path]:
    manifest = _require_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    if manifest["format"] != _FORMAT:
        raise ValueError(f"language cache format must be {_FORMAT}")
    if (
        type(manifest["format_version"]) is not int
        or manifest["format_version"] != _FORMAT_VERSION
    ):
        raise ValueError(f"language cache format version must be {_FORMAT_VERSION}")
    source = _require_exact_keys(manifest["source"], _SOURCE_KEYS, "source")
    if not _is_sha256(source["checkpoint_manifest_sha256"]):
        raise ValueError("language cache checkpoint manifest SHA256 is invalid")
    text_encoder_root = _validate_generator(source["generator"])
    if not _is_sha256(manifest["tensor_file_sha256"]):
        raise ValueError("language cache tensor SHA256 is invalid")

    tensors = _require_exact_keys(manifest["tensors"], _TENSOR_NAMES, "tensors")
    input_shape = _validate_tensor_metadata(
        tensors["input_ids"], name="input_ids", dtype="int64", rank=2
    )
    embedding_shape = _validate_tensor_metadata(
        tensors["prompt_embs"],
        name="prompt_embs",
        dtype="bfloat16",
        rank=3,
    )
    if input_shape[0] != embedding_shape[0]:
        raise ValueError("language cache tensor batch dimensions must match")
    if (
        input_shape[1] != _MAX_LANGUAGE_LENGTH
        or embedding_shape[1] != _MAX_LANGUAGE_LENGTH
    ):
        raise ValueError("language cache token dimensions must be exactly 512")
    if input_shape[1] != embedding_shape[1]:
        raise ValueError("language cache tensor token dimensions must match")
    if input_shape[0] != _FORMAL_CACHE_ROWS:
        raise ValueError("language cache must contain exactly 11 rows")

    _validate_entries(manifest["entries"], input_shape[0])
    return (
        manifest["tensor_file"],
        manifest["tensor_file_sha256"],
        input_shape,
        embedding_shape,
        text_encoder_root,
    )


def _local_tensor_path(manifest_path: Path, tensor_file: object) -> Path:
    if (
        not isinstance(tensor_file, str)
        or not tensor_file
        or tensor_file in {".", ".."}
        or PurePosixPath(tensor_file).name != tensor_file
        or PureWindowsPath(tensor_file).name != tensor_file
    ):
        raise ValueError("language cache must use a local tensor filename")

    directory = manifest_path.parent.resolve()
    tensor_path = directory / tensor_file
    try:
        tensor_stat = os.lstat(tensor_path)
    except OSError as error:
        raise ValueError("language cache tensor file does not exist") from error
    if not stat.S_ISREG(tensor_stat.st_mode):
        raise ValueError("language cache must use a local tensor filename")
    return tensor_path


def _file_state(file_stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        file_stat.st_dev,
        file_stat.st_ino,
        file_stat.st_size,
        file_stat.st_mtime_ns,
        file_stat.st_ctime_ns,
    )


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def _safetensors_payload_range(
    header_bytes: bytes,
    *,
    data_start: int,
    file_size: int,
    input_shape: tuple[int, ...],
    embedding_shape: tuple[int, ...],
) -> tuple[int, int]:
    if not header_bytes.startswith(b"{"):
        raise ValueError(_TENSOR_LOAD_ERROR)
    try:
        header = json.loads(
            header_bytes.decode("utf-8"),
            object_pairs_hook=_strict_json_object,
        )
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(_TENSOR_LOAD_ERROR) from error
    if not isinstance(header, dict) or set(header) != _TENSOR_NAMES:
        raise ValueError("language cache tensor keys do not match the contract")

    tensor_contracts = {
        "input_ids": ("I64", input_shape, 8, "int64"),
        "prompt_embs": ("BF16", embedding_shape, 2, "bfloat16"),
    }
    ranges = {}
    for name, (dtype, shape, item_size, dtype_name) in tensor_contracts.items():
        metadata = header[name]
        if not isinstance(metadata, dict) or set(metadata) != _SAFETENSORS_TENSOR_KEYS:
            raise ValueError(_TENSOR_LOAD_ERROR)
        if metadata["dtype"] != dtype:
            raise ValueError(f"language cache {name} must have dtype {dtype_name}")

        actual_shape = metadata["shape"]
        if not isinstance(actual_shape, list) or any(
            type(dimension) is not int or dimension < 0 for dimension in actual_shape
        ):
            raise ValueError(_TENSOR_LOAD_ERROR)
        if len(actual_shape) != len(shape):
            raise ValueError(f"language cache {name} must have rank {len(shape)}")
        if tuple(actual_shape) != shape:
            raise ValueError(f"language cache {name} shape does not match the manifest")

        offsets = metadata["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(offset) is not int or offset < 0 for offset in offsets)
            or offsets[0] > offsets[1]
        ):
            raise ValueError(_TENSOR_LOAD_ERROR)
        if offsets[1] - offsets[0] != math.prod(shape) * item_size:
            raise ValueError(_TENSOR_LOAD_ERROR)
        if data_start + offsets[1] > file_size:
            raise ValueError(_TENSOR_LOAD_ERROR)
        ranges[name] = (offsets[0], offsets[1])

    ordered_ranges = sorted(ranges.values())
    if (
        ordered_ranges[0][0] != 0
        or ordered_ranges[0][1] != ordered_ranges[1][0]
        or data_start + ordered_ranges[1][1] != file_size
    ):
        raise ValueError(_TENSOR_LOAD_ERROR)

    prompt_start, prompt_end = ranges["prompt_embs"]
    return data_start + prompt_start, data_start + prompt_end


def _hash_safetensors_stream(
    stream,
    *,
    file_size: int,
    input_shape: tuple[int, ...],
    embedding_shape: tuple[int, ...],
) -> tuple[str, str, int, ValueError | None]:
    whole_digest = hashlib.sha256()
    prompt_digest = hashlib.sha256()
    prompt_range = None
    prompt_size = 0
    header_error = ValueError(_TENSOR_LOAD_ERROR)

    prefix = stream.read(_SAFETENSORS_HEADER_LENGTH_SIZE)
    whole_digest.update(prefix)
    hashed_size = len(prefix)
    if len(prefix) == _SAFETENSORS_HEADER_LENGTH_SIZE:
        header_size = struct.unpack("<Q", prefix)[0]
        if (
            0 < header_size <= _SAFETENSORS_MAX_HEADER_SIZE
            and header_size <= file_size - _SAFETENSORS_HEADER_LENGTH_SIZE
        ):
            header_bytes = stream.read(header_size)
            whole_digest.update(header_bytes)
            hashed_size += len(header_bytes)
            if len(header_bytes) == header_size:
                try:
                    prompt_range = _safetensors_payload_range(
                        header_bytes,
                        data_start=hashed_size,
                        file_size=file_size,
                        input_shape=input_shape,
                        embedding_shape=embedding_shape,
                    )
                except ValueError as error:
                    header_error = error
                else:
                    header_error = None

    for chunk in iter(lambda: stream.read(_HASH_CHUNK_SIZE), b""):
        chunk_start = hashed_size
        chunk_end = chunk_start + len(chunk)
        whole_digest.update(chunk)
        if prompt_range is not None:
            overlap_start = max(chunk_start, prompt_range[0])
            overlap_end = min(chunk_end, prompt_range[1])
            if overlap_start < overlap_end:
                prompt_digest.update(
                    chunk[overlap_start - chunk_start : overlap_end - chunk_start]
                )
                prompt_size += overlap_end - overlap_start
        hashed_size = chunk_end

    if prompt_range is not None and prompt_size != prompt_range[1] - prompt_range[0]:
        header_error = ValueError(_TENSOR_LOAD_ERROR)

    return (
        whole_digest.hexdigest(),
        prompt_digest.hexdigest(),
        hashed_size,
        header_error,
    )


def _tensor_raw_sha256(tensor: torch.Tensor) -> str:
    if sys.byteorder != "little":
        raise ValueError(
            "language cache byte verification requires a little-endian host"
        )
    raw_bytes = memoryview(tensor.detach().view(torch.uint8).reshape(-1).numpy()).cast(
        "B"
    )
    digest = hashlib.sha256()
    for start in range(0, len(raw_bytes), _HASH_CHUNK_SIZE):
        digest.update(raw_bytes[start : start + _HASH_CHUNK_SIZE])
    return digest.hexdigest()


def _load_verified_prompt_embeddings(
    tensor_path: Path,
    expected_sha256: str,
    manifest: dict,
    input_shape: tuple[int, ...],
    embedding_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    changed_message = "language cache tensor changed during verified load"
    try:
        descriptor = os.open(tensor_path, flags)
    except OSError as error:
        raise ValueError(changed_message) from error
    try:
        stream = os.fdopen(descriptor, "rb")
    except OSError as error:
        os.close(descriptor)
        raise ValueError(changed_message) from error

    with stream:
        opened_stat = os.fstat(stream.fileno())
        try:
            path_stat = os.lstat(tensor_path)
        except OSError as error:
            raise ValueError(changed_message) from error
        if (
            not stat.S_ISREG(opened_stat.st_mode)
            or not stat.S_ISREG(path_stat.st_mode)
            or _file_state(opened_stat) != _file_state(path_stat)
        ):
            raise ValueError(changed_message)

        first_digest = hashlib.sha256()
        first_size = 0
        try:
            for chunk in iter(lambda: stream.read(_HASH_CHUNK_SIZE), b""):
                first_digest.update(chunk)
                first_size += len(chunk)
        except OSError as error:
            raise ValueError(changed_message) from error
        first_hashed_stat = os.fstat(stream.fileno())
        if (
            _file_state(first_hashed_stat) != _file_state(opened_stat)
            or first_size != first_hashed_stat.st_size
        ):
            raise ValueError(changed_message)
        if first_digest.hexdigest() != expected_sha256:
            raise ValueError("language cache tensor SHA256 does not match")

        try:
            stream.seek(0)
            tensor_sha256, prompt_sha256, size, header_error = _hash_safetensors_stream(
                stream,
                file_size=first_hashed_stat.st_size,
                input_shape=input_shape,
                embedding_shape=embedding_shape,
            )
        except OSError as error:
            raise ValueError(changed_message) from error
        hashed_stat = os.fstat(stream.fileno())
        if (
            _file_state(hashed_stat) != _file_state(first_hashed_stat)
            or size != hashed_stat.st_size
            or tensor_sha256 != expected_sha256
        ):
            raise ValueError(changed_message)
        if header_error is not None:
            raise header_error

        descriptor_path = Path("/proc/self/fd") / str(stream.fileno())
        if not descriptor_path.exists():
            raise ValueError("language cache cannot pin the tensor file on this host")
        try:
            tensors = safetensors.torch.load_file(descriptor_path, device="cpu")
        except (OSError, SafetensorError) as error:
            raise ValueError(_TENSOR_LOAD_ERROR) from error

        input_ids, prompt_embs = _validate_loaded_tensors(
            tensors,
            manifest,
            input_shape,
            embedding_shape,
        )
        owned_input_ids = input_ids.clone(memory_format=torch.contiguous_format)
        owned_prompt_embs = prompt_embs.clone(memory_format=torch.contiguous_format)
        if (
            owned_input_ids.device.type != "cpu"
            or owned_input_ids.dtype != torch.int64
            or tuple(owned_input_ids.shape) != input_shape
            or not owned_input_ids.is_contiguous()
        ):
            raise ValueError("language cache owned input_ids do not match the contract")
        if (
            owned_prompt_embs.device.type != "cpu"
            or owned_prompt_embs.dtype != torch.bfloat16
            or tuple(owned_prompt_embs.shape) != embedding_shape
            or not owned_prompt_embs.is_contiguous()
        ):
            raise ValueError(
                "language cache owned prompt_embs do not match the contract"
            )
        if _tensor_raw_sha256(owned_prompt_embs) != prompt_sha256:
            raise ValueError(
                "language cache tensor changed during verified load: "
                "owned prompt_embs do not match verified bytes"
            )

        loaded_stat = os.fstat(stream.fileno())
        try:
            path_stat = os.lstat(tensor_path)
        except OSError as error:
            raise ValueError(changed_message) from error
        if (
            _file_state(loaded_stat) != _file_state(hashed_stat)
            or not stat.S_ISREG(path_stat.st_mode)
            or _file_state(path_stat) != _file_state(loaded_stat)
        ):
            raise ValueError(changed_message)
    return owned_input_ids, owned_prompt_embs


def _token_row_sha256(row: torch.Tensor) -> str:
    payload = struct.pack(f"<{row.numel()}q", *row.tolist())
    return hashlib.sha256(payload).hexdigest()


def _validate_loaded_tensors(
    tensors: dict[str, torch.Tensor],
    manifest: dict,
    input_shape: tuple[int, ...],
    embedding_shape: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    if set(tensors) != _TENSOR_NAMES:
        raise ValueError("language cache tensor keys do not match the contract")

    input_ids = tensors["input_ids"]
    prompt_embs = tensors["prompt_embs"]
    if input_ids.dtype != torch.int64:
        raise ValueError("language cache input_ids must have dtype int64")
    if input_ids.ndim != 2:
        raise ValueError("language cache input_ids must have rank 2")
    if tuple(input_ids.shape) != input_shape:
        raise ValueError("language cache input_ids shape does not match the manifest")
    if prompt_embs.dtype != torch.bfloat16:
        raise ValueError("language cache prompt_embs must have dtype bfloat16")
    if prompt_embs.ndim != 3:
        raise ValueError("language cache prompt_embs must have rank 3")
    if tuple(prompt_embs.shape) != embedding_shape:
        raise ValueError("language cache prompt_embs shape does not match the manifest")

    for entry, row in zip(manifest["entries"], input_ids, strict=True):
        if _token_row_sha256(row) != entry["input_ids_sha256"]:
            raise ValueError(
                "language cache input_ids SHA256 does not match "
                f"cache_id {entry['cache_id']}"
            )
    return input_ids, prompt_embs


class N2LanguageCacheVerificationData(NamedTuple):
    """Fully verified formal cache tensors for Gate-2 equality."""

    manifest: dict
    manifest_sha256: str
    input_ids: torch.Tensor
    prompt_embs: torch.Tensor
    text_encoder_root: Path


def _load_verified_cache(
    manifest_path: str | Path,
    expected_manifest_sha256: str,
) -> N2LanguageCacheVerificationData:
    manifest_path = Path(manifest_path)
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as error:
        raise ValueError("language cache manifest could not be read") from error
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != expected_manifest_sha256:
        raise ValueError("language cache manifest SHA256 does not match")

    try:
        manifest = json.loads(
            manifest_bytes,
            object_pairs_hook=_strict_json_object,
        )
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ValueError("language cache manifest is not valid JSON") from error
    (
        tensor_file,
        tensor_sha256,
        input_shape,
        embedding_shape,
        text_encoder_root,
    ) = _validate_manifest(manifest)
    tensor_path = _local_tensor_path(manifest_path, tensor_file)
    input_ids, prompt_embs = _load_verified_prompt_embeddings(
        tensor_path,
        tensor_sha256,
        manifest,
        input_shape,
        embedding_shape,
    )
    return N2LanguageCacheVerificationData(
        manifest=manifest,
        manifest_sha256=manifest_sha256,
        input_ids=input_ids,
        prompt_embs=prompt_embs,
        text_encoder_root=text_encoder_root,
    )


def _verified_manifest_value(
    manifest_path: Path, expected_manifest_sha256: str
) -> tuple[dict, str]:
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as error:
        raise ValueError("language cache manifest could not be read") from error
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha256 != expected_manifest_sha256:
        raise ValueError("language cache manifest SHA256 does not match")
    try:
        manifest = json.loads(
            manifest_bytes,
            object_pairs_hook=_strict_json_object,
        )
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ValueError("language cache manifest is not valid JSON") from error
    if not isinstance(manifest, dict):
        raise ValueError("language cache manifest schema does not match the contract")
    return manifest, manifest_sha256


def _load_verified_legacy_cache(
    manifest_path: str | Path,
    expected_manifest_sha256: str,
) -> tuple[dict, str, torch.Tensor]:
    manifest_path = Path(manifest_path)
    manifest, manifest_sha256 = _verified_manifest_value(
        manifest_path, expected_manifest_sha256
    )
    tensor_file, tensor_sha256, input_shape, embedding_shape = (
        _validate_legacy_manifest(manifest)
    )
    tensor_path = _local_tensor_path(manifest_path, tensor_file)
    _, prompt_embs = _load_verified_prompt_embeddings(
        tensor_path,
        tensor_sha256,
        manifest,
        input_shape,
        embedding_shape,
    )
    return manifest, manifest_sha256, prompt_embs


class N2LanguageCache:
    """Verified offline prompt embeddings indexed by stable cache IDs."""

    def __init__(
        self,
        manifest: dict,
        manifest_sha256: str,
        prompt_embs: torch.Tensor,
    ) -> None:
        self._manifest = manifest
        self._manifest_sha256 = manifest_sha256
        self._prompt_embs = prompt_embs
        self._text_to_id = {
            entry["text"]: int(entry["cache_id"])
            for entry in manifest["entries"]
            if entry["kind"] == "task"
        }
        self._null_cache_id = next(
            int(entry["cache_id"])
            for entry in manifest["entries"]
            if entry["kind"] == "null"
        )
        self._first_task_text = next(
            entry["text"] for entry in manifest["entries"] if entry["kind"] == "task"
        )

    @classmethod
    def load(
        cls,
        manifest_path: str | Path,
        expected_manifest_sha256: str,
    ) -> N2LanguageCache:
        """Load a cache only after its complete hash chain is verified."""
        verified = _load_verified_cache(
            manifest_path,
            expected_manifest_sha256,
        )
        return cls(
            verified.manifest,
            verified.manifest_sha256,
            verified.prompt_embs,
        )

    @classmethod
    def load_diagnostic(
        cls,
        manifest_path: str | Path,
        expected_manifest_sha256: str,
    ) -> N2LanguageCache:
        """Load v2, or the sealed historical v1 cache for non-formal runs only."""
        manifest, _ = _verified_manifest_value(
            Path(manifest_path), expected_manifest_sha256
        )
        identity = (manifest.get("format"), manifest.get("format_version"))
        if identity == (_FORMAT, _FORMAT_VERSION):
            return cls.load(manifest_path, expected_manifest_sha256)
        if identity != (_FORMAT, _LEGACY_FORMAT_VERSION):
            raise ValueError("language cache format or version is unsupported")
        legacy, digest, prompt_embs = _load_verified_legacy_cache(
            manifest_path, expected_manifest_sha256
        )
        return cls(legacy, digest, prompt_embs)

    @classmethod
    def load_verification_data(
        cls,
        manifest_path: str | Path,
        expected_manifest_sha256: str,
        *,
        expected_checkpoint_manifest_sha256: str,
    ) -> N2LanguageCacheVerificationData:
        """Return both tensors after the complete formal cache contract is verified."""
        verified = _load_verified_cache(manifest_path, expected_manifest_sha256)
        actual = verified.manifest["source"]["checkpoint_manifest_sha256"]
        if actual != expected_checkpoint_manifest_sha256:
            raise ValueError("language cache checkpoint manifest SHA256 does not match")
        return verified

    @property
    def null_cache_id(self) -> int:
        """Return the unique null/negative prompt cache ID."""
        return self._null_cache_id

    @property
    def first_task_text(self) -> str:
        """Return the text of the first task entry."""
        return self._first_task_text

    @property
    def manifest_sha256(self) -> str:
        """Return the verified manifest SHA256."""
        return self._manifest_sha256

    def ids_for_texts(self, texts: Sequence[str]) -> torch.Tensor:
        """Map exact task text to cache IDs without an online fallback."""
        ids = []
        for text in texts:
            try:
                ids.append(self._text_to_id[text])
            except KeyError as error:
                raise KeyError(f"unknown language cache prompt: {text!r}") from error
        return torch.tensor(ids, dtype=torch.int64)

    def select(self, ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Select bf16 prompt rows while keeping the verified master on CPU."""
        device = torch.device(device)
        indices = ids.to(device="cpu", dtype=torch.long)
        if indices.numel() and (
            int(indices.min()) < 0 or int(indices.max()) >= self._prompt_embs.shape[0]
        ):
            raise IndexError("language cache ID is outside the artifact")
        selected = self._prompt_embs.index_select(0, indices)
        return selected.to(device=device, dtype=torch.bfloat16)
