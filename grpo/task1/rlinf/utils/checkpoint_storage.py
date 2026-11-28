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

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import IO, Any, Callable, Generator, Sequence
from urllib.parse import unquote, urlsplit

from rlinf.utils.s3_transfer import (
    S3_DOWNLOAD_CONCURRENCY,
    S3_ENDPOINT_URL,
    S3_TRANSFER_PART_SIZE_BYTES,
    download_s3_file_ranged,
    make_s3_client,
)

_DCP_SHARD = re.compile(r"actor/dcp_checkpoint/__\d+_\d+\.distcp")
_DCP_METADATA_TMP = "actor/dcp_checkpoint/.metadata.tmp"
_MANIFEST_NAME = "CHECKPOINT_MANIFEST.json"
_COMPLETE_NAME = "COMPLETE.json"
_DCP_COMPLETE_NAME = "DCP_COMPLETE"
TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME = (
    "task2_fd10000_imagined_grpo_contract.json"
)
_EVAL_WEIGHTS_MANIFEST_NAME = "EVAL_WEIGHTS_MANIFEST.json"
_EVAL_WEIGHTS_FILE_NAME = "full_weights.safetensors"
_LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME = "LEGACY_POLICY_CHECKPOINT_MANIFEST.json"
_LEGACY_MODEL_FILE_NAME = "model.safetensors"
_POLICY_CONFIG_MANIFEST_NAME = "POLICY_CONFIG_MANIFEST.json"
GROOT_N2_POLICY_CONFIG_FILES = (
    "config.json",
    "processor_config.json",
    "statistics.json",
    "training_config.json",
)
_INITIALIZER_MANIFEST_NAME = "INITIALIZER_MANIFEST.json"
_RUN_OWNER_NAME = "RUN_OWNER.json"
_CODE_PROVENANCE_MANIFEST_NAME = "PROVENANCE_MANIFEST.json"
_CODE_PROVENANCE_COMPLETE_NAME = "CODE_COMPLETE"
_CODE_PROVENANCE_DATA_NAMES = (
    "code_bundle.zip",
    "launch_contract.json",
    "resolved_config.json",
    "source_repositories.json",
)
_S3_CODE_UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024
_S3_CODE_UPLOAD_MAX_CONCURRENCY = 8
_S3_READ_BLOCK_SIZE = 64 * 1024 * 1024
_S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS = 60.0
_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS = 1.0
_S3_CHECKPOINT_STABLE_INVENTORY_READS = 2
_S3_PREFLIGHT_ATTEMPTS = 4
_S3_PREFLIGHT_INITIAL_BACKOFF_SECONDS = 0.5
_S3_INVENTORY_READ_TIMEOUT_SECONDS = 10.0
_S3_INVENTORY_TOTAL_TIMEOUT_SECONDS = 120.0
_S3_INVENTORY_MAX_PAGES = 16
_S3_INVENTORY_MAX_OBJECTS = 16_000
_LOCAL_INITIALIZER_SCOPE = re.compile(r"[A-Za-z0-9_.-]+")
_TRANSIENT_S3_ERROR_NAMES = {
    "ConnectionError",
    "ConnectTimeoutError",
    "ConnectionClosedError",
    "EndpointConnectionError",
    "IncompleteRead",
    "ProtocolError",
    "ReadTimeout",
    "ReadTimeoutError",
    "ResponseStreamingError",
    "TimeoutError",
}

_CONFIG_PROVENANCE_KEYS = {
    "config_seal_sha256",
    "resolved_config_sha256",
    "source_config_sha256",
}


def _validate_config_provenance(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != _CONFIG_PROVENANCE_KEYS:
        raise ValueError("checkpoint config provenance schema differs")
    result = {str(key): str(item) for key, item in value.items()}
    for name, sha256 in result.items():
        if (
            len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError(f"checkpoint config provenance {name} is invalid")
    return result


def _url_to_fs(uri: str):
    from fsspec.core import url_to_fs

    return url_to_fs(
        uri,
        endpoint_url=S3_ENDPOINT_URL,
        skip_instance_cache=True,
    )


def validate_s3_checkpoint_uri(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("checkpoint URI must be a non-empty string")
    parsed = urlsplit(value)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError("checkpoint URI must use s3:// with a bucket")
    if parsed.query or parsed.fragment:
        raise ValueError("checkpoint URI cannot contain a query or fragment")
    parts = PurePosixPath(unquote(parsed.path)).parts
    if any(part in {".", ".."} for part in parts):
        raise ValueError("checkpoint URI cannot traverse path components")
    return value.rstrip("/")


def join_checkpoint_path(root: str, *parts: str) -> str:
    result = validate_s3_checkpoint_uri(root)
    for part in parts:
        component = str(part)
        if (
            not component
            or component.startswith("/")
            or "/" in component
            or component in {".", ".."}
        ):
            raise ValueError(f"invalid checkpoint path component: {component!r}")
        result += f"/{component}"
    return result


def is_s3_checkpoint_uri(value: str) -> bool:
    try:
        validate_s3_checkpoint_uri(value)
    except ValueError:
        return False
    return True


def _inventory(uri: str) -> dict[str, dict[str, Any]]:
    prefix = validate_s3_checkpoint_uri(uri)
    parsed = urlsplit(prefix)
    bucket = parsed.netloc
    decoded_path = unquote(parsed.path)
    if not decoded_path.startswith("/"):
        raise ValueError("S3 checkpoint inventory requires a nonempty key prefix")
    components = decoded_path[1:].split("/")
    if not components or any(
        component in {"", ".", ".."} for component in components
    ):
        raise ValueError("S3 checkpoint inventory requires a canonical key prefix")
    root = "/".join(components)
    object_prefix = f"{root}/" if root else ""
    client = make_s3_client(
        concurrency=1,
        read_timeout_seconds=_S3_INVENTORY_READ_TIMEOUT_SECONDS,
    )
    records: dict[str, dict[str, Any]] = {}
    continuation_token: str | None = None
    seen_tokens: set[str] = set()
    primary_error: BaseException | None = None
    deadline = time.monotonic() + _S3_INVENTORY_TOTAL_TIMEOUT_SECONDS
    page_count = 0
    try:
        while True:
            page_count += 1
            if page_count > _S3_INVENTORY_MAX_PAGES:
                raise RuntimeError("S3 checkpoint inventory exceeded its page limit")
            request: dict[str, Any] = {
                "Bucket": bucket,
                "Prefix": object_prefix,
            }
            if continuation_token is not None:
                request["ContinuationToken"] = continuation_token
            for attempt in range(_S3_PREFLIGHT_ATTEMPTS):
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "S3 checkpoint inventory exceeded its total deadline"
                    )
                try:
                    response = client.list_objects_v2(**request)
                    break
                except Exception as error:
                    if (
                        not _is_transient_s3_error(error)
                        or attempt + 1 == _S3_PREFLIGHT_ATTEMPTS
                    ):
                        raise
                    time.sleep(
                        _S3_PREFLIGHT_INITIAL_BACKOFF_SECONDS * (2**attempt)
                    )
            if not isinstance(response, dict):
                raise RuntimeError("S3 checkpoint inventory response is invalid")
            is_truncated = response.get("IsTruncated")
            if type(is_truncated) is not bool:
                raise RuntimeError(
                    "S3 checkpoint inventory truncation state is invalid"
                )
            contents = response.get("Contents", [])
            if not isinstance(contents, list):
                raise RuntimeError("S3 checkpoint inventory response is invalid")
            for raw_record in contents:
                if not isinstance(raw_record, dict):
                    raise RuntimeError("S3 checkpoint inventory record is invalid")
                name = raw_record.get("Key")
                if not isinstance(name, str) or not name:
                    raise RuntimeError("S3 checkpoint inventory key is invalid")
                if not name.startswith(object_prefix):
                    raise RuntimeError(
                        f"S3 inventory escaped checkpoint prefix: {name}"
                    )
                relative = name[len(object_prefix) :]
                if (
                    not relative
                    or any(
                        component in {"", ".", ".."}
                        for component in relative.split("/")
                    )
                    or relative in records
                ):
                    raise RuntimeError(
                        f"invalid S3 checkpoint inventory key: {name}"
                    )
                size = raw_record.get("Size")
                if type(size) is not int or size < 0:
                    raise RuntimeError(
                        f"S3 checkpoint object has no valid size: {name}"
                    )
                normalized = {"size_bytes": size}
                for source, destination in (
                    ("ETag", "etag"),
                    ("ChecksumSHA256", "checksum_sha256"),
                ):
                    if source in raw_record:
                        value = raw_record[source]
                        if not isinstance(value, str) or not value.strip('"'):
                            raise RuntimeError(
                                f"S3 checkpoint object has invalid {source}: {name}"
                            )
                        normalized[destination] = value.strip('"')
                records[relative] = normalized
                if len(records) > _S3_INVENTORY_MAX_OBJECTS:
                    raise RuntimeError(
                        "S3 checkpoint inventory exceeded its object limit"
                    )
            if not is_truncated:
                break
            next_token = response.get("NextContinuationToken")
            if not isinstance(next_token, str) or not next_token:
                raise RuntimeError(
                    "truncated S3 checkpoint inventory has no continuation token"
                )
            if next_token in seen_tokens:
                raise RuntimeError(
                    "S3 checkpoint inventory repeated a continuation token"
                )
            seen_tokens.add(next_token)
            continuation_token = next_token
    except BaseException as error:
        primary_error = error
        raise
    finally:
        try:
            client.close()
        except BaseException as close_error:
            if primary_error is not None:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        f"failed to close S3 inventory client: {close_error!r}"
                    )
            else:
                raise
    return dict(sorted(records.items()))


def _wait_for_stable_exact_inventory(
    root: str,
    expected_names: set[str],
    *,
    error_prefix: str,
    initial_inventory: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    stable_inventory: dict[str, dict[str, Any]] | None = None
    stable_reads = 0
    files = initial_inventory
    while True:
        if files is None:
            files = _inventory(root)
        missing = expected_names - set(files)
        extra = set(files) - expected_names
        if extra:
            raise RuntimeError(
                f"{error_prefix}: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        if not missing:
            if files == stable_inventory:
                stable_reads += 1
            else:
                stable_inventory = files
                stable_reads = 1
            if stable_reads >= _S3_CHECKPOINT_STABLE_INVENTORY_READS:
                return files
        else:
            stable_inventory = None
            stable_reads = 0
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"{error_prefix}: missing={sorted(missing)}, extra={sorted(extra)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
        files = None


def _require_dcp_object_identities(
    files: dict[str, dict[str, Any]], names: set[str]
) -> None:
    for name in names:
        record = files.get(name)
        if not isinstance(record, dict) or record.get("size_bytes", 0) <= 0:
            raise RuntimeError(f"S3 DCP object is missing or empty: {name}")
        etag = record.get("etag")
        if not isinstance(etag, str) or not etag:
            raise RuntimeError(f"S3 DCP object has no stable ETag: {name}")


def _is_transient_s3_error(error: Exception) -> bool:
    current: BaseException | None = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if type(current).__name__ in _TRANSIENT_S3_ERROR_NAMES:
            return True
        response = getattr(current, "response", None)
        if isinstance(response, dict):
            details = response.get("Error", {})
            code = details.get("Code") if isinstance(details, dict) else None
            metadata = response.get("ResponseMetadata", {})
            status = (
                metadata.get("HTTPStatusCode")
                if isinstance(metadata, dict)
                else None
            )
            if code in {
                "InternalError",
                "InternalServerError",
                "PriorRequestNotComplete",
                "RequestTimeout",
                "RequestTimeoutException",
                "ServiceUnavailable",
                "SlowDown",
                "Throttling",
                "ThrottlingException",
            } or status in {429, 500, 502, 503, 504}:
                return True
        current = current.__cause__ or current.__context__
    return False


def require_empty_s3_checkpoint_prefix(uri: str) -> None:
    objects = _inventory(uri)
    if objects:
        raise FileExistsError(
            f"S3 checkpoint prefix is not empty: {uri} ({len(objects)} objects)"
        )


def _canonical_json(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def _strict_json_object(payload: bytes, *, source: str) -> dict[str, Any]:
    def reject_duplicate_keys(
        pairs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key in {source}: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(payload, object_pairs_hook=reject_duplicate_keys)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON object: {source}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON payload must be an object: {source}")
    return value


def read_s3_json(uri: str) -> dict[str, Any]:
    source = validate_s3_checkpoint_uri(uri)
    filesystem, path = _url_to_fs(source)
    try:
        payload = filesystem.cat_file(path)
    except FileNotFoundError:
        raise FileNotFoundError(f"S3 JSON object does not exist: {source}") from None
    return _strict_json_object(payload, source=source)


def write_s3_json_exclusive(uri: str, value: dict[str, Any]) -> str:
    destination = validate_s3_checkpoint_uri(uri)
    filesystem, path = _url_to_fs(destination)
    payload = _canonical_json(value)
    try:
        filesystem.pipe_file(path, payload, mode="create")
    except FileExistsError:
        raise
    except OSError as error:
        if filesystem.exists(path):
            raise FileExistsError(f"S3 object already exists: {destination}") from error
        raise
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _put_s3_file_exclusive(source: Path, destination: str) -> None:
    filesystem, path = _url_to_fs(validate_s3_checkpoint_uri(destination))
    if filesystem.exists(path):
        raise FileExistsError(f"S3 object already exists: {destination}")
    try:
        filesystem.put_file(
            str(source),
            path,
            mode="create",
            chunksize=_S3_CODE_UPLOAD_CHUNK_BYTES,
            max_concurrency=_S3_CODE_UPLOAD_MAX_CONCURRENCY,
        )
    except OSError as error:
        if filesystem.exists(path):
            raise FileExistsError(
                f"S3 object already exists: {destination}"
            ) from error
        raise


def publish_s3_code_provenance(
    provenance_uri: str,
    *,
    code_bundle_path: str | Path,
    launch_contract: dict[str, Any],
    resolved_config: dict[str, Any],
    source_repositories: dict[str, Any],
    submission_id: str,
    workflow_id: str,
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """Publish one create-once code and launch boundary before Ray submission."""

    root = validate_s3_checkpoint_uri(provenance_uri)
    if not all(
        isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", value)
        for value in (submission_id, workflow_id)
    ):
        raise ValueError("provenance submission and workflow IDs must be safe IDs")
    bundle = Path(code_bundle_path).absolute()
    if (
        not bundle.is_file()
        or bundle.is_symlink()
        or bundle.resolve(strict=True) != bundle
    ):
        raise ValueError("code bundle must be a physical regular file")
    require_empty_s3_checkpoint_prefix(root)

    payloads = {
        "launch_contract.json": _canonical_json(launch_contract),
        "resolved_config.json": _canonical_json(resolved_config),
        "source_repositories.json": _canonical_json(source_repositories),
    }
    identities = {}
    bundle_sha256, bundle_size = _sha256_file(bundle)
    identities["code_bundle.zip"] = {
        "sha256": bundle_sha256,
        "size_bytes": bundle_size,
    }
    _put_s3_file_exclusive(
        bundle, join_checkpoint_path(root, "code_bundle.zip")
    )
    for name, payload in payloads.items():
        identities[name] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
        write_s3_json_exclusive(
            join_checkpoint_path(root, name),
            _strict_json_object(payload, source=name),
        )

    expected_data_names = set(_CODE_PROVENANCE_DATA_NAMES)
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        observed = _inventory(root)
        missing = expected_data_names - set(observed)
        extra = set(observed) - expected_data_names
        if not missing and not extra:
            break
        if extra or time.monotonic() >= deadline:
            raise RuntimeError(
                "S3 code-provenance data inventory mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
    for name, identity in identities.items():
        record = observed[name]
        if record["size_bytes"] != identity["size_bytes"]:
            raise RuntimeError(f"S3 code-provenance object size mismatch: {name}")
        for key in ("etag", "checksum_sha256"):
            if key in record:
                identity[key] = record[key]

    manifest = {
        "files": identities,
        "format": "rlinf_s3_code_provenance",
        "format_version": 1,
        "inputs": inputs,
        "submission_id": submission_id,
        "workflow_id": workflow_id,
    }
    manifest_uri = join_checkpoint_path(root, _CODE_PROVENANCE_MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "file_count": len(_CODE_PROVENANCE_DATA_NAMES),
        "format": "rlinf_s3_code_provenance_complete",
        "format_version": 1,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
        "submission_id": submission_id,
        "workflow_id": workflow_id,
    }
    complete_uri = join_checkpoint_path(root, _CODE_PROVENANCE_COMPLETE_NAME)
    write_s3_json_exclusive(complete_uri, complete)
    return validate_s3_code_provenance(root)


def validate_s3_code_provenance(provenance_uri: str) -> dict[str, Any]:
    """Validate one immutable code boundary without rereading its large bundle."""

    root = validate_s3_checkpoint_uri(provenance_uri)
    expected_names = {
        *_CODE_PROVENANCE_DATA_NAMES,
        _CODE_PROVENANCE_MANIFEST_NAME,
        _CODE_PROVENANCE_COMPLETE_NAME,
    }
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        files = _inventory(root)
        missing = expected_names - set(files)
        extra = set(files) - expected_names
        if not missing and not extra:
            break
        if extra or time.monotonic() >= deadline:
            raise RuntimeError(
                "S3 code-provenance sealed inventory mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
    manifest_uri = join_checkpoint_path(root, _CODE_PROVENANCE_MANIFEST_NAME)
    complete_uri = join_checkpoint_path(root, _CODE_PROVENANCE_COMPLETE_NAME)
    filesystem, manifest_path = _url_to_fs(manifest_uri)
    manifest_payload = filesystem.cat_file(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    manifest = _strict_json_object(manifest_payload, source=manifest_uri)
    complete = read_s3_json(complete_uri)

    if set(manifest) != {
        "files",
        "format",
        "format_version",
        "inputs",
        "submission_id",
        "workflow_id",
    }:
        raise RuntimeError("S3 code-provenance manifest schema mismatch")
    if (
        manifest["format"] != "rlinf_s3_code_provenance"
        or manifest["format_version"] != 1
        or not isinstance(manifest["inputs"], dict)
        or not isinstance(manifest["files"], dict)
        or set(manifest["files"]) != set(_CODE_PROVENANCE_DATA_NAMES)
    ):
        raise RuntimeError("S3 code-provenance manifest metadata mismatch")
    for name, identity in manifest["files"].items():
        if (
            not isinstance(identity, dict)
            or not isinstance(identity.get("sha256"), str)
            or len(identity["sha256"]) != 64
            or type(identity.get("size_bytes")) is not int
            or identity["size_bytes"] <= 0
            or files[name]["size_bytes"] != identity["size_bytes"]
        ):
            raise RuntimeError(
                f"S3 code-provenance object identity mismatch: {name}"
            )
        for key in ("etag", "checksum_sha256"):
            if key in identity and files[name].get(key) != identity[key]:
                raise RuntimeError(
                    f"S3 code-provenance immutable identity mismatch: {name}"
                )
        if name != "code_bundle.zip":
            object_uri = join_checkpoint_path(root, name)
            object_filesystem, object_path = _url_to_fs(object_uri)
            payload = object_filesystem.cat_file(object_path)
            if hashlib.sha256(payload).hexdigest() != identity["sha256"]:
                raise RuntimeError(
                    f"S3 code-provenance object SHA-256 mismatch: {name}"
                )

    expected_complete_keys = {
        "file_count",
        "format",
        "format_version",
        "manifest_sha256",
        "status",
        "submission_id",
        "workflow_id",
    }
    if set(complete) != expected_complete_keys or (
        complete["format"] != "rlinf_s3_code_provenance_complete"
        or complete["format_version"] != 1
        or complete["status"] != "complete"
        or complete["file_count"] != len(_CODE_PROVENANCE_DATA_NAMES)
        or complete["manifest_sha256"] != manifest_sha256
        or complete["submission_id"] != manifest["submission_id"]
        or complete["workflow_id"] != manifest["workflow_id"]
    ):
        raise RuntimeError("S3 code-provenance CODE_COMPLETE identity mismatch")
    return {
        "complete_uri": complete_uri,
        "manifest_sha256": manifest_sha256,
        "manifest_uri": manifest_uri,
        "provenance_uri": root,
        "submission_id": manifest["submission_id"],
        "workflow_id": manifest["workflow_id"],
    }


def claim_s3_checkpoint_run(run_uri: str, *, owner_id: str) -> dict[str, str]:
    """Atomically reserve one otherwise-empty S3 run prefix."""

    root = validate_s3_checkpoint_uri(run_uri)
    if not isinstance(owner_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+", owner_id
    ):
        raise ValueError("checkpoint owner ID must be one safe path component")
    require_empty_s3_checkpoint_prefix(root)
    owner_uri = join_checkpoint_path(root, _RUN_OWNER_NAME)
    payload = {
        "format": "rlinf_s3_checkpoint_run_owner",
        "format_version": 1,
        "owner_id": owner_id,
        "run_uri": root,
    }
    sha256 = write_s3_json_exclusive(owner_uri, payload)
    if read_s3_json(owner_uri) != payload:
        raise RuntimeError("S3 checkpoint run-owner readback mismatch")
    return {"owner_uri": owner_uri, "owner_sha256": sha256}


@contextmanager
def open_s3_checkpoint_file_exclusive(
    uri: str,
) -> Generator[IO[bytes], None, None]:
    destination = validate_s3_checkpoint_uri(uri)
    filesystem, path = _url_to_fs(destination)
    if filesystem.exists(path):
        raise FileExistsError(f"S3 object already exists: {destination}")
    with filesystem.open(path, "xb", block_size=64 * 1024 * 1024) as stream:
        yield stream


@contextmanager
def _open_s3_stream(uri: str) -> Generator[IO[bytes], None, None]:
    source = validate_s3_checkpoint_uri(uri)
    filesystem, path = _url_to_fs(source)
    with filesystem.open(
        path,
        "rb",
        block_size=_S3_READ_BLOCK_SIZE,
        cache_type="none",
    ) as stream:
        yield stream


def _sha256_s3_object(uri: str) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with _open_s3_stream(uri) as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def _copy_local_file_to_s3_exclusive(
    source_path: Path,
    destination_uri: str,
    *,
    timing_callback=None,
) -> dict[str, Any]:
    started = time.monotonic()
    if not source_path.is_file():
        raise ValueError(f"policy config source is not a file: {source_path}")
    digest = hashlib.sha256()
    size = 0
    with source_path.open("rb") as input_stream:
        with open_s3_checkpoint_file_exclusive(destination_uri) as output_stream:
            for chunk in iter(lambda: input_stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
                output_stream.write(chunk)
    if size <= 0:
        raise RuntimeError(f"policy config source is empty: {source_path}")
    if timing_callback is not None:
        timing_callback("snapshot_stream_upload", time.monotonic() - started)
    started = time.monotonic()
    remote_sha256, remote_size = _sha256_s3_object(destination_uri)
    if timing_callback is not None:
        timing_callback("snapshot_remote_readback", time.monotonic() - started)
    if remote_size != size or remote_sha256 != digest.hexdigest():
        raise RuntimeError("uploaded policy config identity mismatch")
    return {"sha256": digest.hexdigest(), "size_bytes": size}


def _validate_eval_contract(contract: str) -> str:
    if contract not in {"rlinf", "groot_n2"}:
        raise ValueError("eval-weight contract must be rlinf or groot_n2")
    return contract


def _eval_contract_formats(contract: str) -> tuple[str, str, set[str], int]:
    contract = _validate_eval_contract(contract)
    if contract == "groot_n2":
        return (
            "groot_s3_eval_weights",
            "groot_s3_eval_weights_complete",
            {"raw_model"},
            9,
        )
    return (
        "rlinf_s3_eval_weights",
        "rlinf_s3_eval_weights_complete",
        {"raw_actor", "ema"},
        8,
    )


def _require_step_artifact_uri(
    uri: str,
    *,
    directory: str,
    global_step: int,
    step_digits: int,
) -> str:
    root = validate_s3_checkpoint_uri(uri)
    expected_suffix = f"/{directory}/iter_{global_step:0{step_digits}d}"
    if not root.endswith(expected_suffix):
        raise RuntimeError(
            f"S3 artifact path must end in {expected_suffix!r}: {root}"
        )
    return root


def _require_legacy_policy_checkpoint_uri(
    uri: str,
    *,
    global_step: int,
) -> str:
    root = validate_s3_checkpoint_uri(uri)
    expected_suffix = f"/checkpoint-{global_step}"
    if not root.endswith(expected_suffix):
        raise RuntimeError(
            f"S3 legacy policy checkpoint path must end in {expected_suffix!r}: {root}"
        )
    return root


def _validate_initializer_identity(
    *, sha256: str, size_bytes: int, key_count: int
) -> None:
    if (
        not isinstance(sha256, str)
        or len(sha256) != 64
        or any(character not in "0123456789abcdef" for character in sha256)
    ):
        raise ValueError("initializer SHA-256 must be lowercase hexadecimal")
    if type(size_bytes) is not int or size_bytes <= 0:
        raise ValueError("initializer size must be a positive integer")
    if type(key_count) is not int or key_count <= 0:
        raise ValueError("initializer key count must be a positive integer")


def _initializer_prefix(initializer_uri: str) -> tuple[str, str]:
    uri = validate_s3_checkpoint_uri(initializer_uri)
    prefix, separator, name = uri.rpartition("/")
    if not separator or name != "full_weights.pt":
        raise ValueError("initializer URI must end in /full_weights.pt")
    return prefix, name


def validate_s3_initializer(
    initializer_uri: str,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    expected_key_count: int,
    expected_etag: str | None = None,
    verify_sha256: bool,
    load_metadata: bool,
) -> dict[str, Any]:
    """Validate a sealed initializer without materializing it on local disk."""

    _validate_initializer_identity(
        sha256=expected_sha256,
        size_bytes=expected_size_bytes,
        key_count=expected_key_count,
    )
    uri = validate_s3_checkpoint_uri(initializer_uri)
    prefix, object_name = _initializer_prefix(uri)
    manifest_uri = join_checkpoint_path(prefix, _INITIALIZER_MANIFEST_NAME)
    files = _inventory(prefix)
    expected_names = {object_name, _INITIALIZER_MANIFEST_NAME}
    if set(files) != expected_names:
        raise RuntimeError(
            "S3 initializer inventory mismatch: "
            f"missing={sorted(expected_names - set(files))}, "
            f"extra={sorted(set(files) - expected_names)}"
        )
    if files[object_name]["size_bytes"] != expected_size_bytes:
        raise RuntimeError("S3 initializer object size mismatch")
    observed_etag = files[object_name].get("etag")
    if expected_etag is not None:
        normalized_etag = str(expected_etag).strip('"')
        if not normalized_etag:
            raise ValueError("initializer ETag must be nonempty")
        if observed_etag != normalized_etag:
            raise RuntimeError(
                "S3 initializer object ETag mismatch: "
                f"{observed_etag!r} != {normalized_etag!r}"
            )

    manifest = read_s3_json(manifest_uri)
    expected_manifest = {
        "format": "rlinf_s3_initializer",
        "format_version": 1,
        "key_count": expected_key_count,
        "object_name": object_name,
        "sha256": expected_sha256,
        "size_bytes": expected_size_bytes,
    }
    if manifest != expected_manifest:
        raise RuntimeError("S3 initializer manifest identity mismatch")

    if verify_sha256:
        observed_sha256, observed_size = _sha256_s3_object(uri)
        if observed_size != expected_size_bytes:
            raise RuntimeError("S3 initializer streamed size mismatch")
        if observed_sha256 != expected_sha256:
            raise RuntimeError("S3 initializer streamed SHA-256 mismatch")

    observed_key_count = None
    if load_metadata:
        import torch

        with _open_s3_stream(uri) as stream:
            state_dict = torch.load(
                stream,
                map_location="meta",
                weights_only=True,
            )
        if not isinstance(state_dict, dict):
            raise RuntimeError("S3 initializer payload must be a dictionary")
        if any(not isinstance(key, str) for key in state_dict):
            raise RuntimeError("S3 initializer keys must be strings")
        observed_key_count = len(state_dict)
        if observed_key_count != expected_key_count:
            raise RuntimeError("S3 initializer key-count mismatch")

    return {
        "key_count": expected_key_count,
        "manifest_uri": manifest_uri,
        "path": uri,
        "sha256": expected_sha256,
        "size": expected_size_bytes,
        "etag": observed_etag,
        "streamed_sha256_verified": bool(verify_sha256),
        "torch_metadata_verified": bool(load_metadata),
        "observed_key_count": observed_key_count,
    }


def _validate_node_local_cache_root(cache_root: str | Path) -> Path:
    root = Path(cache_root)
    if (
        not root.is_absolute()
        or root == Path("/tmp")
        or root != Path(os.path.abspath(root))
    ):
        raise ValueError("initializer cache root must be a directory below /tmp")
    try:
        root.relative_to("/tmp")
    except ValueError:
        raise ValueError("initializer cache root must be below /tmp") from None
    current = Path("/tmp")
    for component in root.relative_to("/tmp").parts:
        current /= component
        if current.exists() and current.is_symlink():
            raise RuntimeError(f"initializer cache path cannot be a symlink: {current}")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError("initializer cache root is not a nonsymlink directory")
    return root


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_local_json_atomic(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(_canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        os.close(descriptor)
        if temporary.exists():
            temporary.unlink()


def _validate_local_initializer_file(path: Path, expected_size_bytes: int) -> None:
    if path.is_symlink():
        raise RuntimeError("node-local initializer cannot be a symlink")
    try:
        metadata = path.stat()
    except FileNotFoundError:
        raise RuntimeError("node-local initializer is missing") from None
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError("node-local initializer must be a regular file")
    if metadata.st_size != expected_size_bytes:
        raise RuntimeError("node-local initializer size mismatch")


def _wait_for_local_initializer(
    ready_path: Path,
    error_path: Path,
    *,
    expected_size_bytes: int,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    while True:
        if error_path.is_file():
            error = _strict_json_object(error_path.read_bytes(), source=str(error_path))
            raise RuntimeError(
                "node-local initializer leader failed: "
                f"{error.get('error_type')}: {error.get('message')}"
            )
        if ready_path.exists() or ready_path.is_symlink():
            _validate_local_initializer_file(ready_path, expected_size_bytes)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError("timed out waiting for node-local initializer")
        time.sleep(0.1)


def load_s3_torch_state_dict_node_local(
    initializer_uri: str,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    expected_key_count: int,
    expected_etag: str,
    local_rank: int,
    local_world_size: int,
    cache_scope: str,
    local_barrier: Callable[[], None],
    map_location: str = "cpu",
    cache_root: str | Path,
    wait_timeout_seconds: float = 1800.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load one replicated initializer through a single node-local S3 download."""

    _validate_initializer_identity(
        sha256=expected_sha256,
        size_bytes=expected_size_bytes,
        key_count=expected_key_count,
    )
    if (
        type(local_rank) is not int
        or type(local_world_size) is not int
        or local_world_size <= 0
        or local_rank not in range(local_world_size)
    ):
        raise ValueError("invalid node-local rank geometry")
    if not callable(local_barrier):
        raise TypeError("local_barrier must be callable")
    if not isinstance(cache_scope, str) or not _LOCAL_INITIALIZER_SCOPE.fullmatch(
        cache_scope
    ):
        raise ValueError("initializer cache scope contains unsafe characters")
    if not isinstance(expected_etag, str) or not expected_etag.strip('"'):
        raise ValueError("initializer ETag must be nonempty")
    if not isinstance(wait_timeout_seconds, (int, float)) or wait_timeout_seconds <= 0:
        raise ValueError("initializer wait timeout must be positive")

    uri = validate_s3_checkpoint_uri(initializer_uri)
    normalized_etag = expected_etag.strip('"')
    root = _validate_node_local_cache_root(cache_root)
    identity = hashlib.sha256(f"{uri}\0{normalized_etag}".encode()).hexdigest()[:16]
    attempt_dir = root / f"{cache_scope}-{identity}"
    attempt_dir.mkdir(mode=0o700, exist_ok=True)
    if attempt_dir.is_symlink() or not attempt_dir.is_dir():
        raise RuntimeError("initializer cache attempt path is unsafe")

    ready_path = attempt_dir / "full_weights.pt"
    lock_path = attempt_dir / "download.lock"
    download_error_path = attempt_dir / "download.error.json"
    download_receipt_path = attempt_dir / "download.receipt.json"
    status_path = attempt_dir / f"rank-{local_rank}.json"
    leader_downloaded = False
    download_receipt: dict[str, Any] | None = None
    lock_descriptor: int | None = None
    partial_path: Path | None = None
    download_error: BaseException | None = None

    if local_rank == 0:
        try:
            lock_descriptor = os.open(
                lock_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            fcntl.flock(lock_descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(lock_descriptor, f"pid={os.getpid()}\n".encode())
            os.fsync(lock_descriptor)
            _fsync_directory(attempt_dir)
            validate_s3_initializer(
                uri,
                expected_sha256=expected_sha256,
                expected_size_bytes=expected_size_bytes,
                expected_key_count=expected_key_count,
                expected_etag=normalized_etag,
                verify_sha256=False,
                load_metadata=False,
            )
            headroom = max(1024**3, expected_size_bytes // 10)
            if shutil.disk_usage(attempt_dir).free < expected_size_bytes + headroom:
                raise RuntimeError("insufficient node-local /tmp space for initializer")
            partial_path = attempt_dir / (
                f"full_weights.pt.{os.getpid()}.{uuid.uuid4().hex}.partial"
            )
            output_descriptor = os.open(
                partial_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            try:
                download_receipt = download_s3_file_ranged(
                    uri,
                    output_descriptor,
                    expected_size_bytes=expected_size_bytes,
                    expected_etag=normalized_etag,
                    concurrency=S3_DOWNLOAD_CONCURRENCY,
                    part_size_bytes=S3_TRANSFER_PART_SIZE_BYTES,
                )
            finally:
                os.close(output_descriptor)
            validate_s3_initializer(
                uri,
                expected_sha256=expected_sha256,
                expected_size_bytes=expected_size_bytes,
                expected_key_count=expected_key_count,
                expected_etag=normalized_etag,
                verify_sha256=False,
                load_metadata=False,
            )
            import torch

            gate_state = torch.load(
                partial_path,
                map_location="meta",
                weights_only=True,
            )
            if not isinstance(gate_state, dict):
                raise RuntimeError("S3 initializer payload must be a dictionary")
            if len(gate_state) != expected_key_count:
                raise RuntimeError("S3 initializer key-count mismatch before rename")
            if any(not isinstance(key, str) for key in gate_state):
                raise RuntimeError("S3 initializer keys must be strings")
            if any(not torch.is_tensor(value) for value in gate_state.values()):
                raise RuntimeError("S3 initializer values must be tensors")
            del gate_state
            _write_local_json_atomic(download_receipt_path, download_receipt)
            os.chmod(partial_path, 0o400)
            os.replace(partial_path, ready_path)
            partial_path = None
            _fsync_directory(attempt_dir)
            leader_downloaded = True
        except BaseException as error:
            download_error = error
            if partial_path is not None and partial_path.exists():
                partial_path.unlink()
            _write_local_json_atomic(
                download_error_path,
                {"error_type": type(error).__name__, "message": str(error)},
            )

    state_dict: dict[str, Any] | None = None
    load_error: BaseException | None = None
    try:
        if download_error is not None:
            raise download_error
        _wait_for_local_initializer(
            ready_path,
            download_error_path,
            expected_size_bytes=expected_size_bytes,
            timeout_seconds=float(wait_timeout_seconds),
        )
        import torch

        state_dict = torch.load(
            ready_path,
            map_location=map_location,
            weights_only=True,
        )
        if not isinstance(state_dict, dict):
            raise RuntimeError("S3 initializer payload must be a dictionary")
        if len(state_dict) != expected_key_count:
            raise RuntimeError("S3 initializer key-count mismatch during local load")
        if any(not isinstance(key, str) for key in state_dict):
            raise RuntimeError("S3 initializer keys must be strings")
        if any(not torch.is_tensor(value) for value in state_dict.values()):
            raise RuntimeError("S3 initializer values must be tensors")
        download_receipt = _strict_json_object(
            download_receipt_path.read_bytes(), source=str(download_receipt_path)
        )
    except BaseException as error:
        load_error = error

    _write_local_json_atomic(
        status_path,
        {
            "error_type": None if load_error is None else type(load_error).__name__,
            "local_rank": local_rank,
            "status": "loaded" if load_error is None else "failed",
        },
    )
    local_barrier()

    statuses: list[dict[str, Any]] = []
    for rank in range(local_world_size):
        rank_path = attempt_dir / f"rank-{rank}.json"
        if not rank_path.is_file():
            statuses.append({"local_rank": rank, "status": "missing"})
        else:
            statuses.append(
                _strict_json_object(rank_path.read_bytes(), source=str(rank_path))
            )
    group_loaded = all(status.get("status") == "loaded" for status in statuses)
    local_barrier()

    cleanup_error: BaseException | None = None
    if local_rank == 0:
        try:
            if lock_descriptor is not None:
                fcntl.flock(lock_descriptor, fcntl.LOCK_UN)
                os.close(lock_descriptor)
                lock_descriptor = None
            expected_names = {
                "download.lock",
                "download.error.json",
                "download.receipt.json",
                "full_weights.pt",
                *(f"rank-{rank}.json" for rank in range(local_world_size)),
            }
            for entry in attempt_dir.iterdir():
                if entry.name not in expected_names and not entry.name.endswith(
                    ".partial"
                ):
                    raise RuntimeError(
                        f"unexpected node-local initializer cache entry: {entry.name}"
                    )
                if entry.is_dir() and not entry.is_symlink():
                    raise RuntimeError(
                        f"unexpected node-local initializer cache directory: {entry.name}"
                    )
                entry.unlink()
            attempt_dir.rmdir()
            _fsync_directory(root)
        except BaseException as error:
            cleanup_error = error
            if lock_descriptor is not None:
                os.close(lock_descriptor)
                lock_descriptor = None
    local_barrier()

    cache_cleaned = not attempt_dir.exists() and not attempt_dir.is_symlink()
    if cleanup_error is not None:
        raise RuntimeError("node-local initializer cleanup failed") from cleanup_error
    if not cache_cleaned:
        raise RuntimeError("node-local initializer cache was not cleaned")
    if load_error is not None:
        raise load_error
    if not group_loaded:
        raise RuntimeError(f"node-local initializer rank load failed: {statuses}")
    if state_dict is None:
        raise AssertionError("node-local initializer state dict is unavailable")
    if download_receipt is None:
        raise AssertionError("node-local initializer download receipt is unavailable")

    return state_dict, {
        "cache_cleaned": True,
        "cache_scope": cache_scope,
        "downloaded_by_local_leader": leader_downloaded,
        "etag": normalized_etag,
        "key_count": len(state_dict),
        "local_rank": local_rank,
        "local_world_size": local_world_size,
        "map_location": map_location,
        "observed_key_count": len(state_dict),
        "path": uri,
        "runtime_sha256_verified": False,
        "size": expected_size_bytes,
        "torch_metadata_verified": True,
        "transfer": download_receipt,
        "transport": "node_local_ranged_download",
        "weights_only": True,
    }


def publish_s3_initializer(
    source_path: str | Path,
    initializer_uri: str,
    *,
    expected_sha256: str,
    expected_size_bytes: int,
    expected_key_count: int,
) -> dict[str, Any]:
    """Publish and seal one initializer using create-only S3 writes."""

    _validate_initializer_identity(
        sha256=expected_sha256,
        size_bytes=expected_size_bytes,
        key_count=expected_key_count,
    )
    source = Path(source_path)
    if not source.is_absolute() or source.is_symlink() or not source.is_file():
        raise ValueError("initializer source must be an absolute nonsymlink file")
    source = source.resolve(strict=True)
    if source.stat().st_size != expected_size_bytes:
        raise RuntimeError("initializer source size mismatch")
    source_digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            source_digest.update(chunk)
    if source_digest.hexdigest() != expected_sha256:
        raise RuntimeError("initializer source SHA-256 mismatch")

    import torch

    source_state = torch.load(source, map_location="meta", weights_only=True)
    if (
        not isinstance(source_state, dict)
        or len(source_state) != expected_key_count
        or any(not isinstance(key, str) for key in source_state)
    ):
        raise RuntimeError("initializer source key-count metadata mismatch")
    del source_state

    uri = validate_s3_checkpoint_uri(initializer_uri)
    prefix, object_name = _initializer_prefix(uri)
    require_empty_s3_checkpoint_prefix(prefix)
    copied_digest = hashlib.sha256()
    copied_size = 0
    with source.open("rb") as input_stream:
        with open_s3_checkpoint_file_exclusive(uri) as output_stream:
            for chunk in iter(lambda: input_stream.read(8 * 1024 * 1024), b""):
                copied_digest.update(chunk)
                copied_size += len(chunk)
                output_stream.write(chunk)
    if (
        copied_size != expected_size_bytes
        or copied_digest.hexdigest() != expected_sha256
    ):
        raise RuntimeError("initializer upload stream identity mismatch")

    remote_sha256, remote_size = _sha256_s3_object(uri)
    if remote_size != expected_size_bytes or remote_sha256 != expected_sha256:
        raise RuntimeError("uploaded S3 initializer identity mismatch")
    with _open_s3_stream(uri) as stream:
        remote_state = torch.load(stream, map_location="meta", weights_only=True)
    if (
        not isinstance(remote_state, dict)
        or len(remote_state) != expected_key_count
        or any(not isinstance(key, str) for key in remote_state)
    ):
        raise RuntimeError("uploaded S3 initializer key-count mismatch")
    del remote_state

    manifest = {
        "format": "rlinf_s3_initializer",
        "format_version": 1,
        "key_count": expected_key_count,
        "object_name": object_name,
        "sha256": expected_sha256,
        "size_bytes": expected_size_bytes,
    }
    write_s3_json_exclusive(
        join_checkpoint_path(prefix, _INITIALIZER_MANIFEST_NAME), manifest
    )
    receipt = validate_s3_initializer(
        uri,
        expected_sha256=expected_sha256,
        expected_size_bytes=expected_size_bytes,
        expected_key_count=expected_key_count,
        verify_sha256=False,
        load_metadata=False,
    )
    return {
        **receipt,
        "observed_key_count": expected_key_count,
        "streamed_sha256_verified": True,
        "torch_metadata_verified": True,
    }


def finalize_s3_checkpoint(
    step_uri: str,
    *,
    global_step: int,
    expected_dcp_shards: int,
) -> dict[str, Any]:
    root = validate_s3_checkpoint_uri(step_uri)
    if global_step < 0:
        raise ValueError("global_step must be nonnegative")
    if expected_dcp_shards <= 0:
        raise ValueError("expected_dcp_shards must be positive")

    metadata = "actor/dcp_checkpoint/.metadata"
    full_weights = "actor/model_state_dict/full_weights.pt"
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        files = _inventory(root)
        for marker in (_MANIFEST_NAME, _COMPLETE_NAME, _DCP_COMPLETE_NAME):
            if marker in files:
                raise FileExistsError(
                    f"S3 checkpoint marker already exists: {root}/{marker}"
                )
        shards = [name for name in files if _DCP_SHARD.fullmatch(name)]
        allowed = {
            metadata,
            full_weights,
            *shards,
            "init_state_dataset_queue.json",
            TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME,
        }
        unexpected = sorted(set(files) - allowed)
        if unexpected:
            if (
                unexpected == [_DCP_METADATA_TMP]
                and time.monotonic() < deadline
            ):
                time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
                continue
            raise RuntimeError(
                f"S3 checkpoint contains unexpected objects: {unexpected}"
            )
        expected_objects_visible = (
            metadata in files
            and full_weights in files
            and len(shards) == expected_dcp_shards
        )
        invalid_visible_object = (
            (metadata in files and files[metadata]["size_bytes"] <= 0)
            or (full_weights in files and files[full_weights]["size_bytes"] <= 0)
            or any(files[name]["size_bytes"] <= 0 for name in shards)
            or len(shards) > expected_dcp_shards
        )
        if (
            expected_objects_visible
            or invalid_visible_object
            or time.monotonic() >= deadline
        ):
            break
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)

    if metadata not in files or files[metadata]["size_bytes"] <= 0:
        raise RuntimeError("S3 checkpoint is missing nonempty DCP metadata")
    if full_weights not in files or files[full_weights]["size_bytes"] <= 0:
        raise RuntimeError("S3 checkpoint is missing nonempty full model weights")
    if len(shards) != expected_dcp_shards:
        raise RuntimeError(
            "S3 checkpoint DCP shard count mismatch: "
            f"{len(shards)} != {expected_dcp_shards}"
        )
    if any(files[name]["size_bytes"] <= 0 for name in shards):
        raise RuntimeError("S3 checkpoint contains an empty DCP shard")

    manifest = {
        "files": files,
        "format": "rlinf_s3_checkpoint",
        "format_version": 1,
        "global_step": global_step,
    }
    manifest_uri = join_checkpoint_path(root, _MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    if read_s3_json(manifest_uri) != manifest:
        raise RuntimeError("S3 checkpoint manifest readback mismatch")
    complete = {
        "dcp_shards": len(shards),
        "file_count": len(files),
        "format": "rlinf_s3_checkpoint_complete",
        "format_version": 1,
        "global_step": global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    write_s3_json_exclusive(complete_uri, complete)
    if read_s3_json(complete_uri) != complete:
        raise RuntimeError("S3 checkpoint completion readback mismatch")
    return {
        **complete,
        "checkpoint_uri": root,
        "complete_uri": complete_uri,
        "manifest_uri": manifest_uri,
    }


def finalize_s3_dcp_checkpoint(
    step_uri: str,
    *,
    global_step: int,
    expected_dcp_shards: int,
    code_provenance_uri: str | None = None,
    config_provenance: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Seal a DCP-only training checkpoint after every distributed shard is visible."""

    root = validate_s3_checkpoint_uri(step_uri)
    if global_step < 0:
        raise ValueError("global_step must be nonnegative")
    if expected_dcp_shards <= 0:
        raise ValueError("expected_dcp_shards must be positive")

    metadata = "actor/dcp_checkpoint/.metadata"
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        files = _inventory(root)
        for marker in (_MANIFEST_NAME, _COMPLETE_NAME):
            if marker in files:
                raise FileExistsError(
                    f"S3 checkpoint marker already exists: {root}/{marker}"
                )
        shards = [name for name in files if _DCP_SHARD.fullmatch(name)]
        allowed = {
            metadata,
            *shards,
            "init_state_dataset_queue.json",
            TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME,
        }
        unexpected = sorted(set(files) - allowed)
        if unexpected:
            if (
                unexpected == [_DCP_METADATA_TMP]
                and time.monotonic() < deadline
            ):
                time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
                continue
            raise RuntimeError(
                f"S3 DCP checkpoint contains unexpected objects: {unexpected}"
            )
        expected_objects_visible = (
            metadata in files and len(shards) == expected_dcp_shards
        )
        invalid_visible_object = (
            (metadata in files and files[metadata]["size_bytes"] <= 0)
            or any(files[name]["size_bytes"] <= 0 for name in shards)
            or len(shards) > expected_dcp_shards
        )
        if (
            expected_objects_visible
            or invalid_visible_object
            or time.monotonic() >= deadline
        ):
            break
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)

    if metadata not in files or files[metadata]["size_bytes"] <= 0:
        raise RuntimeError("S3 DCP checkpoint is missing nonempty metadata")
    if len(shards) != expected_dcp_shards:
        raise RuntimeError(
            "S3 DCP checkpoint shard count mismatch: "
            f"{len(shards)} != {expected_dcp_shards}"
        )
    if any(files[name]["size_bytes"] <= 0 for name in shards):
        raise RuntimeError("S3 DCP checkpoint contains an empty shard")
    dcp_objects = {metadata, *shards}
    _require_dcp_object_identities(files, dcp_objects)
    files = _wait_for_stable_exact_inventory(
        root,
        set(files),
        error_prefix="S3 DCP pre-manifest inventory did not stabilize",
        initial_inventory=files,
    )
    _require_dcp_object_identities(files, dcp_objects)

    provenance = None
    if code_provenance_uri is not None:
        receipt = validate_s3_code_provenance(code_provenance_uri)
        provenance = {
            "complete_uri": receipt["complete_uri"],
            "manifest_sha256": receipt["manifest_sha256"],
            "provenance_uri": receipt["provenance_uri"],
        }
    config_binding = (
        None
        if config_provenance is None
        else _validate_config_provenance(config_provenance)
    )
    if config_binding is not None and provenance is None:
        raise ValueError("checkpoint config provenance requires code provenance")
    format_version = 4 if config_binding is not None else (3 if provenance is not None else 2)
    manifest = {
        "files": files,
        "format": "rlinf_s3_dcp_checkpoint",
        "format_version": format_version,
        "global_step": global_step,
    }
    if provenance is not None:
        manifest["code_provenance"] = provenance
    if config_binding is not None:
        manifest["config_provenance"] = config_binding
    manifest_uri = join_checkpoint_path(root, _MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    if read_s3_json(manifest_uri) != manifest:
        raise RuntimeError("S3 DCP manifest readback mismatch")
    complete = {
        "dcp_shards": len(shards),
        "file_count": len(files),
        "format": "rlinf_s3_dcp_checkpoint_complete",
        "format_version": format_version,
        "global_step": global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    if config_binding is not None:
        complete["config_provenance"] = config_binding
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    complete_sha256 = write_s3_json_exclusive(complete_uri, complete)
    if read_s3_json(complete_uri) != complete:
        raise RuntimeError("S3 DCP COMPLETE readback mismatch")
    receipt = {
        **complete,
        "checkpoint_uri": root,
        "complete_sha256": complete_sha256,
        "complete_uri": complete_uri,
        "manifest_uri": manifest_uri,
    }
    if config_binding is not None:
        dcp_complete = {
            "complete": _COMPLETE_NAME,
            "complete_sha256": complete_sha256,
            "config_provenance": config_binding,
            "dcp_shards": len(shards),
            "file_count": len(files),
            "format": "rlinf_s3_dcp_completion_marker",
            "format_version": 1,
            "global_step": global_step,
            "manifest": _MANIFEST_NAME,
            "manifest_sha256": manifest_sha256,
            "status": "complete",
        }
        dcp_complete_uri = join_checkpoint_path(root, _DCP_COMPLETE_NAME)
        dcp_complete_sha256 = write_s3_json_exclusive(
            dcp_complete_uri, dcp_complete
        )
        if read_s3_json(dcp_complete_uri) != dcp_complete:
            raise RuntimeError("S3 DCP DCP_COMPLETE readback mismatch")
        receipt.update(
            {
                "dcp_complete_readback_verified": True,
                "dcp_complete_sha256": dcp_complete_sha256,
                "dcp_complete_uri": dcp_complete_uri,
            }
        )
    return receipt


def finalize_s3_eval_weights(
    output_uri: str,
    *,
    global_step: int,
    expected_key_count: int,
    expected_size_bytes: int,
    source_dcp_uri: str,
    weight_source: str,
    code_provenance_uri: str | None = None,
    expected_etag: str | None = None,
    contract: str = "rlinf",
    source_world_size: int | None = None,
) -> dict[str, Any]:
    """Seal one independently consumable BF16 safetensors export."""

    (
        manifest_format,
        complete_format,
        allowed_weight_sources,
        step_digits,
    ) = _eval_contract_formats(contract)
    root = _require_step_artifact_uri(
        output_uri,
        directory="eval_weights",
        global_step=global_step,
        step_digits=step_digits,
    )
    source = validate_s3_checkpoint_uri(source_dcp_uri)
    if global_step < 0:
        raise ValueError("global_step must be nonnegative")
    if expected_key_count <= 0:
        raise ValueError("expected_key_count must be positive")
    if expected_size_bytes <= 0:
        raise ValueError("expected_size_bytes must be positive")
    if weight_source not in allowed_weight_sources:
        expected = " or ".join(sorted(allowed_weight_sources))
        raise ValueError(f"weight_source must be {expected}")
    if contract == "groot_n2":
        if source_world_size is None or source_world_size <= 0:
            raise ValueError("groot_n2 eval weights require source_world_size")
        _require_step_artifact_uri(
            source,
            directory="checkpoints",
            global_step=global_step,
            step_digits=9,
        )
    normalized_expected_etag = (
        None if expected_etag is None else str(expected_etag).strip('"')
    )
    if expected_etag is not None and not normalized_expected_etag:
        raise ValueError("eval-weight ETag must be nonempty")

    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    multipart_owner_name = (
        f"{_EVAL_WEIGHTS_FILE_NAME}.dreamrl-multipart-owner"
    )
    while True:
        files = _inventory(root)
        for marker in (_EVAL_WEIGHTS_MANIFEST_NAME, _COMPLETE_NAME):
            if marker in files:
                raise FileExistsError(
                    f"S3 eval-weights marker already exists: {root}/{marker}"
                )
        observed = set(files)
        if observed == {_EVAL_WEIGHTS_FILE_NAME}:
            break
        pending_names = {_EVAL_WEIGHTS_FILE_NAME, multipart_owner_name}
        if (
            not observed.issubset(pending_names)
            or time.monotonic() >= deadline
        ):
            raise RuntimeError(
                f"S3 eval-weights inventory mismatch: observed={sorted(files)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
    if files[_EVAL_WEIGHTS_FILE_NAME]["size_bytes"] != expected_size_bytes:
        raise RuntimeError("S3 eval-weights object size mismatch")
    if (
        normalized_expected_etag is not None
        and files[_EVAL_WEIGHTS_FILE_NAME].get("etag") != normalized_expected_etag
    ):
        raise RuntimeError("S3 eval-weights object ETag mismatch")

    provenance = None
    if code_provenance_uri is not None:
        receipt = validate_s3_code_provenance(code_provenance_uri)
        provenance = {
            "complete_uri": receipt["complete_uri"],
            "manifest_sha256": receipt["manifest_sha256"],
            "provenance_uri": receipt["provenance_uri"],
        }
    format_version = 2 if provenance is not None else 1
    manifest = {
        "dtype": "bfloat16",
        "files": files,
        "format": manifest_format,
        "format_version": format_version,
        "global_step": global_step,
        "key_count": expected_key_count,
        "source_dcp_uri": source,
        "weight_source": weight_source,
    }
    if provenance is not None:
        manifest["code_provenance"] = provenance
    if contract == "groot_n2":
        manifest["source_world_size"] = int(source_world_size)
    manifest_uri = join_checkpoint_path(root, _EVAL_WEIGHTS_MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "file_count": 1,
        "format": complete_format,
        "format_version": format_version,
        "global_step": global_step,
        "key_count": expected_key_count,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
        "weight_source": weight_source,
    }
    if contract == "groot_n2":
        complete["source_world_size"] = int(source_world_size)
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    write_s3_json_exclusive(complete_uri, complete)

    expected_names = {
        _EVAL_WEIGHTS_FILE_NAME,
        _EVAL_WEIGHTS_MANIFEST_NAME,
        _COMPLETE_NAME,
    }
    _wait_for_stable_exact_inventory(
        root,
        expected_names,
        error_prefix="S3 eval-weights post-complete inventory mismatch",
    )

    return {
        **complete,
        "complete_uri": complete_uri,
        "eval_weights_uri": root,
        "manifest_uri": manifest_uri,
        "etag": files[_EVAL_WEIGHTS_FILE_NAME].get("etag"),
    }


def finalize_s3_groot_n2_policy_configs(
    output_uri: str,
    *,
    source_config_dir: str | Path,
    global_step: int,
    source_dcp_uri: str,
    eval_weights_uri: str,
    eval_manifest_sha256: str,
    dataset_paths: Sequence[str] | None = None,
    dataset_episode_counts: Sequence[int] | None = None,
    dataset_shard_counts: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Publish the small GR00T N2 config bundle consumed by A2 direct-S3 eval."""

    root = _require_step_artifact_uri(
        output_uri,
        directory="policy_configs",
        global_step=global_step,
        step_digits=9,
    )
    source_dcp = _require_step_artifact_uri(
        source_dcp_uri,
        directory="checkpoints",
        global_step=global_step,
        step_digits=9,
    )
    eval_weights = _require_step_artifact_uri(
        eval_weights_uri,
        directory="eval_weights",
        global_step=global_step,
        step_digits=9,
    )
    if (
        not isinstance(eval_manifest_sha256, str)
        or len(eval_manifest_sha256) != 64
        or any(character not in "0123456789abcdef" for character in eval_manifest_sha256)
    ):
        raise ValueError("eval manifest SHA-256 must be lowercase hexadecimal")

    source_dir = Path(source_config_dir)
    if not source_dir.is_dir():
        raise ValueError("policy config source must be a directory")
    missing_sources = [
        name for name in GROOT_N2_POLICY_CONFIG_FILES if not (source_dir / name).is_file()
    ]
    if missing_sources:
        raise FileNotFoundError(
            f"policy config source is missing files: {missing_sources}"
        )
    config_payload = _strict_json_object(
        (source_dir / "config.json").read_bytes(),
        source=str(source_dir / "config.json"),
    )
    processor_payload = _strict_json_object(
        (source_dir / "processor_config.json").read_bytes(),
        source=str(source_dir / "processor_config.json"),
    )
    statistics_payload = _strict_json_object(
        (source_dir / "statistics.json").read_bytes(),
        source=str(source_dir / "statistics.json"),
    )
    if config_payload.get("model_type") != "GrootN2":
        raise RuntimeError("policy config model_type must be GrootN2")
    if processor_payload.get("processor_class") != "GrootN2Processor":
        raise RuntimeError("processor_config processor_class must be GrootN2Processor")
    if not statistics_payload:
        raise RuntimeError("statistics.json must contain a nonempty object")

    require_empty_s3_checkpoint_prefix(root)
    published_files: dict[str, dict[str, Any]] = {}
    for name in GROOT_N2_POLICY_CONFIG_FILES:
        published_files[name] = _copy_local_file_to_s3_exclusive(
            source_dir / name,
            join_checkpoint_path(root, name),
        )

    observed = _inventory(root)
    if set(observed) != set(GROOT_N2_POLICY_CONFIG_FILES):
        raise RuntimeError(
            "S3 policy-config inventory mismatch before manifest: "
            f"observed={sorted(observed)}"
        )
    for name, identity in published_files.items():
        if observed[name]["size_bytes"] != identity["size_bytes"]:
            raise RuntimeError("S3 policy-config object size mismatch")

    manifest: dict[str, Any] = {
        "eval_manifest_sha256": eval_manifest_sha256,
        "eval_weights_uri": eval_weights,
        "files": published_files,
        "format": "groot_n2_policy_configs",
        "format_version": 1,
        "global_step": global_step,
        "model_type": "GrootN2",
        "processor_class": "GrootN2Processor",
        "source_dcp_uri": source_dcp,
    }
    optional_sequences = {
        "dataset_paths": dataset_paths,
        "dataset_episode_counts": dataset_episode_counts,
        "dataset_shard_counts": dataset_shard_counts,
    }
    for name, value in optional_sequences.items():
        if value is not None:
            manifest[name] = list(value)

    manifest_uri = join_checkpoint_path(root, _POLICY_CONFIG_MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "file_count": len(published_files),
        "format": "groot_n2_policy_configs_complete",
        "format_version": 1,
        "global_step": global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    write_s3_json_exclusive(complete_uri, complete)

    expected_names = {
        *GROOT_N2_POLICY_CONFIG_FILES,
        _POLICY_CONFIG_MANIFEST_NAME,
        _COMPLETE_NAME,
    }
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        sealed_files = _inventory(root)
        missing = expected_names - set(sealed_files)
        extra = set(sealed_files) - expected_names
        if not missing and not extra:
            break
        if extra or time.monotonic() >= deadline:
            raise RuntimeError(
                "S3 policy-config post-complete inventory mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)

    return {
        **complete,
        "complete_uri": complete_uri,
        "manifest_uri": manifest_uri,
        "policy_configs_uri": root,
    }


def finalize_s3_groot_n2_legacy_policy_checkpoint(
    output_uri: str,
    *,
    source_config_dir: str | Path,
    global_step: int,
    source_dcp_uri: str,
    model_uri: str,
    expected_model_size_bytes: int,
    expected_model_etag: str,
    expected_key_count: int,
    weight_source: str,
) -> dict[str, Any]:
    """Seal a legacy HF-style GrootN2 checkpoint consumed by positional eval."""

    root = _require_legacy_policy_checkpoint_uri(
        output_uri,
        global_step=global_step,
    )
    source_dcp = _require_step_artifact_uri(
        source_dcp_uri,
        directory="checkpoints",
        global_step=global_step,
        step_digits=9,
    )
    model = validate_s3_checkpoint_uri(model_uri)
    if model != join_checkpoint_path(root, _LEGACY_MODEL_FILE_NAME):
        raise RuntimeError("legacy model URI must be checkpoint root/model.safetensors")
    if expected_model_size_bytes <= 0:
        raise ValueError("legacy model size must be positive")
    if expected_key_count <= 0:
        raise ValueError("legacy model key count must be positive")
    if weight_source != "raw_model":
        raise ValueError("legacy GrootN2 checkpoint requires raw_model weights")

    source_dir = Path(source_config_dir)
    if not source_dir.is_dir():
        raise ValueError("policy config source must be a directory")
    missing_sources = [
        name for name in GROOT_N2_POLICY_CONFIG_FILES if not (source_dir / name).is_file()
    ]
    if missing_sources:
        raise FileNotFoundError(
            f"policy config source is missing files: {missing_sources}"
        )
    config_payload = _strict_json_object(
        (source_dir / "config.json").read_bytes(),
        source=str(source_dir / "config.json"),
    )
    processor_payload = _strict_json_object(
        (source_dir / "processor_config.json").read_bytes(),
        source=str(source_dir / "processor_config.json"),
    )
    statistics_payload = _strict_json_object(
        (source_dir / "statistics.json").read_bytes(),
        source=str(source_dir / "statistics.json"),
    )
    if config_payload.get("model_type") != "GrootN2":
        raise RuntimeError("legacy policy config model_type must be GrootN2")
    if processor_payload.get("processor_class") != "GrootN2Processor":
        raise RuntimeError("legacy processor_config processor_class must be GrootN2Processor")
    if not statistics_payload:
        raise RuntimeError("legacy statistics.json must contain a nonempty object")

    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        files = _inventory(root)
        for marker in (_LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME, _COMPLETE_NAME):
            if marker in files:
                raise FileExistsError(
                    f"S3 legacy checkpoint marker already exists: {root}/{marker}"
                )
        observed = set(files)
        if observed == {_LEGACY_MODEL_FILE_NAME}:
            break
        if observed or time.monotonic() >= deadline:
            raise RuntimeError(
                f"S3 legacy checkpoint inventory mismatch: observed={sorted(files)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)
    model_identity = files[_LEGACY_MODEL_FILE_NAME]
    if model_identity["size_bytes"] != expected_model_size_bytes:
        raise RuntimeError("legacy model object size mismatch")
    if model_identity.get("etag") != str(expected_model_etag).strip('"'):
        raise RuntimeError("legacy model object ETag mismatch")

    published_files: dict[str, dict[str, Any]] = {
        _LEGACY_MODEL_FILE_NAME: dict(model_identity)
    }
    for name in GROOT_N2_POLICY_CONFIG_FILES:
        published_files[name] = _copy_local_file_to_s3_exclusive(
            source_dir / name,
            join_checkpoint_path(root, name),
        )

    expected_names = {
        _LEGACY_MODEL_FILE_NAME,
        *GROOT_N2_POLICY_CONFIG_FILES,
    }
    observed = _inventory(root)
    if set(observed) != expected_names:
        raise RuntimeError(
            "S3 legacy checkpoint inventory mismatch before manifest: "
            f"observed={sorted(observed)}"
        )
    for name, identity in published_files.items():
        if observed[name]["size_bytes"] != identity["size_bytes"]:
            raise RuntimeError("S3 legacy checkpoint object size mismatch")

    manifest = {
        "files": published_files,
        "format": "groot_n2_legacy_policy_checkpoint",
        "format_version": 1,
        "global_step": global_step,
        "key_count": expected_key_count,
        "model_type": "GrootN2",
        "processor_class": "GrootN2Processor",
        "source_dcp_uri": source_dcp,
        "weight_source": weight_source,
    }
    manifest_uri = join_checkpoint_path(root, _LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME)
    manifest_sha256 = write_s3_json_exclusive(manifest_uri, manifest)
    complete = {
        "file_count": len(published_files),
        "format": "groot_n2_legacy_policy_checkpoint_complete",
        "format_version": 1,
        "global_step": global_step,
        "key_count": expected_key_count,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
        "weight_source": weight_source,
    }
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    write_s3_json_exclusive(complete_uri, complete)

    expected_final_names = {
        *expected_names,
        _LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME,
        _COMPLETE_NAME,
    }
    deadline = time.monotonic() + _S3_CHECKPOINT_VISIBILITY_TIMEOUT_SECONDS
    while True:
        sealed_files = _inventory(root)
        missing = expected_final_names - set(sealed_files)
        extra = set(sealed_files) - expected_final_names
        if not missing and not extra:
            break
        if extra or time.monotonic() >= deadline:
            raise RuntimeError(
                "S3 legacy checkpoint post-complete inventory mismatch: "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        time.sleep(_S3_CHECKPOINT_VISIBILITY_POLL_SECONDS)

    return {
        **complete,
        "complete_uri": complete_uri,
        "legacy_policy_checkpoint_uri": root,
        "manifest_uri": manifest_uri,
        "model_uri": model,
    }


def validate_s3_groot_n2_legacy_policy_checkpoint(
    output_uri: str,
    *,
    expected_global_step: int,
    expected_key_count: int | None = None,
    expected_source_dcp_uri: str | None = None,
    expected_weight_source: str | None = None,
) -> dict[str, Any]:
    """Validate a sealed legacy HF-style GrootN2 checkpoint without rewriting it."""

    root = _require_legacy_policy_checkpoint_uri(
        output_uri,
        global_step=expected_global_step,
    )
    files = _inventory(root)
    data_names = {
        _LEGACY_MODEL_FILE_NAME,
        *GROOT_N2_POLICY_CONFIG_FILES,
    }
    expected_names = {
        *data_names,
        _LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME,
        _COMPLETE_NAME,
    }
    if set(files) != expected_names:
        raise RuntimeError(
            "S3 legacy checkpoint sealed inventory mismatch: "
            f"missing={sorted(expected_names - set(files))}, "
            f"extra={sorted(set(files) - expected_names)}"
        )

    manifest_uri = join_checkpoint_path(
        root,
        _LEGACY_POLICY_CHECKPOINT_MANIFEST_NAME,
    )
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    filesystem, manifest_path = _url_to_fs(manifest_uri)
    manifest_payload = filesystem.cat_file(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    manifest = _strict_json_object(manifest_payload, source=manifest_uri)
    complete = read_s3_json(complete_uri)

    expected_manifest_keys = {
        "files",
        "format",
        "format_version",
        "global_step",
        "key_count",
        "model_type",
        "processor_class",
        "source_dcp_uri",
        "weight_source",
    }
    if set(manifest) != expected_manifest_keys:
        raise RuntimeError("S3 legacy checkpoint manifest schema mismatch")
    if (
        manifest["format"] != "groot_n2_legacy_policy_checkpoint"
        or manifest["format_version"] != 1
        or manifest["global_step"] != expected_global_step
        or type(manifest["key_count"]) is not int
        or manifest["key_count"] <= 0
        or manifest["model_type"] != "GrootN2"
        or manifest["processor_class"] != "GrootN2Processor"
        or manifest["weight_source"] != "raw_model"
    ):
        raise RuntimeError("S3 legacy checkpoint manifest metadata mismatch")
    source_dcp_uri = _require_step_artifact_uri(
        manifest["source_dcp_uri"],
        directory="checkpoints",
        global_step=expected_global_step,
        step_digits=9,
    )
    manifest_files = manifest["files"]
    if not isinstance(manifest_files, dict) or set(manifest_files) != data_names:
        raise RuntimeError("S3 legacy checkpoint manifest file set mismatch")
    data_files = {name: files[name] for name in data_names}
    for name in sorted(data_names):
        manifest_record = manifest_files[name]
        observed_record = data_files[name]
        if not isinstance(manifest_record, dict):
            raise RuntimeError("S3 legacy checkpoint manifest file record is invalid")
        if name == _LEGACY_MODEL_FILE_NAME:
            if not (
                {"size_bytes", "etag"} <= set(manifest_record)
                <= {"size_bytes", "etag", "checksum_sha256"}
            ):
                raise RuntimeError(
                    "S3 legacy checkpoint model identity schema mismatch"
                )
            for identity_name in ("etag", "checksum_sha256"):
                if (
                    identity_name in manifest_record
                    and manifest_record[identity_name]
                    != observed_record.get(identity_name)
                ):
                    raise RuntimeError(
                        "S3 legacy checkpoint model identity mismatch"
                    )
        elif set(manifest_record) != {"sha256", "size_bytes"}:
            raise RuntimeError(
                "S3 legacy checkpoint config identity schema mismatch"
            )
        size_bytes = manifest_record.get("size_bytes")
        if (
            type(size_bytes) is not int
            or size_bytes <= 0
            or observed_record.get("size_bytes") != size_bytes
        ):
            raise RuntimeError("S3 legacy checkpoint object size mismatch")
        if name != _LEGACY_MODEL_FILE_NAME:
            digest, downloaded_size = _sha256_s3_object(
                join_checkpoint_path(root, name)
            )
            if (
                downloaded_size != size_bytes
                or manifest_record["sha256"] != digest
            ):
                raise RuntimeError(
                    "S3 legacy checkpoint config identity mismatch"
                )

    expected_complete_keys = {
        "file_count",
        "format",
        "format_version",
        "global_step",
        "key_count",
        "manifest_sha256",
        "status",
        "weight_source",
    }
    if set(complete) != expected_complete_keys:
        raise RuntimeError("S3 legacy checkpoint COMPLETE.json schema mismatch")
    if (
        complete["format"] != "groot_n2_legacy_policy_checkpoint_complete"
        or complete["format_version"] != 1
        or complete["status"] != "complete"
        or complete["file_count"] != len(data_files)
        or complete["global_step"] != manifest["global_step"]
        or complete["key_count"] != manifest["key_count"]
        or complete["manifest_sha256"] != manifest_sha256
        or complete["weight_source"] != manifest["weight_source"]
    ):
        raise RuntimeError("S3 legacy checkpoint COMPLETE.json identity mismatch")
    if (
        expected_key_count is not None
        and manifest["key_count"] != expected_key_count
    ):
        raise RuntimeError("S3 legacy checkpoint key count mismatch")
    if (
        expected_weight_source is not None
        and manifest["weight_source"] != expected_weight_source
    ):
        raise RuntimeError("S3 legacy checkpoint weight source mismatch")
    if expected_source_dcp_uri is not None:
        expected_source = _require_step_artifact_uri(
            expected_source_dcp_uri,
            directory="checkpoints",
            global_step=expected_global_step,
            step_digits=9,
        )
        if source_dcp_uri != expected_source:
            raise RuntimeError("S3 legacy checkpoint source DCP mismatch")

    return {
        **complete,
        "complete_uri": complete_uri,
        "legacy_policy_checkpoint_uri": root,
        "manifest_uri": manifest_uri,
        "model_etag": data_files[_LEGACY_MODEL_FILE_NAME].get("etag"),
        "model_size_bytes": data_files[_LEGACY_MODEL_FILE_NAME]["size_bytes"],
        "model_uri": join_checkpoint_path(root, _LEGACY_MODEL_FILE_NAME),
        "source_dcp_uri": source_dcp_uri,
    }


def validate_s3_checkpoint(
    step_uri: str,
    *,
    expected_dcp_shards: int,
) -> dict[str, Any]:
    """Require a sealed, complete S3 DCP checkpoint before any restore."""

    root = validate_s3_checkpoint_uri(step_uri)
    if expected_dcp_shards <= 0:
        raise ValueError("expected_dcp_shards must be positive")

    files = _inventory(root)
    if _MANIFEST_NAME not in files or _COMPLETE_NAME not in files:
        raise RuntimeError("S3 checkpoint is not sealed by manifest and COMPLETE.json")
    manifest_uri = join_checkpoint_path(root, _MANIFEST_NAME)
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    filesystem, manifest_path = _url_to_fs(manifest_uri)
    manifest_payload = filesystem.cat_file(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    manifest = _strict_json_object(manifest_payload, source=manifest_uri)
    complete = read_s3_json(complete_uri)

    legacy_combined = (
        manifest.get("format") == "rlinf_s3_checkpoint"
        and manifest.get("format_version") == 1
    )
    dcp_only_v2 = (
        manifest.get("format") == "rlinf_s3_dcp_checkpoint"
        and manifest.get("format_version") == 2
    )
    dcp_only_v3 = (
        manifest.get("format") == "rlinf_s3_dcp_checkpoint"
        and manifest.get("format_version") == 3
    )
    dcp_only_v4 = (
        manifest.get("format") == "rlinf_s3_dcp_checkpoint"
        and manifest.get("format_version") == 4
    )
    expected_manifest_keys = {"files", "format", "format_version", "global_step"}
    if dcp_only_v3 or dcp_only_v4:
        expected_manifest_keys.add("code_provenance")
    if dcp_only_v4:
        expected_manifest_keys.add("config_provenance")
    if set(manifest) != expected_manifest_keys:
        raise RuntimeError("S3 checkpoint manifest schema mismatch")
    if (
        not (legacy_combined or dcp_only_v2 or dcp_only_v3 or dcp_only_v4)
        or type(manifest["global_step"]) is not int
        or manifest["global_step"] < 0
        or not isinstance(manifest["files"], dict)
    ):
        raise RuntimeError("S3 checkpoint manifest metadata mismatch")
    expected_complete_keys = {
        "dcp_shards",
        "file_count",
        "format",
        "format_version",
        "global_step",
        "manifest_sha256",
        "status",
    }
    if dcp_only_v4:
        expected_complete_keys.add("config_provenance")
    if set(complete) != expected_complete_keys:
        raise RuntimeError("S3 checkpoint COMPLETE.json schema mismatch")
    expected_complete_format = (
        "rlinf_s3_checkpoint_complete"
        if legacy_combined
        else "rlinf_s3_dcp_checkpoint_complete"
    )
    expected_format_version = 1 if legacy_combined else manifest["format_version"]
    if (
        complete["format"] != expected_complete_format
        or complete["format_version"] != expected_format_version
        or complete["status"] != "complete"
        or complete["global_step"] != manifest["global_step"]
        or complete["manifest_sha256"] != manifest_sha256
        or complete["dcp_shards"] != expected_dcp_shards
    ):
        raise RuntimeError("S3 checkpoint COMPLETE.json identity mismatch")

    provenance = None
    if dcp_only_v3 or dcp_only_v4:
        provenance = manifest["code_provenance"]
        if not isinstance(provenance, dict) or set(provenance) != {
            "complete_uri",
            "manifest_sha256",
            "provenance_uri",
        }:
            raise RuntimeError("S3 checkpoint code-provenance binding mismatch")
        provenance_receipt = validate_s3_code_provenance(
            provenance["provenance_uri"]
        )
        if provenance != {
            "complete_uri": provenance_receipt["complete_uri"],
            "manifest_sha256": provenance_receipt["manifest_sha256"],
            "provenance_uri": provenance_receipt["provenance_uri"],
        }:
            raise RuntimeError("S3 checkpoint code-provenance identity mismatch")

    config_binding = None
    if dcp_only_v4:
        try:
            config_binding = _validate_config_provenance(
                manifest["config_provenance"]
            )
            complete_binding = _validate_config_provenance(
                complete["config_provenance"]
            )
        except ValueError as error:
            raise RuntimeError("S3 checkpoint config-provenance binding mismatch") from error
        if complete_binding != config_binding:
            raise RuntimeError("S3 checkpoint config-provenance identity mismatch")

    dcp_complete_uri = None
    dcp_complete_sha256 = None
    if dcp_only_v4:
        if _DCP_COMPLETE_NAME not in files:
            raise RuntimeError("S3 checkpoint is not sealed by DCP_COMPLETE")
        dcp_complete_uri = join_checkpoint_path(root, _DCP_COMPLETE_NAME)
        marker_filesystem, marker_path = _url_to_fs(dcp_complete_uri)
        dcp_complete_payload = marker_filesystem.cat_file(marker_path)
        dcp_complete_sha256 = hashlib.sha256(dcp_complete_payload).hexdigest()
        dcp_complete = _strict_json_object(
            dcp_complete_payload, source=dcp_complete_uri
        )
        expected_dcp_complete = {
            "complete": _COMPLETE_NAME,
            "complete_sha256": hashlib.sha256(
                _canonical_json(complete)
            ).hexdigest(),
            "config_provenance": config_binding,
            "dcp_shards": expected_dcp_shards,
            "file_count": complete["file_count"],
            "format": "rlinf_s3_dcp_completion_marker",
            "format_version": 1,
            "global_step": manifest["global_step"],
            "manifest": _MANIFEST_NAME,
            "manifest_sha256": manifest_sha256,
            "status": "complete",
        }
        if dcp_complete != expected_dcp_complete:
            raise RuntimeError("S3 checkpoint DCP_COMPLETE identity mismatch")

    marker_names = {_MANIFEST_NAME, _COMPLETE_NAME}
    if dcp_only_v4:
        marker_names.add(_DCP_COMPLETE_NAME)
    data_files = {
        name: record
        for name, record in files.items()
        if name not in marker_names
    }
    if manifest["files"] != data_files:
        raise RuntimeError("S3 checkpoint inventory does not match its manifest")
    if complete["file_count"] != len(data_files):
        raise RuntimeError("S3 checkpoint COMPLETE.json file count mismatch")

    metadata = "actor/dcp_checkpoint/.metadata"
    full_weights = "actor/model_state_dict/full_weights.pt"
    if data_files.get(metadata, {}).get("size_bytes", 0) <= 0:
        raise RuntimeError("S3 checkpoint is missing nonempty DCP metadata")
    if legacy_combined and data_files.get(full_weights, {}).get("size_bytes", 0) <= 0:
        raise RuntimeError("S3 checkpoint is missing nonempty full model weights")
    expected_shards = {
        f"actor/dcp_checkpoint/__{rank}_0.distcp" for rank in range(expected_dcp_shards)
    }
    observed_shards = {name for name in data_files if _DCP_SHARD.fullmatch(name)}
    if observed_shards != expected_shards:
        raise RuntimeError(
            "S3 checkpoint DCP shard set mismatch: "
            f"missing={sorted(expected_shards - observed_shards)}, "
            f"extra={sorted(observed_shards - expected_shards)}"
        )
    if any(data_files[name]["size_bytes"] <= 0 for name in observed_shards):
        raise RuntimeError("S3 checkpoint contains an empty DCP shard")
    _require_dcp_object_identities(data_files, {metadata, *observed_shards})
    allowed = {
        metadata,
        *expected_shards,
        "init_state_dataset_queue.json",
        TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME,
    }
    if legacy_combined:
        allowed.add(full_weights)
    unexpected = sorted(set(data_files) - allowed)
    if unexpected:
        raise RuntimeError(f"S3 checkpoint contains unexpected objects: {unexpected}")

    step_name = root.rsplit("/", 1)[-1]
    expected_step_names = (
        {f"global_step_{manifest['global_step']}"}
        if legacy_combined
        else {
            f"iter_{manifest['global_step']:08d}",
            f"iter_{manifest['global_step']:09d}",
        }
    )
    if step_name not in expected_step_names:
        raise RuntimeError("S3 checkpoint global-step path mismatch")
    receipt = {
        "checkpoint_uri": root,
        "complete_uri": complete_uri,
        "dcp_shards": expected_dcp_shards,
        "file_count": len(data_files),
        "global_step": manifest["global_step"],
        "manifest_sha256": manifest_sha256,
        "manifest_uri": manifest_uri,
        "format_version": expected_format_version,
    }
    if provenance is not None:
        receipt["code_provenance"] = provenance
    if config_binding is not None:
        receipt["config_provenance"] = config_binding
    if dcp_complete_uri is not None and dcp_complete_sha256 is not None:
        receipt["dcp_complete_readback_verified"] = True
        receipt["dcp_complete_sha256"] = dcp_complete_sha256
        receipt["dcp_complete_uri"] = dcp_complete_uri
    return receipt


def validate_s3_eval_weights(
    output_uri: str,
    *,
    expected_global_step: int | None = None,
    expected_key_count: int | None = None,
    expected_weight_source: str | None = None,
    contract: str = "rlinf",
) -> dict[str, Any]:
    """Require the independent eval-weight export and its exact inventory."""

    (
        manifest_format,
        complete_format,
        allowed_weight_sources,
        step_digits,
    ) = _eval_contract_formats(contract)
    root = validate_s3_checkpoint_uri(output_uri)
    expected_names = {
        _EVAL_WEIGHTS_FILE_NAME,
        _EVAL_WEIGHTS_MANIFEST_NAME,
        _COMPLETE_NAME,
    }
    files = _wait_for_stable_exact_inventory(
        root,
        expected_names,
        error_prefix="S3 eval-weights sealed inventory mismatch",
    )

    manifest_uri = join_checkpoint_path(root, _EVAL_WEIGHTS_MANIFEST_NAME)
    complete_uri = join_checkpoint_path(root, _COMPLETE_NAME)
    filesystem, manifest_path = _url_to_fs(manifest_uri)
    manifest_payload = filesystem.cat_file(manifest_path)
    manifest_sha256 = hashlib.sha256(manifest_payload).hexdigest()
    manifest = _strict_json_object(manifest_payload, source=manifest_uri)
    complete = read_s3_json(complete_uri)

    expected_manifest_keys = {
        "dtype",
        "files",
        "format",
        "format_version",
        "global_step",
        "key_count",
        "source_dcp_uri",
        "weight_source",
    }
    format_version = manifest.get("format_version")
    if format_version == 2:
        expected_manifest_keys.add("code_provenance")
    if contract == "groot_n2":
        expected_manifest_keys.add("source_world_size")
    if set(manifest) != expected_manifest_keys:
        raise RuntimeError("S3 eval-weights manifest schema mismatch")
    if (
        manifest["format"] != manifest_format
        or format_version not in {1, 2}
        or manifest["dtype"] != "bfloat16"
        or type(manifest["global_step"]) is not int
        or manifest["global_step"] < 0
        or type(manifest["key_count"]) is not int
        or manifest["key_count"] <= 0
        or manifest["weight_source"] not in allowed_weight_sources
    ):
        raise RuntimeError("S3 eval-weights manifest metadata mismatch")
    validate_s3_checkpoint_uri(manifest["source_dcp_uri"])
    if contract == "groot_n2":
        if (
            type(manifest["source_world_size"]) is not int
            or manifest["source_world_size"] <= 0
        ):
            raise RuntimeError("S3 eval-weights source world-size mismatch")
        _require_step_artifact_uri(
            manifest["source_dcp_uri"],
            directory="checkpoints",
            global_step=manifest["global_step"],
            step_digits=9,
        )

    provenance = None
    if format_version == 2:
        provenance = manifest["code_provenance"]
        if not isinstance(provenance, dict) or set(provenance) != {
            "complete_uri",
            "manifest_sha256",
            "provenance_uri",
        }:
            raise RuntimeError("S3 eval-weights code-provenance binding mismatch")
        provenance_receipt = validate_s3_code_provenance(
            provenance["provenance_uri"]
        )
        if provenance != {
            "complete_uri": provenance_receipt["complete_uri"],
            "manifest_sha256": provenance_receipt["manifest_sha256"],
            "provenance_uri": provenance_receipt["provenance_uri"],
        }:
            raise RuntimeError("S3 eval-weights code-provenance identity mismatch")

    data_files = {_EVAL_WEIGHTS_FILE_NAME: files[_EVAL_WEIGHTS_FILE_NAME]}
    if manifest["files"] != data_files:
        raise RuntimeError("S3 eval-weights inventory does not match its manifest")
    if data_files[_EVAL_WEIGHTS_FILE_NAME]["size_bytes"] <= 0:
        raise RuntimeError("S3 eval-weights file is empty")

    expected_complete_keys = {
        "file_count",
        "format",
        "format_version",
        "global_step",
        "key_count",
        "manifest_sha256",
        "status",
        "weight_source",
    }
    if contract == "groot_n2":
        expected_complete_keys.add("source_world_size")
    if set(complete) != expected_complete_keys:
        raise RuntimeError("S3 eval-weights COMPLETE schema mismatch")
    if (
        complete["format"] != complete_format
        or complete["format_version"] != format_version
        or complete["status"] != "complete"
        or complete["file_count"] != 1
        or complete["global_step"] != manifest["global_step"]
        or complete["key_count"] != manifest["key_count"]
        or complete["weight_source"] != manifest["weight_source"]
        or complete["manifest_sha256"] != manifest_sha256
    ):
        raise RuntimeError("S3 eval-weights COMPLETE identity mismatch")
    if contract == "groot_n2" and (
        complete["source_world_size"] != manifest["source_world_size"]
    ):
        raise RuntimeError("S3 eval-weights COMPLETE source world-size mismatch")
    if (
        expected_global_step is not None
        and manifest["global_step"] != expected_global_step
    ):
        raise RuntimeError("S3 eval-weights global step mismatch")
    if expected_key_count is not None and manifest["key_count"] != expected_key_count:
        raise RuntimeError("S3 eval-weights key count mismatch")
    if (
        expected_weight_source is not None
        and manifest["weight_source"] != expected_weight_source
    ):
        raise RuntimeError("S3 eval-weights weight source mismatch")
    _require_step_artifact_uri(
        root,
        directory="eval_weights",
        global_step=manifest["global_step"],
        step_digits=step_digits,
    )

    receipt = {
        "complete_uri": complete_uri,
        "eval_weights_uri": root,
        "etag": data_files[_EVAL_WEIGHTS_FILE_NAME].get("etag"),
        "file_uri": join_checkpoint_path(root, _EVAL_WEIGHTS_FILE_NAME),
        "global_step": manifest["global_step"],
        "key_count": manifest["key_count"],
        "manifest_sha256": manifest_sha256,
        "manifest_uri": manifest_uri,
        "size_bytes": data_files[_EVAL_WEIGHTS_FILE_NAME]["size_bytes"],
        "source_dcp_uri": manifest["source_dcp_uri"],
        "weight_source": manifest["weight_source"],
    }
    if provenance is not None:
        receipt["code_provenance"] = provenance
    if contract == "groot_n2":
        receipt["source_world_size"] = manifest["source_world_size"]
    return receipt
