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

"""Bounded, endpoint-pinned S3 transfers for DreamRL checkpoints."""

from __future__ import annotations

import hashlib
import os
import stat
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import unquote, urlsplit

S3_ENDPOINT_URL = "https://pdx.s8k.io"
S3_TRANSFER_PART_SIZE_BYTES = 64 * 1024 * 1024
S3_DOWNLOAD_CONCURRENCY = 32
S3_UPLOAD_CONCURRENCY = 16
S3_DCP_GLOBAL_CONCURRENCY = 32
S3_STREAM_CHUNK_SIZE_BYTES = 4 * 1024 * 1024

_IO_CHUNK_BYTES = S3_STREAM_CHUNK_SIZE_BYTES
_MAX_ATTEMPTS = 4
_MAX_PENDING_FACTOR = 2
_RETRYABLE_ERROR_CODES = {
    "ConnectTimeoutError",
    "ConnectionClosedError",
    "EndpointConnectionError",
    "InternalError",
    "InternalServerError",
    "PriorRequestNotComplete",
    "RequestTimeout",
    "RequestTimeoutException",
    "ReadTimeoutError",
    "ResponseStreamingError",
    "ServiceUnavailable",
    "SlowDown",
    "Throttling",
    "ThrottlingException",
}
_RETRYABLE_EXCEPTION_NAMES = {
    "ConnectionError",
    "IncompleteRead",
    "ProtocolError",
    "ReadTimeout",
    "ResponseStreamingError",
    "SSLEOFError",
    "TimeoutError",
}
_THROTTLE_ERROR_CODES = {
    "SlowDown",
    "Throttling",
    "ThrottlingException",
    "TooManyRequestsException",
}

_T = TypeVar("_T")
_R = TypeVar("_R")


class S3TransferError(RuntimeError):
    """Raised when a bounded checkpoint transfer cannot be verified."""


class S3TransferCancelled(S3TransferError):
    """Raised inside workers after another part has failed."""


class _RetryableStreamError(S3TransferError):
    pass


@dataclass
class _Counters:
    requests: int = 0
    retries: int = 0
    throttles: int = 0
    active: int = 0
    peak_active: int = 0

    def __post_init__(self) -> None:
        self.lock = threading.Lock()

    def request_started(self) -> None:
        with self.lock:
            self.requests += 1
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)

    def request_finished(self) -> None:
        with self.lock:
            self.active -= 1

    def retried(self, *, throttle: bool) -> None:
        with self.lock:
            self.retries += 1
            self.throttles += int(throttle)

    def snapshot(self) -> dict[str, int]:
        with self.lock:
            return {
                "peak_inflight_requests": self.peak_active,
                "request_attempts": self.requests,
                "retries": self.retries,
                "throttles": self.throttles,
            }


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not isinstance(uri, str) or not uri:
        raise ValueError("S3 URI must be a nonempty string")
    parsed = urlsplit(uri)
    key = unquote(parsed.path.lstrip("/"))
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not key
        or parsed.query
        or parsed.fragment
        or any(part in {"", ".", ".."} for part in key.split("/"))
    ):
        raise ValueError("S3 URI must contain one canonical bucket/key")
    return parsed.netloc, key


def _normalize_etag(value: Any) -> str:
    if not isinstance(value, str) or not value.strip('"'):
        raise S3TransferError("S3 response has no valid ETag")
    return value.strip('"')


def _error_details(error: BaseException) -> tuple[str, int | None]:
    response = getattr(error, "response", None)
    if not isinstance(response, dict):
        return type(error).__name__, None
    error_row = response.get("Error", {})
    metadata = response.get("ResponseMetadata", {})
    code = str(error_row.get("Code", type(error).__name__))
    status_value = metadata.get("HTTPStatusCode")
    return code, int(status_value) if isinstance(status_value, int) else None


def is_retryable_s3_error(error: BaseException) -> bool:
    if isinstance(error, _RetryableStreamError):
        return True
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        code, status = _error_details(current)
        if (
            code in _RETRYABLE_ERROR_CODES
            or type(current).__name__ in _RETRYABLE_EXCEPTION_NAMES
            or status in {429, 500, 502, 503, 504}
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_throttle(error: BaseException) -> bool:
    code, status = _error_details(error)
    return code in _THROTTLE_ERROR_CODES or status == 429


def _is_not_found(error: BaseException) -> bool:
    code, status = _error_details(error)
    return code in {"404", "NoSuchKey", "NotFound"} or status == 404


def _is_missing_upload(error: BaseException) -> bool:
    code, status = _error_details(error)
    return code == "NoSuchUpload" or status == 404


def _is_precondition(error: BaseException) -> bool:
    code, status = _error_details(error)
    return code in {"412", "PreconditionFailed"} or status == 412


def _call_with_retries(
    request: Callable[[], _R],
    *,
    counters: _Counters,
    cancelled: threading.Event,
) -> _R:
    for attempt in range(_MAX_ATTEMPTS):
        if cancelled.is_set():
            raise S3TransferCancelled("S3 transfer was cancelled")
        counters.request_started()
        try:
            return request()
        except BaseException as error:
            if not is_retryable_s3_error(error) or attempt + 1 == _MAX_ATTEMPTS:
                raise
            counters.retried(throttle=_is_throttle(error))
            if cancelled.wait(0.25 * (2**attempt)):
                raise S3TransferCancelled("S3 transfer was cancelled") from error
        finally:
            counters.request_finished()
    raise AssertionError("S3 retry loop fell through")


def _bounded_parallel(
    items: Iterable[_T],
    function: Callable[[_T], _R],
    *,
    max_workers: int,
    cancelled: threading.Event,
) -> list[_R]:
    if max_workers <= 0:
        raise ValueError("S3 transfer concurrency must be positive")
    iterator = iter(items)
    pending: set[Future[_R]] = set()
    results: list[_R] = []
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        while len(pending) < max_workers * _MAX_PENDING_FACTOR:
            try:
                pending.add(executor.submit(function, next(iterator)))
            except StopIteration:
                break
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            while len(pending) < max_workers * _MAX_PENDING_FACTOR:
                try:
                    pending.add(executor.submit(function, next(iterator)))
                except StopIteration:
                    break
    except BaseException:
        cancelled.set()
        for future in pending:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return results


def _part_ranges(size_bytes: int, part_size_bytes: int) -> list[tuple[int, int, int]]:
    if type(size_bytes) is not int or size_bytes <= 0:
        raise ValueError("S3 transfer size must be a positive integer")
    if type(part_size_bytes) is not int or part_size_bytes < 5 * 1024 * 1024:
        raise ValueError("S3 multipart part size must be at least 5 MiB")
    return [
        (part_number, start, min(start + part_size_bytes, size_bytes))
        for part_number, start in enumerate(
            range(0, size_bytes, part_size_bytes), start=1
        )
    ]


def make_s3_client(
    *, concurrency: int, read_timeout_seconds: float = 300.0
) -> Any:
    import botocore.session
    from botocore.config import Config

    if (
        type(read_timeout_seconds) not in {int, float}
        or read_timeout_seconds <= 0
    ):
        raise ValueError("S3 read timeout must be positive")
    session = botocore.session.get_session()
    return session.create_client(
        "s3",
        endpoint_url=S3_ENDPOINT_URL,
        region_name=(
            os.environ.get("AWS_REGION")
            or os.environ.get("AWS_DEFAULT_REGION")
            or "us-east-1"
        ),
        config=Config(
            connect_timeout=10,
            max_pool_connections=concurrency + 8,
            proxies={},
            read_timeout=float(read_timeout_seconds),
            retries={"mode": "standard", "total_max_attempts": 1},
        ),
    )


def _head_identity(
    client: Any,
    *,
    bucket: str,
    key: str,
    counters: _Counters,
    cancelled: threading.Event,
) -> tuple[int, str, str, dict[str, str]]:
    response = _call_with_retries(
        lambda: client.head_object(Bucket=bucket, Key=key),
        counters=counters,
        cancelled=cancelled,
    )
    size = int(response.get("ContentLength", -1))
    raw_etag = response.get("ETag")
    etag = _normalize_etag(raw_etag)
    metadata = response.get("Metadata", {})
    if not isinstance(metadata, dict):
        raise S3TransferError("S3 HEAD metadata is invalid")
    return size, etag, str(raw_etag), {str(k): str(v) for k, v in metadata.items()}


def _validate_identity(
    *,
    observed_size: int,
    observed_etag: str,
    expected_size: int,
    expected_etag: str,
    phase: str,
) -> None:
    if observed_size != expected_size:
        raise S3TransferError(
            f"S3 object size changed {phase}: {observed_size} != {expected_size}"
        )
    if observed_etag != expected_etag:
        raise S3TransferError(
            f"S3 object ETag changed {phase}: {observed_etag!r} != {expected_etag!r}"
        )


def _read_range(
    client: Any,
    *,
    bucket: str,
    key: str,
    start: int,
    end: int,
    raw_etag: str,
    counters: _Counters,
    cancelled: threading.Event,
    consume: Callable[[bytes, int], None],
) -> int:
    expected = end - start

    def request() -> int:
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            Range=f"bytes={start}-{end - 1}",
            IfMatch=raw_etag,
        )
        content_length = response.get("ContentLength")
        if content_length is not None and int(content_length) != expected:
            raise S3TransferError("S3 ranged response length mismatch")
        content_range = response.get("ContentRange")
        if content_range is not None and not str(content_range).startswith(
            f"bytes {start}-{end - 1}/"
        ):
            raise S3TransferError("S3 ranged response Content-Range mismatch")
        response_etag = response.get("ETag")
        if response_etag is not None and _normalize_etag(
            response_etag
        ) != _normalize_etag(raw_etag):
            raise S3TransferError("S3 ranged response ETag mismatch")
        body = response.get("Body")
        if body is None or not callable(getattr(body, "read", None)):
            raise S3TransferError("S3 ranged response has no streaming body")
        copied = 0
        try:
            while copied < expected:
                if cancelled.is_set():
                    raise S3TransferCancelled("S3 transfer was cancelled")
                chunk = body.read(min(_IO_CHUNK_BYTES, expected - copied))
                if not chunk:
                    raise _RetryableStreamError(
                        "S3 ranged response ended early"
                    )
                consume(chunk, copied)
                copied += len(chunk)
            if body.read(1):
                raise S3TransferError("S3 ranged response exceeded its requested range")
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        return copied

    return _call_with_retries(
        request,
        counters=counters,
        cancelled=cancelled,
    )


def _pwrite_all(descriptor: int, payload: bytes, offset: int) -> None:
    view = memoryview(payload)
    written = 0
    while written < len(view):
        count = os.pwrite(descriptor, view[written:], offset + written)
        if count <= 0:
            raise OSError("node-local ranged write made no progress")
        written += count


def _current_rss_bytes() -> int:
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
    except (FileNotFoundError, IndexError, OSError, ValueError) as error:
        raise RuntimeError("cannot read process RSS from /proc/self/statm") from error
    return resident_pages * os.sysconf("SC_PAGE_SIZE")


class _RssMonitor:
    def __init__(self) -> None:
        self.before_bytes = _current_rss_bytes()
        self.peak_bytes = self.before_bytes
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._sample,
            name="dreamrl-s3-rss-monitor",
            daemon=True,
        )

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            self.peak_bytes = max(self.peak_bytes, _current_rss_bytes())

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()
        self.peak_bytes = max(self.peak_bytes, _current_rss_bytes())


def download_s3_file_ranged(
    uri: str,
    descriptor: int,
    *,
    expected_size_bytes: int,
    expected_etag: str | None,
    concurrency: int = S3_DOWNLOAD_CONCURRENCY,
    part_size_bytes: int = S3_TRANSFER_PART_SIZE_BYTES,
    client: Any | None = None,
) -> dict[str, Any]:
    """Download one immutable object into an already-exclusive local file."""

    bucket, key = _parse_s3_uri(uri)
    normalized_etag = (
        None if expected_etag is None else _normalize_etag(expected_etag)
    )
    parts = _part_ranges(expected_size_bytes, part_size_bytes)
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError("ranged download destination must be a regular file")
    if concurrency <= 0:
        raise ValueError("S3 download concurrency must be positive")

    transfer_client = client or make_s3_client(concurrency=concurrency)
    cancelled = threading.Event()
    counters = _Counters()
    cpu_before = time.process_time()
    rss_monitor = _RssMonitor()
    rss_monitor.start()
    total_started = time.monotonic()
    try:
        before_size, before_etag, raw_etag, _ = _head_identity(
            transfer_client,
            bucket=bucket,
            key=key,
            counters=counters,
            cancelled=cancelled,
        )
        if normalized_etag is None:
            normalized_etag = before_etag
        _validate_identity(
            observed_size=before_size,
            observed_etag=before_etag,
            expected_size=expected_size_bytes,
            expected_etag=normalized_etag,
            phase="before download",
        )
        os.ftruncate(descriptor, expected_size_bytes)

        def download_part(part: tuple[int, int, int]) -> tuple[int, int]:
            number, start, end = part
            copied = _read_range(
                transfer_client,
                bucket=bucket,
                key=key,
                start=start,
                end=end,
                raw_etag=raw_etag,
                counters=counters,
                cancelled=cancelled,
                consume=lambda chunk, relative: _pwrite_all(
                    descriptor, chunk, start + relative
                ),
            )
            return number, copied

        data_started = time.monotonic()
        completed = _bounded_parallel(
            parts,
            download_part,
            max_workers=concurrency,
            cancelled=cancelled,
        )
        data_seconds = max(time.monotonic() - data_started, 1e-9)
        if sum(size for _, size in completed) != expected_size_bytes:
            raise S3TransferError("ranged download byte accounting mismatch")
        if {number for number, _ in completed} != set(
            range(1, len(parts) + 1)
        ):
            raise S3TransferError("ranged download part accounting mismatch")
        os.fsync(descriptor)

        after_size, after_etag, _, _ = _head_identity(
            transfer_client,
            bucket=bucket,
            key=key,
            counters=counters,
            cancelled=cancelled,
        )
        _validate_identity(
            observed_size=after_size,
            observed_etag=after_etag,
            expected_size=before_size,
            expected_etag=before_etag,
            phase="during download",
        )
    finally:
        rss_monitor.stop()
    cpu_after = time.process_time()
    total_seconds = max(time.monotonic() - total_started, 1e-9)
    return {
        "bytes": expected_size_bytes,
        "concurrency": concurrency,
        "cpu_seconds": max(cpu_after - cpu_before, 0.0),
        "data_seconds": data_seconds,
        "endpoint": S3_ENDPOINT_URL,
        "etag": before_etag,
        "mib_per_second": expected_size_bytes / data_seconds / (1024 * 1024),
        "part_size_bytes": part_size_bytes,
        "parts": len(parts),
        "peak_inflight_bytes_bound": concurrency * _IO_CHUNK_BYTES,
        "peak_rss_bytes": rss_monitor.peak_bytes,
        "peak_rss_delta_bytes": max(
            rss_monitor.peak_bytes - rss_monitor.before_bytes, 0
        ),
        "rss_before_bytes": rss_monitor.before_bytes,
        "total_seconds": total_seconds,
        **counters.snapshot(),
    }


class _LimitedFile:
    def __init__(
        self,
        handle: Any,
        *,
        offset: int,
        length: int,
        cancelled: threading.Event,
    ) -> None:
        self._handle = handle
        self._offset = offset
        self._length = length
        self._position = 0
        self._cancelled = cancelled
        handle.seek(offset)

    def read(self, size: int = -1) -> bytes:
        if self._cancelled.is_set():
            raise S3TransferCancelled("S3 transfer was cancelled")
        remaining = self._length - self._position
        if remaining <= 0:
            return b""
        if size is None or size < 0:
            size = remaining
        chunk = self._handle.read(min(size, remaining, _IO_CHUNK_BYTES))
        self._position += len(chunk)
        return chunk

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self._position + offset
        elif whence == os.SEEK_END:
            position = self._length + offset
        else:
            raise ValueError(f"invalid whence: {whence}")
        if position < 0 or position > self._length:
            raise ValueError("bounded file seek is outside the part")
        self._handle.seek(self._offset + position)
        self._position = position
        return position

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_IO_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _same_file(path: Path, metadata: os.stat_result) -> bool:
    if path.is_symlink():
        return False
    current = path.stat()
    return (
        stat.S_ISREG(current.st_mode)
        and current.st_dev == metadata.st_dev
        and current.st_ino == metadata.st_ino
        and current.st_size == metadata.st_size
        and current.st_mtime_ns == metadata.st_mtime_ns
    )


def _list_exact_multipart_uploads(
    client: Any,
    *,
    bucket: str,
    key: str,
    counters: _Counters,
    cancelled: threading.Event,
) -> list[str]:
    upload_ids: list[str] = []
    request: dict[str, Any] = {"Bucket": bucket, "Prefix": key}
    while True:
        response = _call_with_retries(
            lambda: client.list_multipart_uploads(**request),
            counters=counters,
            cancelled=cancelled,
        )
        for row in response.get("Uploads", []):
            if row.get("Key") != key:
                continue
            upload_id = row.get("UploadId")
            if not isinstance(upload_id, str) or not upload_id:
                raise S3TransferError("S3 multipart inventory has no UploadId")
            upload_ids.append(upload_id)
        if not response.get("IsTruncated"):
            break
        key_marker = response.get("NextKeyMarker")
        upload_marker = response.get("NextUploadIdMarker")
        if not isinstance(key_marker, str) or not isinstance(upload_marker, str):
            raise S3TransferError("S3 multipart inventory pagination is invalid")
        request["KeyMarker"] = key_marker
        request["UploadIdMarker"] = upload_marker
    return upload_ids


def _abort_owned_multipart_uploads(
    client: Any,
    *,
    bucket: str,
    key: str,
    upload_ids: Iterable[str],
    counters: _Counters,
) -> None:
    owned = set(upload_ids)
    cleanup_cancelled = threading.Event()
    for upload_id in owned:
        try:
            _call_with_retries(
                lambda upload_id=upload_id: client.abort_multipart_upload(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                ),
                counters=counters,
                cancelled=cleanup_cancelled,
            )
        except BaseException as error:
            if not _is_missing_upload(error):
                raise
    for attempt in range(5):
        remaining = set(
            _list_exact_multipart_uploads(
                client,
                bucket=bucket,
                key=key,
                counters=counters,
                cancelled=cleanup_cancelled,
            )
        )
        if not remaining.intersection(owned):
            return
        if attempt < 4:
            time.sleep(0.2 * (attempt + 1))
    raise S3TransferError("owned S3 multipart upload residue remains after abort")


def _delete_object_verified(
    client: Any,
    *,
    bucket: str,
    key: str,
    counters: _Counters,
    expected_owner: str | None = None,
) -> None:
    cleanup_cancelled = threading.Event()
    _, _, raw_etag, metadata = _head_identity(
        client,
        bucket=bucket,
        key=key,
        counters=counters,
        cancelled=cleanup_cancelled,
    )
    if (
        expected_owner is not None
        and metadata.get("dreamrl-owner") != expected_owner
    ):
        raise S3TransferError("refusing to delete an unowned S3 object")
    _call_with_retries(
        lambda: client.delete_object(Bucket=bucket, Key=key, IfMatch=raw_etag),
        counters=counters,
        cancelled=cleanup_cancelled,
    )
    for attempt in range(5):
        try:
            _head_identity(
                client,
                bucket=bucket,
                key=key,
                counters=counters,
                cancelled=cleanup_cancelled,
            )
        except BaseException as error:
            if _is_not_found(error):
                return
            raise
        if attempt < 4:
            time.sleep(0.2 * (attempt + 1))
    raise S3TransferError("failed to remove owned S3 object")


def _acquire_upload_lease(
    client: Any,
    *,
    bucket: str,
    key: str,
    owner: str,
    counters: _Counters,
) -> str:
    lease_key = f"{key}.dreamrl-multipart-owner"
    cancelled = threading.Event()
    for attempt in range(_MAX_ATTEMPTS):
        counters.request_started()
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=lease_key,
                Body=b"",
                IfNoneMatch="*",
                Metadata={"dreamrl-owner": owner},
            )
            _normalize_etag(response.get("ETag"))
            return lease_key
        except BaseException as error:
            try:
                size, _, _, metadata = _head_identity(
                    client,
                    bucket=bucket,
                    key=lease_key,
                    counters=counters,
                    cancelled=cancelled,
                )
            except BaseException as head_error:
                if (
                    is_retryable_s3_error(error)
                    and _is_not_found(head_error)
                    and attempt + 1 < _MAX_ATTEMPTS
                ):
                    counters.retried(throttle=_is_throttle(error))
                    time.sleep(0.25 * (2**attempt))
                    continue
                raise error
            if size == 0 and metadata.get("dreamrl-owner") == owner:
                return lease_key
            raise FileExistsError("S3 multipart destination is already leased") from error
        finally:
            counters.request_finished()
    raise AssertionError("S3 upload lease loop fell through")


def _completed_object_identity(
    client: Any,
    *,
    bucket: str,
    key: str,
    expected_size: int,
    expected_sha256: str,
    expected_owner: str,
    counters: _Counters,
) -> tuple[int, str, str, dict[str, str]] | None:
    try:
        identity = _head_identity(
            client,
            bucket=bucket,
            key=key,
            counters=counters,
            cancelled=threading.Event(),
        )
    except BaseException as error:
        if _is_not_found(error):
            return None
        raise
    if (
        identity[0] != expected_size
        or identity[3].get("sha256") != expected_sha256
        or identity[3].get("dreamrl-owner") != expected_owner
    ):
        raise S3TransferError("completed multipart object identity mismatch")
    return identity


def _complete_multipart_upload(
    client: Any,
    *,
    bucket: str,
    key: str,
    upload_id: str,
    completed_parts: list[dict[str, Any]],
    expected_size: int,
    expected_sha256: str,
    expected_owner: str,
    counters: _Counters,
) -> None:
    last_error: BaseException | None = None
    for attempt in range(_MAX_ATTEMPTS):
        counters.request_started()
        try:
            client.complete_multipart_upload(
                Bucket=bucket,
                Key=key,
                UploadId=upload_id,
                MultipartUpload={"Parts": completed_parts},
                IfNoneMatch="*",
            )
            return
        except BaseException as error:
            last_error = error
        finally:
            counters.request_finished()
        try:
            completed_identity = _completed_object_identity(
                client,
                bucket=bucket,
                key=key,
                expected_size=expected_size,
                expected_sha256=expected_sha256,
                expected_owner=expected_owner,
                counters=counters,
            )
        except S3TransferError:
            if _is_precondition(last_error):
                raise FileExistsError(
                    f"S3 object already exists: s3://{bucket}/{key}"
                ) from last_error
            raise
        if completed_identity is not None:
            return
        if _is_precondition(last_error):
            raise FileExistsError(
                f"S3 object already exists: s3://{bucket}/{key}"
            ) from last_error
        if not (
            is_retryable_s3_error(last_error)
            or _is_missing_upload(last_error)
        ):
            raise last_error
        if attempt + 1 < _MAX_ATTEMPTS:
            counters.retried(throttle=_is_throttle(last_error))
            time.sleep(0.25 * (2**attempt))
    if _completed_object_identity(
        client,
        bucket=bucket,
        key=key,
        expected_size=expected_size,
        expected_sha256=expected_sha256,
        expected_owner=expected_owner,
        counters=counters,
    ) is not None:
        return
    if last_error is None:
        raise AssertionError("S3 complete multipart loop fell through")
    raise last_error


def upload_s3_file_multipart(
    source_path: str | Path,
    uri: str,
    *,
    concurrency: int = S3_UPLOAD_CONCURRENCY,
    part_size_bytes: int = S3_TRANSFER_PART_SIZE_BYTES,
    verify_readback: bool = True,
    client: Any | None = None,
) -> dict[str, Any]:
    """Create one immutable multipart object and verify every byte by range."""

    source = Path(source_path)
    if not source.is_absolute() or source.is_symlink() or not source.is_file():
        raise ValueError("multipart upload source must be an absolute regular file")
    source = source.resolve(strict=True)
    source_metadata = source.stat()
    if source_metadata.st_size <= 0:
        raise ValueError("multipart upload source must be nonempty")
    if concurrency <= 0:
        raise ValueError("S3 upload concurrency must be positive")
    parts = _part_ranges(source_metadata.st_size, part_size_bytes)
    bucket, key = _parse_s3_uri(uri)
    transfer_client = client or make_s3_client(concurrency=concurrency)
    cancelled = threading.Event()
    counters = _Counters()
    owner = uuid.uuid4().hex
    owned_upload_ids: set[str] = set()
    upload_id: str | None = None
    lease_key: str | None = None
    completed_object = False
    creation_reconciled = True
    completion_attempted = False
    cpu_before = time.process_time()
    rss_monitor = _RssMonitor()
    rss_monitor.start()
    total_started = time.monotonic()
    try:
        sha_started = time.monotonic()
        source_sha256 = _file_sha256(source)
        sha_seconds = max(time.monotonic() - sha_started, 1e-9)
        if not _same_file(source, source_metadata):
            raise S3TransferError("multipart upload source changed while hashing")

        lease_key = _acquire_upload_lease(
            transfer_client,
            bucket=bucket,
            key=key,
            owner=owner,
            counters=counters,
        )
        try:
            existing_object = _head_identity(
                transfer_client,
                bucket=bucket,
                key=key,
                counters=counters,
                cancelled=threading.Event(),
            )
        except BaseException as error:
            if not _is_not_found(error):
                raise
        else:
            raise FileExistsError(
                f"S3 object already exists: {uri} ({existing_object[1]})"
            )
        if _list_exact_multipart_uploads(
            transfer_client,
            bucket=bucket,
            key=key,
            counters=counters,
            cancelled=threading.Event(),
        ):
            raise FileExistsError(f"S3 multipart upload already exists: {uri}")

        upload_started = time.monotonic()
        creation_reconciled = False
        counters.request_started()
        try:
            create_response = transfer_client.create_multipart_upload(
                Bucket=bucket,
                Key=key,
                Metadata={
                    "dreamrl-owner": owner,
                    "sha256": source_sha256,
                },
            )
        except BaseException as create_error:
            try:
                owned_upload_ids.update(
                    _list_exact_multipart_uploads(
                        transfer_client,
                        bucket=bucket,
                        key=key,
                        counters=counters,
                        cancelled=threading.Event(),
                    )
                )
                creation_reconciled = True
            except BaseException as inventory_error:
                if hasattr(create_error, "add_note"):
                    create_error.add_note(
                        "failed to inventory ambiguous multipart creation: "
                        f"{inventory_error}"
                    )
            raise
        finally:
            counters.request_finished()
        upload_id = create_response.get("UploadId")
        if not isinstance(upload_id, str) or not upload_id:
            owned_upload_ids.update(
                _list_exact_multipart_uploads(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    counters=counters,
                    cancelled=threading.Event(),
                )
            )
            creation_reconciled = True
            raise S3TransferError("S3 multipart creation returned no UploadId")
        owned_upload_ids.add(upload_id)
        creation_reconciled = True

        def upload_part(part: tuple[int, int, int]) -> tuple[int, str, int]:
            number, start, end = part
            length = end - start

            def request() -> Any:
                with source.open("rb") as handle:
                    if not _same_file(source, source_metadata):
                        raise S3TransferError("multipart upload source changed")
                    response = transfer_client.upload_part(
                        Bucket=bucket,
                        Key=key,
                        UploadId=upload_id,
                        PartNumber=number,
                        Body=_LimitedFile(
                            handle,
                            offset=start,
                            length=length,
                            cancelled=cancelled,
                        ),
                        ContentLength=length,
                    )
                    if not _same_file(source, source_metadata):
                        raise S3TransferError("multipart upload source changed")
                    return response

            response = _call_with_retries(
                request,
                counters=counters,
                cancelled=cancelled,
            )
            raw_part_etag = response.get("ETag")
            _normalize_etag(raw_part_etag)
            return number, str(raw_part_etag), length

        uploaded = _bounded_parallel(
            parts,
            upload_part,
            max_workers=concurrency,
            cancelled=cancelled,
        )
        if sum(size for _, _, size in uploaded) != source_metadata.st_size:
            raise S3TransferError("multipart upload byte accounting mismatch")
        completed_parts = [
            {"ETag": etag, "PartNumber": number} for number, etag, _ in sorted(uploaded)
        ]
        completion_attempted = True
        _complete_multipart_upload(
            transfer_client,
            bucket=bucket,
            key=key,
            upload_id=upload_id,
            completed_parts=completed_parts,
            expected_size=source_metadata.st_size,
            expected_sha256=source_sha256,
            expected_owner=owner,
            counters=counters,
        )
        completed_object = True
        upload_seconds = max(time.monotonic() - upload_started, 1e-9)

        observed_identity = _completed_object_identity(
            transfer_client,
            bucket=bucket,
            key=key,
            expected_size=source_metadata.st_size,
            expected_sha256=source_sha256,
            expected_owner=owner,
            counters=counters,
        )
        if observed_identity is None:
            raise S3TransferError("completed multipart object is not visible")
        _, observed_etag, raw_etag, _ = observed_identity

        readback_seconds = 0.0
        readback_mib_per_second = 0.0
        if verify_readback:
            readback_cancelled = threading.Event()

            def verify_part(part: tuple[int, int, int]) -> int:
                _, start, end = part
                with source.open("rb") as local:
                    local.seek(start)

                    def compare(chunk: bytes, relative: int) -> None:
                        local.seek(start + relative)
                        expected = local.read(len(chunk))
                        if expected != chunk:
                            raise S3TransferError(
                                "S3 multipart ranged readback mismatch"
                            )

                    return _read_range(
                        transfer_client,
                        bucket=bucket,
                        key=key,
                        start=start,
                        end=end,
                        raw_etag=raw_etag,
                        counters=counters,
                        cancelled=readback_cancelled,
                        consume=compare,
                    )

            readback_started = time.monotonic()
            readback_sizes = _bounded_parallel(
                parts,
                verify_part,
                max_workers=concurrency,
                cancelled=readback_cancelled,
            )
            readback_seconds = max(time.monotonic() - readback_started, 1e-9)
            if sum(readback_sizes) != source_metadata.st_size:
                raise S3TransferError("S3 multipart readback byte accounting mismatch")
            readback_mib_per_second = (
                source_metadata.st_size / readback_seconds / (1024 * 1024)
            )
        if not _same_file(source, source_metadata):
            raise S3TransferError("multipart upload source changed before completion")

        for attempt in range(5):
            residual = set(
                _list_exact_multipart_uploads(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    counters=counters,
                    cancelled=threading.Event(),
                )
            )
            if upload_id not in residual:
                break
            if attempt < 4:
                time.sleep(0.2 * (attempt + 1))
        else:
            raise S3TransferError(
                "completed multipart upload still appears in S3 inventory"
            )
    except BaseException as primary_error:
        cancelled.set()
        completion_reconciled = not completion_attempted
        upload_cleanup_succeeded = not owned_upload_ids
        if owned_upload_ids and not completed_object:
            try:
                _abort_owned_multipart_uploads(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    upload_ids=owned_upload_ids,
                    counters=counters,
                )
                upload_cleanup_succeeded = True
            except BaseException as cleanup_error:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        f"failed to abort multipart upload: {cleanup_error}"
                    )
        if completed_object:
            try:
                _delete_object_verified(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    counters=counters,
                    expected_owner=owner,
                )
                _abort_owned_multipart_uploads(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    upload_ids=owned_upload_ids,
                    counters=counters,
                )
            except BaseException as cleanup_error:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        f"failed to remove invalid completed object: {cleanup_error}"
                    )
            else:
                upload_cleanup_succeeded = True
                completion_reconciled = True
        elif completion_attempted:
            try:
                reconciled_identity = _completed_object_identity(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    expected_size=source_metadata.st_size,
                    expected_sha256=source_sha256,
                    expected_owner=owner,
                    counters=counters,
                )
                if reconciled_identity is not None:
                    _delete_object_verified(
                        transfer_client,
                        bucket=bucket,
                        key=key,
                        counters=counters,
                        expected_owner=owner,
                    )
                    _abort_owned_multipart_uploads(
                        transfer_client,
                        bucket=bucket,
                        key=key,
                        upload_ids=owned_upload_ids,
                        counters=counters,
                    )
                    upload_cleanup_succeeded = True
                completion_reconciled = True
            except BaseException as cleanup_error:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        "failed to reconcile ambiguous multipart completion: "
                        f"{cleanup_error}"
                    )
        if (
            lease_key is not None
            and creation_reconciled
            and completion_reconciled
            and upload_cleanup_succeeded
        ):
            try:
                _delete_object_verified(
                    transfer_client,
                    bucket=bucket,
                    key=lease_key,
                    counters=counters,
                    expected_owner=owner,
                )
            except BaseException as cleanup_error:
                if hasattr(primary_error, "add_note"):
                    primary_error.add_note(
                        f"failed to release multipart owner lease: {cleanup_error}"
                    )
        raise
    else:
        try:
            if lease_key is None:
                raise AssertionError("multipart owner lease is unavailable")
            _delete_object_verified(
                transfer_client,
                bucket=bucket,
                key=lease_key,
                counters=counters,
                expected_owner=owner,
            )
        except BaseException as lease_error:
            try:
                _delete_object_verified(
                    transfer_client,
                    bucket=bucket,
                    key=key,
                    counters=counters,
                    expected_owner=owner,
                )
            except BaseException as cleanup_error:
                if hasattr(lease_error, "add_note"):
                    lease_error.add_note(
                        "failed to remove completed object after lease cleanup "
                        f"failure: {cleanup_error}"
                    )
            raise
    finally:
        rss_monitor.stop()

    cpu_after = time.process_time()
    total_seconds = max(time.monotonic() - total_started, 1e-9)
    return {
        "bytes": source_metadata.st_size,
        "concurrency": concurrency,
        "cpu_seconds": max(cpu_after - cpu_before, 0.0),
        "endpoint": S3_ENDPOINT_URL,
        "etag": observed_etag,
        "part_size_bytes": part_size_bytes,
        "parts": len(parts),
        "peak_inflight_bytes_bound": concurrency * _IO_CHUNK_BYTES,
        "peak_rss_bytes": rss_monitor.peak_bytes,
        "peak_rss_delta_bytes": max(
            rss_monitor.peak_bytes - rss_monitor.before_bytes, 0
        ),
        "readback_mib_per_second": readback_mib_per_second,
        "readback_seconds": readback_seconds,
        "readback_verified": verify_readback,
        "rss_before_bytes": rss_monitor.before_bytes,
        "sha256": source_sha256,
        "sha256_seconds": sha_seconds,
        "total_seconds": total_seconds,
        "upload_mib_per_second": source_metadata.st_size
        / upload_seconds
        / (1024 * 1024),
        "upload_seconds": upload_seconds,
        "uri": uri,
        **counters.snapshot(),
    }
