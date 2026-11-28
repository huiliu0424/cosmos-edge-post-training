"""Fast, resumable S3 publication for formal reward-model artifacts."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse


WORKER_CANDIDATES = (16, 32)
DEFAULT_WORKERS = 32
S3_RETRY_COUNT = 3
PROBE_OBJECTS = 32
PROBE_MAX_OBJECT_BYTES = 2 * 1024 * 1024
OUTPUT_MANIFEST = "OUTPUT_MANIFEST.json"
COMPLETE_MARKER = "S3_COMPLETE.json"
RUNNING_MARKER = "RUNNING.json"


def _endpoint() -> str:
    return (
        os.environ.get("S3_ENDPOINT_URL")
        or os.environ.get("AWS_ENDPOINT_URL")
        or "https://pdx.s8k.io"
    )


def _s5cmd() -> str:
    executable = shutil.which("s5cmd")
    if executable is None:
        raise RuntimeError("S3 publication requires s5cmd")
    return executable


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_key(raw: str, destination: str) -> str:
    parsed_destination = urlparse(destination)
    if parsed_destination.scheme != "s3" or not parsed_destination.netloc:
        raise ValueError(f"not an S3 URI: {destination}")
    parsed = urlparse(raw) if raw.startswith("s3://") else None
    if parsed and parsed.netloc != parsed_destination.netloc:
        raise RuntimeError(f"S3 listing escaped destination bucket: {raw}")
    key = parsed.path.strip("/") if parsed else raw.lstrip("/")
    prefix = parsed_destination.path.strip("/")
    if prefix and key.startswith(prefix + "/"):
        key = key[len(prefix) + 1 :]
    return key


def _list_inventory(destination: str) -> dict[str, int]:
    result = subprocess.run(
        [
            _s5cmd(),
            "--endpoint-url",
            _endpoint(),
            "--json",
            "ls",
            destination.rstrip("/") + "/*",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if "no object found" in result.stderr.lower():
            return {}
        raise RuntimeError(f"S3 inventory failed: {result.stderr.strip()}")
    inventory: dict[str, int] = {}
    for line in filter(None, (line.strip() for line in result.stdout.splitlines())):
        try:
            row = json.loads(line)
            raw_key, size = row.get("key") or row.get("url"), row.get("size")
            if "size" not in row and row.get("type") == "file":
                size = 0
        except json.JSONDecodeError:
            parts = line.split(maxsplit=3)
            if len(parts) != 4:
                raise RuntimeError(f"could not parse s5cmd listing line: {line}")
            raw_key, size = parts[3], int(parts[2])
        if not isinstance(raw_key, str) or type(size) is not int or size < 0:
            raise RuntimeError(f"could not parse s5cmd listing line: {line}")
        relative = _relative_key(raw_key, destination)
        if not relative or relative in inventory:
            raise RuntimeError(f"invalid or duplicate S3 object: {relative!r}")
        inventory[relative] = size
    return inventory


def _load_expected(
    root: Path, *, allow_complete: bool = False
) -> tuple[dict[str, int], dict[str, str]]:
    manifest_path = root / OUTPUT_MANIFEST
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get("files")
    if manifest.get("format_version") != 1 or not isinstance(files, dict):
        raise ValueError("OUTPUT_MANIFEST.json has an unsupported format")
    sizes: dict[str, int] = {}
    hashes: dict[str, str] = {}
    for relative, identity in files.items():
        path = root / relative
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or not isinstance(identity, dict)
            or not path.is_file()
            or path.stat().st_size != identity.get("size_bytes")
            or not isinstance(identity.get("sha256"), str)
            or len(identity["sha256"]) != 64
        ):
            raise ValueError(f"invalid local manifest identity: {relative!r}")
        sizes[relative] = identity["size_bytes"]
        hashes[relative] = identity["sha256"]
    sizes[OUTPUT_MANIFEST] = manifest_path.stat().st_size
    hashes[OUTPUT_MANIFEST] = _sha256(manifest_path)
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name != COMPLETE_MARKER
    }
    if actual != set(sizes):
        raise ValueError("local output inventory differs from OUTPUT_MANIFEST.json")
    if not allow_complete and (root / COMPLETE_MARKER).exists():
        raise FileExistsError("COMPLETE must not exist before payload verification")
    return sizes, hashes


def _validate_resume_inventory(
    remote: dict[str, int], expected: dict[str, int]
) -> list[str]:
    extra = sorted(set(remote) - set(expected))
    wrong_size = sorted(
        key for key in set(remote) & set(expected) if remote[key] != expected[key]
    )
    if extra or wrong_size:
        raise RuntimeError(
            f"S3 no-clobber conflict: extra={extra}, wrong_size={wrong_size}"
        )
    return sorted(set(expected) - set(remote))


def _copy_command(
    source: str,
    destination: str,
    *,
    workers: int,
    object_count: int,
    no_clobber: bool,
) -> list[str]:
    object_workers = min(workers, max(1, object_count))
    part_workers = max(1, workers // object_workers)
    command = [
        _s5cmd(),
        "--endpoint-url",
        _endpoint(),
        "--numworkers",
        str(object_workers),
        "--retry-count",
        str(S3_RETRY_COUNT),
        "--stat",
        "cp",
    ]
    if no_clobber:
        command.append("--no-clobber")
    command.extend(
        [
            "--show-progress",  # s5cmd emits live throughput and ETA.
            "--concurrency",
            str(part_workers),
            source,
            destination,
        ]
    )
    return command


def _missing_copy_batch(
    root: Path,
    destination: str,
    missing: list[str],
    *,
    workers: int,
) -> tuple[list[str], str]:
    """Build one bounded s5cmd batch containing only missing objects."""

    if workers not in WORKER_CANDIDATES:
        raise ValueError(
            f"missing-object upload workers must be 16 or 32, got {workers}"
        )
    if not missing:
        raise ValueError("missing-object upload requires at least one object")
    object_workers = min(workers, len(missing))
    part_workers = max(1, workers // object_workers)
    commands = []
    for relative in missing:
        source = root / relative
        target = destination.rstrip("/") + "/" + relative
        if "\n" in str(source) or "\n" in target:
            raise ValueError(
                f"newline is not supported in S3 publication path: {relative!r}"
            )
        commands.append(
            " ".join(
                (
                    "cp",
                    "--no-clobber",
                    "--show-progress",
                    "--concurrency",
                    str(part_workers),
                    shlex.quote(str(source)),
                    shlex.quote(target),
                )
            )
        )
    command = [
        _s5cmd(),
        "--endpoint-url",
        _endpoint(),
        "--numworkers",
        str(object_workers),
        "--retry-count",
        str(S3_RETRY_COUNT),
        "--stat",
        "run",
    ]
    return command, "\n".join(commands) + "\n"


def _run_transfer(
    command: list[str],
    *,
    phase: str,
    workers: int,
    expected: dict[str, int],
    command_input: str | None = None,
    **_unused,
) -> float:
    total = sum(expected.values())
    print(
        json.dumps(
            {
                "event": "s3_transfer_start",
                "phase": phase,
                "objects": len(expected),
                "bytes": total,
                "active_workers": workers,
                "live_throughput_eta": "s5cmd_show_progress",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    started = time.monotonic()
    run_kwargs: dict[str, object] = {"check": True}
    if command_input is not None:
        run_kwargs.update({"input": command_input, "text": True})
    subprocess.run(command, **run_kwargs)
    elapsed = max(time.monotonic() - started, 1e-9)
    print(
        json.dumps(
            {
                "event": "s3_transfer_complete",
                "phase": phase,
                "objects": len(expected),
                "bytes": total,
                "mib_per_second": total / elapsed / (1024 * 1024),
                "active_workers": workers,
                "eta_seconds": 0.0,
                "retry_budget_per_request": S3_RETRY_COUNT,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return elapsed


def _build_probe(source: Path, destination: Path) -> dict[str, int]:
    if source.is_file() and source.stat().st_size > 0:
        inputs = [source]
    else:
        inputs = sorted(
            (
                path
                for path in source.rglob("*")
                if path.is_file() and path.stat().st_size > 0
            ),
            key=lambda path: path.stat().st_size,
            reverse=True,
        )
    if not inputs:
        raise ValueError("cannot benchmark an empty publication")
    sizes: dict[str, int] = {}
    for index in range(PROBE_OBJECTS):
        source_path = inputs[index % len(inputs)]
        remaining = min(source_path.stat().st_size, PROBE_MAX_OBJECT_BYTES)
        target = destination / f"probe_{index:03d}.bin"
        with source_path.open("rb") as source_handle, target.open("xb") as output:
            while remaining:
                chunk = source_handle.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                output.write(chunk)
                remaining -= len(chunk)
        sizes[target.name] = target.stat().st_size
    return sizes


def _remove_probe(prefix: str) -> None:
    for attempt in range(S3_RETRY_COUNT + 1):
        result = subprocess.run(
            [
                _s5cmd(),
                "--endpoint-url",
                _endpoint(),
                "--numworkers",
                str(DEFAULT_WORKERS),
                "--retry-count",
                str(S3_RETRY_COUNT),
                "rm",
                prefix.rstrip("/") + "/*",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0 and "no object found" not in result.stderr.lower():
            if attempt < S3_RETRY_COUNT:
                time.sleep(1.0)
                continue
            raise RuntimeError(f"could not clean S3 probe: {result.stderr.strip()}")
        if not _list_inventory(prefix):
            return
        if attempt < S3_RETRY_COUNT:
            time.sleep(1.0)
    _wait_for_inventory(prefix, {})


def benchmark_s3_workers(source: Path, destination: str) -> int:
    """Benchmark one representative object mix for reuse by the whole run."""

    probe_root = (
        destination.rstrip("/") + f".__upload_probe__/{uuid.uuid4().hex}"
    )
    rates: dict[int, float] = {}
    errors: dict[int, str] = {}
    with tempfile.TemporaryDirectory(prefix="rm-s3-probe-") as temporary:
        local = Path(temporary)
        expected = _build_probe(source, local)
        for workers in WORKER_CANDIDATES:
            remote = probe_root + f"/w{workers}"
            try:
                elapsed = _run_transfer(
                    _copy_command(
                        str(local) + "/",
                        remote + "/",
                        workers=workers,
                        object_count=len(expected),
                        no_clobber=True,
                    ),
                    phase=f"probe_w{workers}",
                    workers=workers,
                    expected=expected,
                )
                _wait_for_inventory(remote, expected)
                rates[workers] = sum(expected.values()) / elapsed
            except Exception as error:
                errors[workers] = f"{type(error).__name__}: {error}"
            finally:
                _remove_probe(remote)
    if not rates:
        raise RuntimeError(f"both S3 worker probes failed: {errors}")
    selected = 16 if rates.get(16, 0.0) > rates.get(32, 0.0) else 32
    if selected not in rates:
        selected = next(iter(rates))
    print(
        json.dumps(
            {
                "event": "s3_probe_complete",
                "bytes": sum(expected.values()),
                "mib_per_second": {
                    str(key): value / (1024 * 1024)
                    for key, value in sorted(rates.items())
                },
                "errors": errors,
                "selected_workers": selected,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return selected


def _wait_for_inventory(destination: str, expected: dict[str, int]) -> None:
    actual: dict[str, int] = {}
    for attempt in range(30):
        actual = _list_inventory(destination)
        if actual == expected:
            return
        if attempt < 29:
            time.sleep(1.0)
    raise RuntimeError(f"S3 inventory mismatch: actual={actual}, expected={expected}")


def _readback_verify(
    destination: str,
    expected_sizes: dict[str, int],
    expected_hashes: dict[str, str],
    *,
    workers: int,
) -> None:
    # The selected endpoint/s5cmd path does not expose ChecksumSHA256. Hash exactly
    # one bounded-parallel readback; do not add another local full-object pass.
    with tempfile.TemporaryDirectory(prefix="rm-s3-readback-") as temporary:
        root = Path(temporary)
        _run_transfer(
            _copy_command(
                destination.rstrip("/") + "/*",
                str(root) + "/",
                workers=workers,
                object_count=len(expected_sizes),
                no_clobber=False,
            ),
            phase="sha256_readback",
            workers=workers,
            expected=expected_sizes,
        )
        paths = {
            str(path.relative_to(root)): path
            for path in root.rglob("*")
            if path.is_file()
        }
        if {key: path.stat().st_size for key, path in paths.items()} != expected_sizes:
            raise RuntimeError("S3 SHA256 readback inventory mismatch")
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            hashes = dict(
                zip(paths, executor.map(_sha256, paths.values()), strict=True)
            )
        mismatch = sorted(
            key for key in expected_hashes if hashes.get(key) != expected_hashes[key]
        )
        if mismatch:
            raise RuntimeError(f"S3 SHA256 readback mismatch: {mismatch}")


def _verify_single_object(source: str, expected: Path) -> None:
    """Read back one small control marker to bind an interrupted resume."""

    with tempfile.TemporaryDirectory(prefix="rm-s3-control-readback-") as temporary:
        downloaded = Path(temporary) / expected.name
        _run_transfer(
            _copy_command(
                source,
                str(downloaded),
                workers=1,
                object_count=1,
                no_clobber=False,
            ),
            phase="control_readback",
            workers=1,
            expected={expected.name: expected.stat().st_size},
        )
        if downloaded.read_bytes() != expected.read_bytes():
            raise RuntimeError(f"S3 no-clobber conflict for {expected.name}")


def prepare_candidate_prefix(running: Path, destination: str) -> dict[str, object]:
    """Create RUNNING once or admit an interrupted publication for resumption."""

    running = running.resolve()
    if running.name != RUNNING_MARKER or not running.is_file():
        raise ValueError(f"expected a local {RUNNING_MARKER}: {running}")
    remote = _list_inventory(destination)
    if COMPLETE_MARKER in remote:
        raise FileExistsError(f"S3 output prefix is already complete: {destination}")
    if remote:
        if RUNNING_MARKER not in remote:
            raise RuntimeError(
                f"S3 no-clobber conflict: partial prefix lacks {RUNNING_MARKER}"
            )
        if remote[RUNNING_MARKER] != running.stat().st_size:
            raise RuntimeError(f"S3 no-clobber conflict for {RUNNING_MARKER}")
        _verify_single_object(
            destination.rstrip("/") + "/" + RUNNING_MARKER,
            running,
        )
        print(
            json.dumps(
                {
                    "event": "s3_candidate_resume",
                    "destination": destination.rstrip("/"),
                    "resumed_objects": len(remote),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return {"resumed": True, "objects": len(remote)}

    _run_transfer(
        _copy_command(
            str(running),
            destination.rstrip("/") + "/" + RUNNING_MARKER,
            workers=1,
            object_count=1,
            no_clobber=True,
        ),
        phase="candidate_running",
        workers=1,
        expected={RUNNING_MARKER: running.stat().st_size},
    )
    _wait_for_inventory(destination, {RUNNING_MARKER: running.stat().st_size})
    return {"resumed": False, "objects": 1}


def publish_directory(
    root: Path,
    destination: str,
    *,
    workers: int,
    require_sha256_readback: bool = False,
    allow_staged_complete: bool = False,
) -> dict[str, object]:
    """Upload missing payload objects and validate the final remote inventory."""

    root = root.resolve()
    if workers not in WORKER_CANDIDATES:
        raise ValueError(f"S3 publication workers must be 16 or 32, got {workers}")
    sizes, hashes = _load_expected(root, allow_complete=allow_staged_complete)
    remote = _list_inventory(destination)
    resumed = len(remote)
    missing = _validate_resume_inventory(remote, sizes)
    for attempt in range(S3_RETRY_COUNT):
        if not missing:
            break
        try:
            command, command_input = _missing_copy_batch(
                root,
                destination,
                missing,
                workers=workers,
            )
            _run_transfer(
                command,
                phase="formal_upload",
                workers=workers,
                expected={key: sizes[key] for key in missing},
                command_input=command_input,
            )
        except subprocess.CalledProcessError:
            if attempt + 1 == S3_RETRY_COUNT:
                raise
        missing = _validate_resume_inventory(_list_inventory(destination), sizes)
    if missing:
        raise RuntimeError(f"S3 upload exhausted retries: missing={missing}")
    _wait_for_inventory(destination, sizes)
    if require_sha256_readback:
        _readback_verify(destination, sizes, hashes, workers=workers)
    return {
        "workers": workers,
        "objects": len(sizes),
        "bytes": sum(sizes.values()),
        "resumed_objects": resumed,
        "validation_mode": (
            "bounded_parallel_sha256_readback"
            if require_sha256_readback
            else "s5cmd_transport_checksum_size_inventory"
        ),
        "sha256_readback": require_sha256_readback,
    }


def publish_complete_marker(root: Path, destination: str) -> None:
    """Commit COMPLETE last with no-clobber and validate the final inventory."""

    root = root.resolve()
    marker = root / COMPLETE_MARKER
    if not marker.is_file():
        raise FileNotFoundError(marker)
    sizes, _ = _load_expected(root, allow_complete=True)
    if _list_inventory(destination) != sizes:
        raise RuntimeError("payload inventory changed before COMPLETE commit")
    marker_uri = destination.rstrip("/") + "/" + COMPLETE_MARKER
    _run_transfer(
        _copy_command(
            str(marker), marker_uri, workers=1, object_count=1, no_clobber=True
        ),
        phase="complete_marker",
        workers=1,
        expected={COMPLETE_MARKER: marker.stat().st_size},
    )
    sizes[COMPLETE_MARKER] = marker.stat().st_size
    _wait_for_inventory(destination, sizes)
