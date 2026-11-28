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

"""Build and verify deterministic N2 checkpoint content manifests."""

import hashlib
import json
import os
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

_FORMAT = "n2_checkpoint_manifest"
_FORMAT_VERSION = 1
_HASH_CHUNK_SIZE = 1024 * 1024
_SELECTOR_PATHS = ("actor", "model.safetensors.index.json", "processor")


@dataclass(frozen=True)
class _PathState:
    identity: tuple[int, int]
    content_state: tuple[int, int, int]
    mode: int


@dataclass(frozen=True)
class _FileSnapshot:
    size: int
    sha256: str
    identity: tuple[int, int]
    content_state: tuple[int, int, int]
    content: bytes | bytearray | None = None


def _validated_root(checkpoint_root: Path) -> Path:
    try:
        root = checkpoint_root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(
            f"checkpoint root does not exist: {checkpoint_root}"
        ) from error
    if not root.is_dir():
        raise ValueError(f"checkpoint root is not a directory: {checkpoint_root}")
    return root


def _validated_relative_path(relative_path: str) -> str:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("checkpoint entries must use a non-empty relative path")

    posix_path = PurePosixPath(relative_path)
    windows_path = PureWindowsPath(relative_path)
    if (
        posix_path.is_absolute()
        or windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
        or ".." in posix_path.parts
        or ".." in windows_path.parts
        or posix_path.as_posix() == "."
    ):
        raise ValueError(
            f"checkpoint entry is not a safe relative path: {relative_path}"
        )
    return posix_path.as_posix()


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_within_root(
    root: Path, relative_path: str, *, missing_message: str
) -> tuple[Path, Path]:
    relative_path = _validated_relative_path(relative_path)
    candidate = root.joinpath(*PurePosixPath(relative_path).parts)
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"invalid checkpoint path: {relative_path}") from error
    if not _is_within(resolved, root):
        raise ValueError(
            f"checkpoint path resolves outside checkpoint root: {relative_path}"
        )
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(missing_message) from error
    if not _is_within(resolved, root):
        raise ValueError(
            f"checkpoint path resolves outside checkpoint root: {relative_path}"
        )
    return candidate, resolved


def _stat_identity(file_stat: os.stat_result) -> tuple[int, int]:
    return file_stat.st_dev, file_stat.st_ino


def _stat_content_state(file_stat: os.stat_result) -> tuple[int, int, int]:
    return file_stat.st_size, file_stat.st_mtime_ns, file_stat.st_ctime_ns


def _path_state(file_stat: os.stat_result) -> _PathState:
    return _PathState(
        identity=_stat_identity(file_stat),
        content_state=_stat_content_state(file_stat),
        mode=file_stat.st_mode,
    )


def _lstat_state(path: Path) -> _PathState | None:
    try:
        return _path_state(os.lstat(path))
    except FileNotFoundError:
        return None
    except OSError as error:
        raise ValueError(f"cannot inspect checkpoint selector path: {path}") from error


def _selector_states(root: Path) -> dict[str, _PathState | None]:
    return {
        relative_path: _lstat_state(root / relative_path)
        for relative_path in _SELECTOR_PATHS
    }


def _assert_selector_states(
    root: Path, expected_states: dict[str, _PathState | None]
) -> None:
    if _selector_states(root) != expected_states:
        raise ValueError("checkpoint selector changed during pinned read")


def _resolved_regular_file(
    root: Path, relative_path: str, *, missing_message: str
) -> tuple[Path, Path, os.stat_result]:
    candidate, resolved = _resolve_within_root(
        root, relative_path, missing_message=missing_message
    )
    try:
        target_stat = os.stat(resolved, follow_symlinks=False)
    except OSError as error:
        raise ValueError(missing_message) from error
    if not stat.S_ISREG(target_stat.st_mode):
        raise ValueError(missing_message)
    return candidate, resolved, target_stat


def _assert_snapshot_binding(
    root: Path, relative_path: str, snapshot: _FileSnapshot
) -> None:
    changed_message = f"checkpoint file changed during pinned read: {relative_path}"
    try:
        _, _, current_stat = _resolved_regular_file(
            root, relative_path, missing_message=changed_message
        )
    except ValueError as error:
        raise ValueError(changed_message) from error
    if (
        _stat_identity(current_stat) != snapshot.identity
        or _stat_content_state(current_stat) != snapshot.content_state
    ):
        raise ValueError(changed_message)


def _read_pinned_file(
    root: Path,
    relative_path: str,
    *,
    missing_message: str,
    capture_content: bool = False,
) -> _FileSnapshot:
    candidate, resolved, target_stat = _resolved_regular_file(
        root, relative_path, missing_message=missing_message
    )
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    changed_message = f"checkpoint file changed during pinned read: {relative_path}"
    try:
        descriptor = os.open(resolved, flags)
    except OSError as error:
        raise ValueError(changed_message) from error
    try:
        stream = os.fdopen(descriptor, "rb")
    except OSError as error:
        os.close(descriptor)
        raise ValueError(changed_message) from error

    with stream:
        opened_stat = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened_stat.st_mode) or _stat_identity(
            opened_stat
        ) != _stat_identity(target_stat):
            raise ValueError(changed_message)

        digest = hashlib.sha256()
        size = 0
        captured_content = bytearray() if capture_content else None
        for chunk in iter(lambda: stream.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
            size += len(chunk)
            if captured_content is not None:
                captured_content.extend(chunk)

        final_stat = os.fstat(stream.fileno())
        if (
            _stat_identity(final_stat) != _stat_identity(opened_stat)
            or _stat_content_state(final_stat) != _stat_content_state(opened_stat)
            or final_stat.st_size != size
        ):
            raise ValueError(changed_message)

    snapshot = _FileSnapshot(
        size=size,
        sha256=digest.hexdigest(),
        identity=_stat_identity(final_stat),
        content_state=_stat_content_state(final_stat),
        content=captured_content,
    )
    _assert_snapshot_binding(root, candidate.relative_to(root).as_posix(), snapshot)
    return snapshot


def _selected_file_snapshot(
    root: Path,
    relative_path: str,
    *,
    missing_message: str,
    known_snapshots: dict[str, _FileSnapshot],
    capture_content: bool = False,
) -> _FileSnapshot:
    snapshot = known_snapshots.get(relative_path)
    if snapshot is None:
        return _read_pinned_file(
            root,
            relative_path,
            missing_message=missing_message,
            capture_content=capture_content,
        )
    if capture_content and snapshot.content is None:
        raise ValueError(
            f"checkpoint index was not read from a pinned file: {relative_path}"
        )
    _assert_snapshot_binding(root, relative_path, snapshot)
    return snapshot


def _collect_directory_files(
    root: Path,
    relative_directory: str,
    known_snapshots: dict[str, _FileSnapshot],
) -> dict[str, _FileSnapshot]:
    directory, resolved_directory = _resolve_within_root(
        root,
        relative_directory,
        missing_message=f"checkpoint directory is missing: {relative_directory}",
    )
    if not resolved_directory.is_dir():
        raise ValueError(f"checkpoint path is not a directory: {relative_directory}")

    files: dict[str, _FileSnapshot] = {}

    def visit(current: Path, ancestor_directories: set[tuple[int, int]]) -> None:
        current_resolved = current.resolve(strict=True)
        directory_stat = os.stat(current_resolved, follow_symlinks=False)
        if not stat.S_ISDIR(directory_stat.st_mode):
            raise ValueError(
                f"checkpoint directory changed during pinned read: {current}"
            )
        initial_directory_state = _path_state(directory_stat)
        directory_id = _stat_identity(directory_stat)
        if directory_id in ancestor_directories:
            raise ValueError(
                f"checkpoint directory contains a symlink cycle: {current}"
            )

        next_ancestors = ancestor_directories | {directory_id}
        entries = sorted(current.iterdir(), key=lambda item: item.name)
        initial_entry_names = [entry.name for entry in entries]
        for entry in entries:
            relative_path = entry.relative_to(root).as_posix()
            _, resolved = _resolve_within_root(
                root,
                relative_path,
                missing_message=f"checkpoint content is missing: {relative_path}",
            )
            resolved_stat = os.stat(resolved, follow_symlinks=False)
            if stat.S_ISDIR(resolved_stat.st_mode):
                visit(entry, next_ancestors)
            elif stat.S_ISREG(resolved_stat.st_mode):
                files[relative_path] = _selected_file_snapshot(
                    root,
                    relative_path,
                    missing_message=f"checkpoint content is missing: {relative_path}",
                    known_snapshots=known_snapshots,
                )
            else:
                raise ValueError(
                    f"checkpoint content is not a regular file: {relative_path}"
                )

        changed_message = f"checkpoint directory changed during pinned read: {current}"
        try:
            final_resolved = current.resolve(strict=True)
            final_stat = os.stat(final_resolved, follow_symlinks=False)
            final_entry_names = sorted(entry.name for entry in current.iterdir())
        except (OSError, RuntimeError) as error:
            raise ValueError(changed_message) from error
        if (
            not _is_within(final_resolved, root)
            or not stat.S_ISDIR(final_stat.st_mode)
            or _path_state(final_stat) != initial_directory_state
            or final_entry_names != initial_entry_names
        ):
            raise ValueError(changed_message)

    visit(directory, set())
    return files


def _index_references(index_content: bytes | bytearray, index_name: str) -> set[str]:
    try:
        index = json.loads(index_content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid safetensors index: {index_name}") from error

    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"safetensors index has no shard references: {index_name}")

    references: set[str] = set()
    for reference in weight_map.values():
        if not isinstance(reference, str):
            raise ValueError(
                f"invalid shard reference in safetensors index: {index_name}"
            )
        normalized = _validated_relative_path(reference)
        if not normalized.endswith(".safetensors"):
            raise ValueError(
                f"invalid shard reference in safetensors index: {reference}"
            )
        references.add(normalized)
    return references


def _strict_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("duplicate JSON key")
        value[key] = item
    return value


def checkpoint_generator_root(
    checkpoint_root: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
) -> Path:
    """Return the one generator root pinned by all checkpoint config paths."""
    root = _validated_root(Path(checkpoint_root))
    manifest_path = Path(manifest_path)
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as error:
        raise ValueError(
            f"checkpoint manifest is unavailable: {manifest_path}"
        ) from error
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
        raise ValueError("manifest SHA256 mismatch")
    try:
        manifest = json.loads(
            manifest_bytes,
            object_pairs_hook=_strict_json_object,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError("invalid checkpoint manifest JSON") from error
    manifest_files = _validated_manifest_files(manifest)
    verify_checkpoint_manifest(root, manifest_path, expected_manifest_sha256)
    records = {item["path"]: (item["size"], item["sha256"]) for item in manifest_files}

    def load_object(relative_path: str, label: str) -> dict:
        snapshot = _read_pinned_file(
            root,
            relative_path,
            missing_message=f"checkpoint {label} is unavailable or invalid",
            capture_content=True,
        )
        expected = records.get(relative_path)
        if expected is None or (snapshot.size, snapshot.sha256) != expected:
            raise ValueError(f"checkpoint {label} does not match its manifest record")
        try:
            value = json.loads(
                snapshot.content,
                object_pairs_hook=_strict_json_object,
            )
        except (
            TypeError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            ValueError,
        ) as error:
            raise ValueError(f"checkpoint {label} is unavailable or invalid") from error
        if not isinstance(value, dict):
            raise ValueError(f"checkpoint {label} must be a regular JSON object")
        return value

    config = load_object("config.json", "config.json")
    processor_relative = "processor_config.json"
    if processor_relative not in records:
        processor_relative = "processor/processor_config.json"
    processor = load_object(processor_relative, "processor_config.json")
    text_encoder_cfg = config.get("text_encoder_cfg")
    processor_kwargs = processor.get("processor_kwargs")
    values = (
        text_encoder_cfg.get("text_encoder_pretrained_path")
        if isinstance(text_encoder_cfg, dict)
        else None,
        config.get("tokenizer_path"),
        processor_kwargs.get("tokenizer_path")
        if isinstance(processor_kwargs, dict)
        else None,
    )
    roots = []
    for value in values:
        if not isinstance(value, str) or not Path(value).expanduser().is_absolute():
            raise ValueError("checkpoint generator paths must be absolute strings")
        try:
            generator_root = Path(value).expanduser().resolve(strict=True)
            generator_stat = os.lstat(generator_root)
        except (OSError, RuntimeError) as error:
            raise ValueError("checkpoint generator path is unavailable") from error
        if not stat.S_ISDIR(generator_stat.st_mode):
            raise ValueError("checkpoint generator path must be a directory")
        roots.append(generator_root)
    if any(root != roots[0] for root in roots[1:]):
        raise ValueError("checkpoint tokenizer and text encoder paths do not match")
    return roots[0]


def _selected_checkpoint_files(
    root: Path,
    known_snapshots: dict[str, _FileSnapshot] | None = None,
) -> dict[str, _FileSnapshot]:
    known_snapshots = known_snapshots if known_snapshots is not None else {}
    selector_states = _selector_states(root)
    if selector_states["actor"] is not None:
        files = _collect_directory_files(root, "actor", known_snapshots)
        if not files:
            raise ValueError("empty actor checkpoint")
    else:
        if not any(root.iterdir()):
            raise ValueError("empty checkpoint")

        config = _selected_file_snapshot(
            root,
            "config.json",
            missing_message="HF checkpoint is missing config.json",
            known_snapshots=known_snapshots,
        )
        files = {"config.json": config}

        index_relative_path = "model.safetensors.index.json"
        if selector_states[index_relative_path] is not None:
            index_snapshot = _selected_file_snapshot(
                root,
                index_relative_path,
                missing_message="HF checkpoint is missing its safetensors index",
                known_snapshots=known_snapshots,
                capture_content=True,
            )
            files[index_relative_path] = index_snapshot
            if index_snapshot.content is None:
                raise ValueError(
                    "checkpoint index was not read from a pinned file: "
                    f"{index_relative_path}"
                )
            for reference in sorted(
                _index_references(index_snapshot.content, index_relative_path)
            ):
                files[reference] = _selected_file_snapshot(
                    root,
                    reference,
                    missing_message=f"missing indexed shard: {reference}",
                    known_snapshots=known_snapshots,
                )
        else:
            model_relative_path = "model.safetensors"
            files[model_relative_path] = _selected_file_snapshot(
                root,
                model_relative_path,
                missing_message="HF checkpoint is missing safetensors model content",
                known_snapshots=known_snapshots,
            )

        if selector_states["processor"] is not None:
            files.update(_collect_directory_files(root, "processor", known_snapshots))

    _assert_selector_states(root, selector_states)
    return files


def _complete_checkpoint_files(
    root: Path,
    known_snapshots: dict[str, _FileSnapshot],
) -> dict[str, _FileSnapshot]:
    """Read every regular checkpoint file while pinning the root directory."""
    root_stat = os.stat(root, follow_symlinks=False)
    initial_state = _path_state(root_stat)
    entries = sorted(root.iterdir(), key=lambda item: item.name)
    initial_names = [entry.name for entry in entries]
    files: dict[str, _FileSnapshot] = {}
    for entry in entries:
        relative_path = entry.relative_to(root).as_posix()
        _, resolved = _resolve_within_root(
            root,
            relative_path,
            missing_message=f"checkpoint content is missing: {relative_path}",
        )
        resolved_stat = os.stat(resolved, follow_symlinks=False)
        if stat.S_ISDIR(resolved_stat.st_mode):
            files.update(_collect_directory_files(root, relative_path, known_snapshots))
        elif stat.S_ISREG(resolved_stat.st_mode):
            files[relative_path] = _selected_file_snapshot(
                root,
                relative_path,
                missing_message=f"checkpoint content is missing: {relative_path}",
                known_snapshots=known_snapshots,
                capture_content=relative_path == "model.safetensors.index.json",
            )
        else:
            raise ValueError(
                f"checkpoint content is not a regular file: {relative_path}"
            )
    final_stat = os.stat(root, follow_symlinks=False)
    if (
        _path_state(final_stat) != initial_state
        or sorted(entry.name for entry in root.iterdir()) != initial_names
    ):
        raise ValueError(f"checkpoint directory changed during pinned read: {root}")
    return files


def build_checkpoint_manifest(checkpoint_root: Path) -> dict:
    """Build a deterministic content manifest for an N2 checkpoint.

    Args:
        checkpoint_root: Hugging Face checkpoint or RLinf resume directory.

    Returns:
        A manifest dictionary with sorted file records.

    Raises:
        ValueError: If required checkpoint content is absent or unsafe.
    """
    root = _validated_root(checkpoint_root)
    selected_files = _selected_checkpoint_files(root)
    complete_files = _complete_checkpoint_files(root, selected_files)
    if not complete_files:
        raise ValueError("checkpoint file set is empty")

    return {
        "format": _FORMAT,
        "format_version": _FORMAT_VERSION,
        "files": [
            {
                "path": relative_path,
                "size": snapshot.size,
                "sha256": snapshot.sha256,
            }
            for relative_path, snapshot in sorted(complete_files.items())
        ],
    }


def _canonical_json(manifest: dict) -> str:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n"


def write_checkpoint_manifest(checkpoint_root: Path, output: Path) -> str:
    """Atomically write a canonical checkpoint manifest and return its SHA256."""
    serialized = _canonical_json(build_checkpoint_manifest(checkpoint_root))
    output = Path(output)
    temporary_path: str | None = None
    try:
        descriptor, temporary_path = tempfile.mkstemp(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output)
        temporary_path = None
    finally:
        if temporary_path is not None:
            try:
                os.unlink(temporary_path)
            except FileNotFoundError:
                pass
    return hashlib.sha256(serialized.encode()).hexdigest()


def _validated_manifest_files(manifest: object) -> list[dict]:
    if not isinstance(manifest, dict):
        raise ValueError("invalid checkpoint manifest")
    if set(manifest) != {"format", "format_version", "files"}:
        raise ValueError("invalid checkpoint manifest schema")
    if not isinstance(manifest["format"], str) or manifest["format"] != _FORMAT:
        raise ValueError("invalid checkpoint manifest format")
    if (
        not isinstance(manifest["format_version"], int)
        or isinstance(manifest["format_version"], bool)
        or manifest["format_version"] != _FORMAT_VERSION
    ):
        raise ValueError("unsupported checkpoint manifest version")

    files = manifest["files"]
    if not isinstance(files, list) or not files:
        raise ValueError("checkpoint manifest has an empty file set")
    return files


def _validate_manifest_selection(
    paths: set[str], selected_files: dict[str, _FileSnapshot]
) -> None:
    selected_paths = set(selected_files)
    index_relative_path = "model.safetensors.index.json"
    if index_relative_path in paths and index_relative_path in selected_files:
        index_content = selected_files[index_relative_path].content
        if index_content is None:
            raise ValueError(
                f"checkpoint index was not read from a pinned file: {index_relative_path}"
            )
        references = _index_references(index_content, index_relative_path)
        missing_references = references - paths
        if missing_references:
            missing = sorted(missing_references)[0]
            raise ValueError(f"index reference missing from manifest: {missing}")
    if not selected_paths.issubset(paths):
        missing = sorted(selected_paths - paths)
        raise ValueError(
            f"checkpoint file set mismatch: missing={missing}, unexpected=[]"
        )


def verify_checkpoint_manifest(
    checkpoint_root: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
) -> None:
    """Verify a pinned manifest and every file it lists.

    The manifest SHA256 is checked before the manifest is parsed or checkpoint
    content is inspected.

    Raises:
        ValueError: If the manifest is untrusted, invalid, or content has drifted.
    """
    manifest_path = Path(manifest_path)
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as error:
        raise ValueError(
            f"checkpoint manifest is unavailable: {manifest_path}"
        ) from error
    actual_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if actual_manifest_sha256 != expected_manifest_sha256:
        raise ValueError("manifest SHA256 mismatch")

    try:
        manifest = json.loads(manifest_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid checkpoint manifest JSON") from error
    manifest_files = _validated_manifest_files(manifest)
    root = _validated_root(checkpoint_root)

    paths: list[str] = []
    seen_paths: set[str] = set()
    verified_snapshots: dict[str, _FileSnapshot] = {}
    for item in manifest_files:
        if not isinstance(item, dict) or set(item) != {"path", "size", "sha256"}:
            raise ValueError("invalid checkpoint manifest file record")
        relative_path = _validated_relative_path(item["path"])
        if relative_path in seen_paths:
            raise ValueError(f"duplicate checkpoint manifest path: {relative_path}")
        if (
            not isinstance(item["size"], int)
            or isinstance(item["size"], bool)
            or item["size"] < 0
            or not isinstance(item["sha256"], str)
            or len(item["sha256"]) != 64
            or any(character not in "0123456789abcdef" for character in item["sha256"])
        ):
            raise ValueError(f"invalid checkpoint manifest record: {relative_path}")

        snapshot = _read_pinned_file(
            root,
            relative_path,
            missing_message=f"content mismatch for {relative_path}: file is missing",
            capture_content=relative_path == "model.safetensors.index.json",
        )
        if snapshot.size != item["size"] or snapshot.sha256 != item["sha256"]:
            raise ValueError(f"content mismatch for {relative_path}")
        paths.append(relative_path)
        seen_paths.add(relative_path)
        verified_snapshots[relative_path] = snapshot

    if paths != sorted(paths):
        raise ValueError("checkpoint manifest files are not sorted")
    selected_files = _selected_checkpoint_files(root, verified_snapshots)
    _validate_manifest_selection(seen_paths, selected_files)
    complete_files = _complete_checkpoint_files(root, verified_snapshots)
    if set(complete_files) != seen_paths:
        missing = sorted(set(complete_files) - seen_paths)
        unexpected = sorted(seen_paths - set(complete_files))
        raise ValueError(
            f"checkpoint file set mismatch: missing={missing}, unexpected={unexpected}"
        )


__all__ = [
    "build_checkpoint_manifest",
    "checkpoint_generator_root",
    "verify_checkpoint_manifest",
    "write_checkpoint_manifest",
]
