"""Fail-closed validation for the formal N2 LIBERO parity artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType
from typing import Mapping

PROTOCOL_NAME = "n2-libero-spatial-parity-v1"

_APPROVED_ARTIFACT_PARENT = Path(
    "/data/INPUT_REQUIRED"
)

_FORMAL_VALUES = {
    "protocol": PROTOCOL_NAME,
    "observation_codec": "raw",
    "precision": "bf16",
    "num_action_steps": 4,
    "num_video_steps": 2,
    "shift": 5.0,
    "action_guidance_scale": 1.0,
    "video_guidance_scale": 1.0,
    "joint_denoise": True,
    "kv_cache_cond": True,
    "seed": 42,
    "predict_video": False,
    "external_prompt_cache": False,
    "torch_compile": False,
    "action_chunk_size": 16,
    "action_dim": 7,
    "padded_action_horizon": 40,
}
_PROVENANCE_KEYS = {
    "groot_root",
    "groot_commit",
    "groot_tree_sha256",
    "groot_bundle_manifest_path",
    "checkpoint_manifest_path",
    "checkpoint_manifest_sha256",
    "language_cache_manifest_sha256",
}
_PUBLICATION_KEYS = {
    "artifact_format_version",
    "backing_basename",
    "backing_root",
    "groot_commit",
    "protocol",
    "public_basename",
    "public_root",
    "publication_kind",
    "rlinf_commit",
    "schema",
}
_PUBLICATION_PROTOCOL_KEYS = {
    "artifact_public_root",
    "artifact_backing_root",
    "artifact_publication_manifest_path",
    "artifact_publication_manifest_sha256",
}
_PROTOCOL_KEYS = set(_FORMAL_VALUES) | _PROVENANCE_KEYS | _PUBLICATION_PROTOCOL_KEYS
_COMMIT_PATTERN = re.compile(r"^[0-9a-f]{40}$")
_PUBLIC_BASENAME_PATTERN = re.compile(
    r"^g[0-9a-f]{12}-r[0-9a-f]{12}-checkpoint-2000-v2$"
)
_BACKING_TOKEN_PATTERN = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class PublicationIdentity:
    public_root: Path
    public_basename: str
    backing_root: Path
    backing_basename: str
    publication_manifest_path: Path
    publication_manifest_sha256: str
    groot_commit: str
    rlinf_commit: str


@dataclass(frozen=True)
class PreparedBackingIdentity:
    public_root: Path
    backing_root: Path
    backing_device: int
    backing_inode: int


@dataclass(frozen=True)
class N2ParityManifest:
    protocol: str
    groot_root: Path
    groot_commit: str
    groot_tree_sha256: str
    checkpoint_manifest_sha256: str
    language_cache_manifest_sha256: str
    groot_bundle_manifest_path: Path
    checkpoint_manifest_path: Path
    groot_files: Mapping[str, str]
    checkpoint_files: Mapping[str, tuple[int, str]]
    protocol_manifest_path: Path
    protocol_manifest_sha256: str
    publication: PublicationIdentity


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def reject_amlfs_07_path(path: str | Path) -> Path:
    """Resolve existing path components and reject the read-only AMLFS-07 tree."""
    resolved = Path(path).expanduser().resolve(strict=False)
    forbidden = Path("/mnt/amlfs-07")
    if resolved == forbidden or resolved.is_relative_to(forbidden):
        raise ValueError("formal outputs cannot be written to AMLFS-07")
    return resolved


def require_amlfs_01_path(path: str | Path) -> Path:
    """Require a production publication path to stay below AMLFS-01."""
    lexical = Path(path).expanduser()
    if not lexical.is_absolute():
        raise ValueError("formal production roots must be absolute below AMLFS-01")
    resolved = reject_amlfs_07_path(lexical)
    allowed = Path("/mnt/amlfs-01")
    if (
        lexical == allowed
        or not lexical.is_relative_to(allowed)
        or resolved == allowed
        or not resolved.is_relative_to(allowed)
    ):
        raise ValueError("formal production roots must be below AMLFS-01")
    return resolved


def _require_test_only_root_path(path: str | Path, test_root: str | Path) -> Path:
    """Allow pytest subprocesses to exercise publication under one temp root."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        raise ValueError("temporary publication roots are test-only")
    allowed = Path(test_root).expanduser().resolve(strict=True)
    resolved = reject_amlfs_07_path(path)
    lexical = Path(path).expanduser()
    if (
        not lexical.is_absolute()
        or not lexical.is_relative_to(allowed)
        or not resolved.is_relative_to(allowed)
    ):
        raise ValueError("test publication root escapes the explicit test root")
    return resolved


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _load_json(path: Path, label: str) -> tuple[dict, str]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        before = os.fstat(descriptor)
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 1024 * 1024):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    except OSError as error:
        raise ValueError(f"{label} could not be read") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"{label} must be a regular file")
    bound_fields = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    if any(getattr(before, name) != getattr(after, name) for name in bound_fields):
        raise ValueError(f"{label} changed while being read")
    payload = b"".join(chunks)
    try:
        value = json.loads(payload, object_pairs_hook=_strict_object)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        if "duplicate JSON key" in str(error):
            raise
        raise ValueError(f"{label} is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain an object")
    return value, hashlib.sha256(payload).hexdigest()


def _require_keys(value: object, expected: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{label} schema does not match the contract")
    return value


def _resolved_absolute_path(value: object, label: str) -> Path:
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError(f"{label} must be absolute")
    path = Path(value)
    if path.resolve() != path:
        raise ValueError(f"{label} must be resolved")
    return path


def _safe_relative_path(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} path is invalid")
    posix = PurePosixPath(value)
    windows = PureWindowsPath(value)
    if (
        posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or ".." in posix.parts
        or ".." in windows.parts
        or posix.as_posix() == "."
    ):
        raise ValueError(f"{label} path is invalid: {value}")
    return posix.as_posix()


def _load_groot_bundle(manifest: dict) -> tuple[Path, Path, Mapping[str, str]]:
    root = _resolved_absolute_path(manifest["groot_root"], "protocol Groot root")
    if not root.is_dir():
        raise ValueError("protocol Groot root must be an immutable directory")
    mutable_root = Path("/workspace/groot")
    if root == mutable_root or root.is_relative_to(mutable_root):
        raise ValueError("protocol manifest cannot use mutable /workspace/groot")

    bundle_path = _resolved_absolute_path(
        manifest["groot_bundle_manifest_path"], "protocol bundle manifest path"
    )
    if not bundle_path.is_relative_to(root):
        raise ValueError("protocol bundle manifest path must be inside the Groot root")
    bundle, actual_sha256 = _load_json(bundle_path, "Groot bundle manifest")
    if actual_sha256 != manifest["groot_tree_sha256"]:
        raise ValueError("Groot bundle manifest SHA256 does not match")
    _require_keys(
        bundle, {"format", "format_version", "commit", "files"}, "Groot bundle manifest"
    )
    if (
        bundle["format"] != "groot_source_bundle"
        or type(bundle["format_version"]) is not int
        or bundle["format_version"] != 1
    ):
        raise ValueError("Groot bundle manifest format is invalid")
    if bundle["commit"] != manifest["groot_commit"]:
        raise ValueError("Groot bundle commit does not match the protocol manifest")
    files = bundle["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("Groot bundle manifest files must be a nonempty object")

    verified: dict[str, str] = {}
    for value, expected in files.items():
        relative = _safe_relative_path(value, "Groot bundle")
        if not _is_sha256(expected):
            raise ValueError("Groot bundle file SHA256 is invalid")
        path = root.joinpath(*PurePosixPath(relative).parts)
        try:
            path_stat = os.lstat(path)
        except OSError as error:
            raise ValueError(f"Groot bundle file is missing: {relative}") from error
        if (
            path.resolve() != path
            or not stat.S_ISREG(path_stat.st_mode)
            or _sha256_file(path) != expected
        ):
            raise ValueError(f"Groot bundle hash mismatch: {relative}")
        verified[relative] = expected
    return root, bundle_path, MappingProxyType(verified)


def _load_checkpoint_manifest(
    manifest: dict,
) -> tuple[Path, Mapping[str, tuple[int, str]]]:
    path = _resolved_absolute_path(
        manifest["checkpoint_manifest_path"], "checkpoint manifest path"
    )
    value, actual_sha256 = _load_json(path, "checkpoint manifest")
    if actual_sha256 != manifest["checkpoint_manifest_sha256"]:
        raise ValueError("checkpoint manifest SHA256 does not match")
    _require_keys(value, {"format", "format_version", "files"}, "checkpoint manifest")
    if (
        value["format"] != "n2_checkpoint_manifest"
        or type(value["format_version"]) is not int
        or value["format_version"] != 1
    ):
        raise ValueError("checkpoint manifest format is invalid")
    records = value["files"]
    if not isinstance(records, list) or not records:
        raise ValueError("checkpoint manifest has an empty file set")
    ordered: list[str] = []
    verified: dict[str, tuple[int, str]] = {}
    for item in records:
        record = _require_keys(
            item, {"path", "size", "sha256"}, "checkpoint manifest file record"
        )
        relative = _safe_relative_path(record["path"], "checkpoint manifest")
        if relative in ordered:
            raise ValueError(f"duplicate checkpoint manifest path: {relative}")
        if (
            type(record["size"]) is not int
            or record["size"] < 0
            or not _is_sha256(record["sha256"])
        ):
            raise ValueError(f"checkpoint manifest record is invalid: {relative}")
        ordered.append(relative)
        verified[relative] = (record["size"], record["sha256"])
    if ordered != sorted(ordered):
        raise ValueError("checkpoint manifest files must be sorted")
    return path, MappingProxyType(verified)


def _absolute_lexical_path(value: object, label: str) -> Path:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be absolute")
    path = Path(value)
    if not path.is_absolute() or path != Path(os.path.normpath(value)):
        raise ValueError(f"{label} must be an absolute normalized path")
    return path


def _physical_protocol_path(path: str | Path) -> Path:
    supplied = Path(path)
    if not supplied.is_absolute():
        raise ValueError("N2 parity protocol manifest path must be absolute")
    try:
        supplied_stat = os.lstat(supplied)
        resolved = supplied.resolve(strict=True)
        resolved_stat = os.lstat(resolved)
    except (OSError, RuntimeError) as error:
        raise ValueError("N2 parity protocol manifest could not be resolved") from error
    if not stat.S_ISREG(supplied_stat.st_mode) or not stat.S_ISREG(
        resolved_stat.st_mode
    ):
        raise ValueError("N2 parity protocol manifest must be a regular file")
    if (supplied_stat.st_dev, supplied_stat.st_ino) != (
        resolved_stat.st_dev,
        resolved_stat.st_ino,
    ):
        raise ValueError("N2 parity protocol manifest inode changed during resolution")
    return resolved


def _parse_n2_parity_manifest(path: str | Path) -> N2ParityManifest:
    protocol_path = _physical_protocol_path(path)
    value, protocol_sha256 = _load_json(protocol_path, "N2 parity protocol manifest")
    _require_keys(value, _PROTOCOL_KEYS, "N2 parity protocol manifest")
    for name, expected in _FORMAL_VALUES.items():
        actual = value[name]
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"protocol manifest {name} must be exactly {expected!r}")
    commit = value["groot_commit"]
    if not isinstance(commit, str) or _COMMIT_PATTERN.fullmatch(commit) is None:
        raise ValueError("protocol manifest Groot commit is invalid")
    for name in (
        "groot_tree_sha256",
        "checkpoint_manifest_sha256",
        "language_cache_manifest_sha256",
        "artifact_publication_manifest_sha256",
    ):
        if not _is_sha256(value[name]):
            raise ValueError(f"protocol manifest {name} is invalid")

    approved_parent = _APPROVED_ARTIFACT_PARENT
    try:
        parent_stat = os.lstat(approved_parent)
    except OSError as error:
        raise ValueError(
            "approved artifact publication parent is unavailable"
        ) from error
    if (
        not approved_parent.is_absolute()
        or approved_parent.resolve(strict=True) != approved_parent
        or not stat.S_ISDIR(parent_stat.st_mode)
    ):
        raise ValueError(
            "approved artifact publication parent must be a real directory"
        )

    public_root = _absolute_lexical_path(
        value["artifact_public_root"], "artifact public root"
    )
    backing_root = _resolved_absolute_path(
        value["artifact_backing_root"], "artifact backing root"
    )
    if public_root.parent != approved_parent or backing_root.parent != approved_parent:
        raise ValueError("artifact publication roots must use the approved parent")
    public_basename = public_root.name
    backing_basename = backing_root.name
    if _PUBLIC_BASENAME_PATTERN.fullmatch(public_basename) is None:
        raise ValueError("artifact public basename is invalid")
    backing_prefix = f".{public_basename}.backing-"
    if (
        not backing_basename.startswith(backing_prefix)
        or _BACKING_TOKEN_PATTERN.fullmatch(backing_basename[len(backing_prefix) :])
        is None
    ):
        raise ValueError("artifact backing basename is invalid")
    try:
        backing_stat = os.lstat(backing_root)
    except OSError as error:
        raise ValueError("artifact backing root is unavailable") from error
    if not stat.S_ISDIR(backing_stat.st_mode) or backing_root.resolve() != backing_root:
        raise ValueError("artifact backing root must be a real directory")
    if backing_stat.st_dev != parent_stat.st_dev:
        raise ValueError("artifact parent and backing must use one filesystem")

    expected_protocol_path = backing_root / "manifests" / "protocol.manifest.json"
    if protocol_path != expected_protocol_path:
        raise ValueError(
            "N2 parity protocol manifest is outside the fixed backing layout"
        )
    publication_path = _resolved_absolute_path(
        value["artifact_publication_manifest_path"],
        "artifact publication manifest path",
    )
    expected_publication_path = (
        backing_root / "manifests" / "artifact-publication.manifest.json"
    )
    if publication_path != expected_publication_path:
        raise ValueError("artifact publication manifest is outside the fixed layout")
    publication, publication_sha256 = _load_json(
        publication_path, "artifact publication manifest"
    )
    if publication_sha256 != value["artifact_publication_manifest_sha256"]:
        raise ValueError("artifact publication manifest SHA256 does not match")
    _require_keys(publication, _PUBLICATION_KEYS, "artifact publication manifest")
    if (
        type(publication["artifact_format_version"]) is not int
        or publication["artifact_format_version"] != 2
        or publication["schema"] != "n2-artifact-publication-v1"
        or publication["publication_kind"] != "relative-sibling-symlink"
        or publication["protocol"] != PROTOCOL_NAME
    ):
        raise ValueError("artifact publication manifest identity is invalid")
    rlinf_commit = publication["rlinf_commit"]
    publication_groot_commit = publication["groot_commit"]
    if (
        not isinstance(rlinf_commit, str)
        or _COMMIT_PATTERN.fullmatch(rlinf_commit) is None
        or not isinstance(publication_groot_commit, str)
        or _COMMIT_PATTERN.fullmatch(publication_groot_commit) is None
    ):
        raise ValueError("artifact publication commits are invalid")
    expected_public_basename = (
        f"g{publication_groot_commit[:12]}-r{rlinf_commit[:12]}-checkpoint-2000-v2"
    )
    if public_basename != expected_public_basename:
        raise ValueError("artifact public basename commit prefixes do not match")
    expected_publication_values = {
        "public_root": str(public_root),
        "public_basename": public_basename,
        "backing_root": str(backing_root),
        "backing_basename": backing_basename,
        "groot_commit": commit,
    }
    for name, expected in expected_publication_values.items():
        if publication[name] != expected:
            raise ValueError(f"artifact publication {name} does not match protocol")

    expected_groot_root = backing_root / "sources" / "groot"
    expected_bundle_path = expected_groot_root / "groot.bundle.manifest.json"
    expected_checkpoint_path = backing_root / "checkpoint" / "checkpoint.manifest.json"
    if value["groot_root"] != str(expected_groot_root):
        raise ValueError("protocol Groot root is outside the fixed backing layout")
    if value["groot_bundle_manifest_path"] != str(expected_bundle_path):
        raise ValueError("protocol Groot manifest is outside the fixed backing layout")
    if value["checkpoint_manifest_path"] != str(expected_checkpoint_path):
        raise ValueError("checkpoint manifest is outside the fixed backing layout")

    root, bundle_path, files = _load_groot_bundle(value)
    checkpoint_path, checkpoint_files = _load_checkpoint_manifest(value)
    publication_identity = PublicationIdentity(
        public_root=public_root,
        public_basename=public_basename,
        backing_root=backing_root,
        backing_basename=backing_basename,
        publication_manifest_path=publication_path,
        publication_manifest_sha256=publication_sha256,
        groot_commit=commit,
        rlinf_commit=rlinf_commit,
    )
    return N2ParityManifest(
        protocol=value["protocol"],
        groot_root=root,
        groot_commit=commit,
        groot_tree_sha256=value["groot_tree_sha256"],
        checkpoint_manifest_sha256=value["checkpoint_manifest_sha256"],
        language_cache_manifest_sha256=value["language_cache_manifest_sha256"],
        groot_bundle_manifest_path=bundle_path,
        checkpoint_manifest_path=checkpoint_path,
        groot_files=files,
        checkpoint_files=checkpoint_files,
        protocol_manifest_path=protocol_path,
        protocol_manifest_sha256=protocol_sha256,
        publication=publication_identity,
    )


def _validate_committed_publication(identity: PublicationIdentity) -> None:
    try:
        public_stat = os.lstat(identity.public_root)
    except OSError as error:
        raise ValueError("artifact public publication root is unavailable") from error
    if not stat.S_ISLNK(public_stat.st_mode):
        raise ValueError("artifact public root must be a symlink")
    target = os.readlink(identity.public_root)
    if target != identity.backing_basename:
        raise ValueError("artifact public symlink target does not match")
    if Path(target).name != target or target in {".", ".."}:
        raise ValueError(
            "artifact public symlink target must be one relative component"
        )
    backing_stat = os.lstat(identity.backing_root)
    if not stat.S_ISDIR(backing_stat.st_mode):
        raise ValueError("artifact backing root must be a real directory")
    if identity.public_root.resolve(strict=True) != identity.backing_root:
        raise ValueError("artifact public symlink resolves to another backing")


def _validate_prepared_publication(
    identity: PublicationIdentity, prepared: PreparedBackingIdentity
) -> None:
    if identity.public_root != prepared.public_root:
        raise ValueError("prepared public root does not match protocol")
    if identity.backing_root != prepared.backing_root:
        raise ValueError("prepared backing root does not match protocol")
    if identity.public_root.exists() or identity.public_root.is_symlink():
        raise ValueError("prepared public root must be absent")
    backing_stat = os.lstat(identity.backing_root)
    if (backing_stat.st_dev, backing_stat.st_ino) != (
        prepared.backing_device,
        prepared.backing_inode,
    ):
        raise ValueError("prepared backing inode changed")
    if stat.S_IMODE(backing_stat.st_mode) != 0o700:
        raise ValueError("prepared backing root must have mode 0700")


def load_n2_parity_manifest(path: str | Path) -> N2ParityManifest:
    """Load an exact formal protocol manifest from a committed publication."""
    if "GR00T_CACHED_DIR" in os.environ:
        raise RuntimeError("GR00T_CACHED_DIR is forbidden for formal N2 evaluation")
    manifest = _parse_n2_parity_manifest(path)
    _validate_committed_publication(manifest.publication)
    return manifest


def _load_prepared_n2_parity_manifest(
    path: str | Path, *, prepared: PreparedBackingIdentity
) -> N2ParityManifest:
    """Load builder-private artifacts before the public commit pointer exists."""
    if not isinstance(prepared, PreparedBackingIdentity):
        raise TypeError("prepared publication identity is required")
    if "GR00T_CACHED_DIR" in os.environ:
        raise RuntimeError("GR00T_CACHED_DIR is forbidden for formal N2 evaluation")
    manifest = _parse_n2_parity_manifest(path)
    _validate_prepared_publication(manifest.publication, prepared)
    return manifest


def assert_canonical_groot_imports(manifest: N2ParityManifest) -> None:
    """Require every already-imported Groot module to come from the bundle."""
    import groot

    imported = Path(groot.__file__).resolve()
    if not imported.is_relative_to(manifest.groot_root):
        raise RuntimeError(f"imported Groot root {imported} != {manifest.groot_root}")
    for name, module in tuple(sys.modules.items()):
        if name != "groot" and not name.startswith("groot."):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is None:
            continue
        path = Path(module_file).resolve()
        if not path.is_relative_to(manifest.groot_root):
            raise RuntimeError(f"imported Groot root {path} != {manifest.groot_root}")
        relative = path.relative_to(manifest.groot_root).as_posix()
        expected = manifest.groot_files.get(relative)
        if expected is None or _sha256_file(path) != expected:
            raise RuntimeError(f"Groot bundle hash mismatch: {relative}")


def assert_language_cache_manifest(
    manifest: N2ParityManifest, cache_manifest_path: str | Path
) -> None:
    """Bind the offline cache bytes to both protocol and checkpoint identity."""
    cache_path = Path(cache_manifest_path)
    if not cache_path.is_absolute() or cache_path.resolve() != cache_path:
        raise ValueError("language cache manifest path must be absolute and resolved")
    value, digest = _load_json(cache_path, "language cache manifest")
    if digest != manifest.language_cache_manifest_sha256:
        raise ValueError("language cache manifest SHA256 does not match the protocol")
    source = value.get("source")
    if not isinstance(source, dict) or set(source) != {
        "checkpoint_manifest_sha256",
        "generator",
    }:
        raise ValueError("language cache checkpoint manifest SHA256 is required")
    if source["checkpoint_manifest_sha256"] != manifest.checkpoint_manifest_sha256:
        raise ValueError("language cache checkpoint manifest SHA256 does not match")
    generator = _require_keys(
        source["generator"],
        {"groot", "max_language_length", "output_dtype", "text_encoder"},
        "language cache generator",
    )
    groot = _require_keys(
        generator["groot"],
        {"bundle_manifest_sha256", "commit"},
        "language cache generator Groot identity",
    )
    if groot["commit"] != manifest.groot_commit:
        raise ValueError("language cache generator Groot commit does not match")
    if groot["bundle_manifest_sha256"] != manifest.groot_tree_sha256:
        raise ValueError("language cache generator Groot bundle SHA256 does not match")
    if generator["max_language_length"] != 512:
        raise ValueError("language cache generator max language length must be 512")
    if generator["output_dtype"] != "bfloat16":
        raise ValueError("language cache generator output dtype must be bfloat16")


def verify_checkpoint_files(
    manifest: N2ParityManifest, checkpoint_root: str | Path
) -> None:
    """Verify the complete checkpoint inventory against the pinned manifest."""
    root = Path(checkpoint_root)
    if not root.is_absolute() or root.resolve() != root or not root.is_dir():
        raise ValueError(
            "formal checkpoint root must be an absolute resolved directory"
        )
    if manifest.checkpoint_manifest_path.is_relative_to(root):
        raise ValueError("checkpoint manifest must reside outside the checkpoint root")
    if (
        _sha256_file(manifest.checkpoint_manifest_path)
        != manifest.checkpoint_manifest_sha256
    ):
        raise ValueError("checkpoint manifest changed after verification")
    actual: set[str] = set()
    for directory, directories, filenames in os.walk(root, followlinks=False):
        for name in directories:
            path = Path(directory, name)
            if path.is_symlink():
                raise ValueError(
                    f"checkpoint contains a symlink: {path.relative_to(root).as_posix()}"
                )
        for name in filenames:
            path = Path(directory, name)
            relative = path.relative_to(root).as_posix()
            path_stat = os.lstat(path)
            if path.is_symlink() or not stat.S_ISREG(path_stat.st_mode):
                raise ValueError(f"checkpoint contains a non-regular entry: {relative}")
            actual.add(relative)
    declared = set(manifest.checkpoint_files)
    extra = sorted(actual - declared)
    missing = sorted(declared - actual)
    if extra:
        raise ValueError(f"undeclared checkpoint file: {extra[0]}")
    if missing:
        raise ValueError(
            f"checkpoint content mismatch for {missing[0]}: file is missing"
        )
    for relative, (size, digest) in manifest.checkpoint_files.items():
        path = root.joinpath(*PurePosixPath(relative).parts)
        path_stat = os.lstat(path)
        if path_stat.st_size != size or _sha256_file(path) != digest:
            raise ValueError(f"checkpoint content mismatch for {relative}")


def verify_checkpoint_generator_binding(
    manifest: N2ParityManifest,
    checkpoint_root: str | Path,
    cache_text_encoder_root: str | Path,
) -> Path:
    """Reverify the checkpoint and bind the cache to its configured generator."""
    from rlinf.models.embodiment.n2.checkpoint_manifest import (
        checkpoint_generator_root,
    )

    checkpoint_root = Path(checkpoint_root)
    bound_root = checkpoint_generator_root(
        checkpoint_root,
        manifest.checkpoint_manifest_path,
        manifest.checkpoint_manifest_sha256,
    )
    try:
        cache_root = Path(cache_text_encoder_root).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("language cache generator root is unavailable") from error
    if cache_root != bound_root:
        raise ValueError(
            "language cache generator root does not match checkpoint generator root"
        )
    expected_root = manifest.publication.backing_root / "cache" / "cosmos-encoder"
    try:
        expected_stat = os.lstat(expected_root)
        expected_resolved = expected_root.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("fixed generator root is unavailable") from error
    if (
        not expected_root.is_absolute()
        or expected_resolved != expected_root
        or not stat.S_ISDIR(expected_stat.st_mode)
    ):
        raise ValueError("fixed generator root must be a resolved real directory")
    if bound_root != expected_root:
        raise ValueError("generator root is outside the fixed artifact layout")
    return bound_root


def reverify_n2_parity_artifacts(
    manifest: N2ParityManifest,
    *,
    protocol_manifest_path: str | Path,
    cache_manifest_path: str | Path,
    checkpoint_root: str | Path,
) -> None:
    """Revalidate the complete formal identity immediately before model return."""
    current = load_n2_parity_manifest(protocol_manifest_path)
    if current != manifest:
        raise RuntimeError("N2 parity protocol identity changed during model load")
    fixed_paths = {
        "language cache manifest": (
            Path(cache_manifest_path),
            current.publication.backing_root / "cache" / "cache.manifest.json",
        ),
        "checkpoint root": (
            Path(checkpoint_root),
            current.publication.backing_root / "checkpoint" / "checkpoint-2000",
        ),
    }
    for label, (actual, expected) in fixed_paths.items():
        if (
            not actual.is_absolute()
            or actual != expected
            or actual.resolve() != expected
        ):
            raise ValueError(f"{label} is outside the fixed backing layout")
    assert_language_cache_manifest(current, cache_manifest_path)
    verified_cache = _load_language_cache_verification_data(
        Path(cache_manifest_path).resolve(),
        current.language_cache_manifest_sha256,
        expected_checkpoint_manifest_sha256=current.checkpoint_manifest_sha256,
    )
    verify_checkpoint_generator_binding(
        current,
        checkpoint_root,
        verified_cache.text_encoder_root,
    )
    assert_canonical_groot_imports(current)


def verify_n2_parity_artifacts(
    *,
    protocol_manifest_path: str | Path,
    groot_bundle: str | Path,
    groot_bundle_sha256: str,
    checkpoint_manifest_path: str | Path,
    checkpoint_root: str | Path,
    cache_manifest_path: str | Path,
) -> N2ParityManifest:
    """Verify explicit launcher inputs against one canonical manifest chain."""
    manifest = load_n2_parity_manifest(protocol_manifest_path)
    fixed_paths = {
        "explicit Groot bundle": (
            Path(groot_bundle),
            manifest.publication.backing_root / "sources" / "groot",
        ),
        "explicit checkpoint manifest": (
            Path(checkpoint_manifest_path),
            manifest.publication.backing_root
            / "checkpoint"
            / "checkpoint.manifest.json",
        ),
        "explicit checkpoint root": (
            Path(checkpoint_root),
            manifest.publication.backing_root / "checkpoint" / "checkpoint-2000",
        ),
        "explicit language cache manifest": (
            Path(cache_manifest_path),
            manifest.publication.backing_root / "cache" / "cache.manifest.json",
        ),
    }
    for label, (actual, expected) in fixed_paths.items():
        if (
            not actual.is_absolute()
            or actual != expected
            or actual.resolve() != expected
        ):
            raise ValueError(f"{label} is outside the fixed backing layout")
    if groot_bundle_sha256 != manifest.groot_tree_sha256:
        raise ValueError(
            "explicit Groot bundle SHA256 does not match the protocol manifest"
        )
    assert_language_cache_manifest(manifest, cache_manifest_path)
    reverify_n2_parity_artifacts(
        manifest,
        protocol_manifest_path=protocol_manifest_path,
        cache_manifest_path=cache_manifest_path,
        checkpoint_root=checkpoint_root,
    )
    return manifest


def _load_language_cache_verification_data(
    manifest_path: Path,
    expected_manifest_sha256: str,
    *,
    expected_checkpoint_manifest_sha256: str,
) -> object:
    # Import lazily: n2_action_model imports this protocol module while the n2
    # package initializer imports n2_action_model.
    from rlinf.models.embodiment.n2.language_cache import N2LanguageCache

    return N2LanguageCache.load_verification_data(
        manifest_path,
        expected_manifest_sha256,
        expected_checkpoint_manifest_sha256=expected_checkpoint_manifest_sha256,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--protocol-manifest", type=Path, required=True)
    verify.add_argument("--groot-bundle", type=Path, required=True)
    verify.add_argument("--groot-bundle-sha256", required=True)
    verify.add_argument("--checkpoint-manifest", type=Path, required=True)
    verify.add_argument("--checkpoint-root", type=Path, required=True)
    verify.add_argument("--language-cache-manifest", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = verify_n2_parity_artifacts(
        protocol_manifest_path=args.protocol_manifest,
        groot_bundle=args.groot_bundle,
        groot_bundle_sha256=args.groot_bundle_sha256,
        checkpoint_manifest_path=args.checkpoint_manifest,
        checkpoint_root=args.checkpoint_root,
        cache_manifest_path=args.language_cache_manifest,
    )
    print(
        json.dumps(
            {
                "accepted": True,
                "checkpoint_manifest_sha256": manifest.checkpoint_manifest_sha256,
                "groot_commit": manifest.groot_commit,
                "groot_tree_sha256": manifest.groot_tree_sha256,
                "language_cache_manifest_sha256": manifest.language_cache_manifest_sha256,
                "protocol": manifest.protocol,
                "protocol_manifest_sha256": manifest.protocol_manifest_sha256,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
