"""Strict records and result-bank validation for formal N2 parity gates."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import posixpath
import re
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping

from rlinf.utils.n2_eval_protocol import PROTOCOL_NAME, reject_amlfs_07_path
from rlinf.utils.n2_libero_results import LIBERO_SPATIAL_TASKS

FORMAL_LOCK_PATH = "requirements/n2_formal_eval.lock"
LIBERO_CATEGORY_ROOTS = {
    "assets": "libero/libero/assets",
    "bddl": "libero/libero/bddl_files/libero_spatial",
    "init_states": "libero/libero/init_files/libero_spatial",
    "python_source": "libero",
    "task_definitions": "libero/libero/benchmark",
}

BLOCKING_CASE_IDS = tuple(
    f"B{batch_size}_cam{camera_mask}_{mode}_kv{kv_cache}"
    for batch_size in (1, 8)
    for camera_mask in ("1111", "1110", "1100", "1000")
    for mode in ("joint", "disjoint")
    for kv_cache in ("off", "on")
)
GATE1_TASK_NAME = LIBERO_SPATIAL_TASKS[0]
GATE1_INIT_STATE_ID = 0
GATE1_RESET_ACTION_SENTINEL = {"action": None, "kind": "reset"}
GATE1_ZERO_ACTION = [0.0] * 7
GATE1_ACTIONS = tuple(
    {"action_id": action_id, "values": list(GATE1_ZERO_ACTION)}
    for action_id in range(240)
)


def _constant_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


GATE1_RESET_ACTION_SHA256 = _constant_sha256(GATE1_RESET_ACTION_SENTINEL)
GATE1_SETTLE_ACTION_SHA256 = _constant_sha256(GATE1_ZERO_ACTION)
GATE1_ACTION_SHA256 = GATE1_SETTLE_ACTION_SHA256
GATE1_ACTIONS_SHA256 = _constant_sha256(list(GATE1_ACTIONS))
_RESULT_KEYS = {"accepted", "evidence", "gate", "metadata", "protocol"}
_METADATA_KEYS = {"command_sha256", "inputs", "prior_results"}
_INPUT_KEYS = {
    "checkpoint_manifest_path",
    "checkpoint_manifest_sha256",
    "checkpoint_root",
    "groot_bundle_path",
    "groot_bundle_sha256",
    "language_cache_manifest_path",
    "language_cache_manifest_sha256",
    "protocol_manifest_path",
    "protocol_manifest_sha256",
    "runtime_python_path",
    "runtime_python_sha256",
    "runtime_python_size",
}
_RAW_RESULT_KEYS = {
    "scores",
    "libero_init_state_id",
    "libero_env_crash",
    "first_success_step",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_commit(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def load_json(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_bytes(), object_pairs_hook=_strict_object)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON artifact must contain an object: {path}")
    return value


def _require_keys(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} schema mismatch")
    return value


def _resolved(path: str | Path, *, directory: bool = False) -> Path:
    value = Path(path)
    if not value.is_absolute() or value.resolve() != value:
        raise ValueError(f"artifact path must be absolute and resolved: {value}")
    if directory and not value.is_dir():
        raise ValueError(f"artifact directory is absent: {value}")
    if not directory and not value.is_file():
        raise ValueError(f"artifact file is absent: {value}")
    return value


def build_input_identity(
    *,
    protocol_manifest: str | Path,
    groot_bundle: str | Path,
    groot_bundle_sha256: str,
    checkpoint_manifest: str | Path,
    language_cache_manifest: str | Path,
    checkpoint_root: str | Path,
    runtime_python: str | Path,
) -> dict[str, str]:
    protocol = _resolved(protocol_manifest)
    bundle = _resolved(groot_bundle, directory=True)
    checkpoint = _resolved(checkpoint_manifest)
    cache = _resolved(language_cache_manifest)
    checkpoint_dir = _resolved(checkpoint_root, directory=True)
    python = _resolved(runtime_python)
    python_mode = python.lstat().st_mode
    if (
        not python.is_relative_to(Path("/tmp").resolve())
        or not stat.S_ISREG(python_mode)
        or not os.access(python, os.X_OK)
    ):
        raise ValueError("runtime Python must be an executable regular file under /tmp")
    if not _is_sha256(groot_bundle_sha256):
        raise ValueError("Groot bundle SHA256 is invalid")
    return {
        "checkpoint_manifest_path": str(checkpoint),
        "checkpoint_manifest_sha256": _sha256_file(checkpoint),
        "checkpoint_root": str(checkpoint_dir),
        "groot_bundle_path": str(bundle),
        "groot_bundle_sha256": groot_bundle_sha256,
        "language_cache_manifest_path": str(cache),
        "language_cache_manifest_sha256": _sha256_file(cache),
        "protocol_manifest_path": str(protocol),
        "protocol_manifest_sha256": _sha256_file(protocol),
        "runtime_python_path": str(python),
        "runtime_python_sha256": _sha256_file(python),
        "runtime_python_size": str(python.stat().st_size),
    }


def _validate_inputs(value: object) -> dict[str, str]:
    inputs = _require_keys(value, _INPUT_KEYS, "gate input lineage")
    for key, item in inputs.items():
        if not isinstance(item, str) or not item:
            raise ValueError(f"gate input lineage {key} is invalid")
        if key.endswith("sha256") and not _is_sha256(item):
            raise ValueError(f"gate input lineage {key} is invalid")
    return inputs  # type: ignore[return-value]


def load_gate_result(path: str | Path) -> dict[str, Any]:
    result = _require_keys(load_json(path), _RESULT_KEYS, "gate result")
    if type(result["accepted"]) is not bool or type(result["gate"]) is not int:
        raise ValueError("gate result acceptance fields are invalid")
    if result["protocol"] != PROTOCOL_NAME:
        raise ValueError("gate result protocol mismatch")
    metadata = _require_keys(result["metadata"], _METADATA_KEYS, "gate metadata")
    _validate_inputs(metadata["inputs"])
    if not _is_sha256(metadata["command_sha256"]):
        raise ValueError("gate command SHA256 is invalid")
    priors = metadata["prior_results"]
    if not isinstance(priors, dict) or any(
        not str(key).isdigit() or not _is_sha256(value) for key, value in priors.items()
    ):
        raise ValueError("prior result hashes are invalid")
    if not isinstance(result["evidence"], dict):
        raise ValueError("gate evidence must be an object")
    return result


def write_gate_result(
    path: str | Path,
    *,
    gate: int,
    evidence: Mapping[str, object],
    inputs: Mapping[str, str],
    command_sha256: str,
    prior_results: Mapping[str, str],
) -> Path:
    if gate not in range(7):
        raise ValueError("gate must be in 0..6")
    _validate_inputs(dict(inputs))
    if not _is_sha256(command_sha256):
        raise ValueError("gate command SHA256 is invalid")
    if any(
        not str(key).isdigit() or not _is_sha256(value)
        for key, value in prior_results.items()
    ):
        raise ValueError("prior result hashes are invalid")
    evidence_value = dict(evidence)
    if gate == 0:
        validate_gate0_evidence(evidence_value, inputs)
    elif gate == 1:
        validate_transition_evidence(evidence_value, inputs)
    elif gate in (2, 3, 4):
        validate_frozen_gate_evidence(evidence_value, gate)
    elif gate == 5:
        _require_keys(
            evidence_value,
            {"init_state_ids", "native", "rlinf", "task"},
            "Gate 5 evidence",
        )
        if evidence_value["init_state_ids"] != list(range(50)):
            raise ValueError("Gate 5 evidence IDs mismatch")
    elif gate == 6:
        _require_keys(
            evidence_value,
            {"native", "paired_artifact_sha256", "rlinf"},
            "Gate 6 evidence",
        )
    output = Path(path)
    value = {
        "accepted": True,
        "evidence": evidence_value,
        "gate": gate,
        "metadata": {
            "command_sha256": command_sha256,
            "inputs": dict(inputs),
            "prior_results": dict(prior_results),
        },
        "protocol": PROTOCOL_NAME,
    }
    output.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    return output


def _validate_artifact(value: object, label: str) -> dict[str, str]:
    artifact = _require_keys(value, {"path", "sha256"}, label)
    path = _resolved(artifact["path"])
    if not _is_sha256(artifact["sha256"]) or _sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"{label} hash mismatch")
    return artifact  # type: ignore[return-value]


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_inventory_fields(
    *, root_value: object, files_value: object, inventory_sha256: object, label: str
) -> tuple[Path, list[dict[str, object]]]:
    root = _resolved(root_value, directory=True)
    if not isinstance(files_value, list) or not files_value:
        raise ValueError(f"{label} inventory must be nonempty")
    files: list[dict[str, object]] = []
    previous = ""
    for item in files_value:
        entry = _require_keys(
            item, {"path", "sha256", "size"}, f"{label} inventory entry"
        )
        path_value = entry["path"]
        if (
            not isinstance(path_value, str)
            or not path_value
            or Path(path_value).is_absolute()
            or ".." in Path(path_value).parts
            or path_value != Path(path_value).as_posix()
            or path_value <= previous
        ):
            raise ValueError(
                f"{label} inventory paths must be unique sorted relative paths"
            )
        if (
            type(entry["size"]) is not int
            or entry["size"] < 0
            or not _is_sha256(entry["sha256"])
        ):
            raise ValueError(f"{label} inventory entry metadata is invalid")
        previous = path_value
        files.append(entry)
    if inventory_sha256 != _canonical_sha256(files):
        raise ValueError(f"{label} inventory hash mismatch")

    actual: list[dict[str, object]] = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in sorted(dirnames + filenames):
            path = directory_path / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"{label} inventory contains a symlink: {path}")
            if name in filenames:
                if not stat.S_ISREG(mode):
                    raise ValueError(
                        f"{label} inventory contains a non-regular file: {path}"
                    )
                actual.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": _sha256_file(path),
                        "size": path.stat().st_size,
                    }
                )
    actual.sort(key=lambda item: item["path"])
    if actual != files:
        raise ValueError(f"{label} inventory does not match the current tree")
    return root, files


def _validate_manifest_wrapper(
    value: object, label: str
) -> tuple[Path, dict[str, Any]]:
    wrapper = _require_keys(value, {"path", "sha256", "value"}, label)
    path = _resolved(wrapper["path"])
    if not _is_sha256(wrapper["sha256"]) or _sha256_file(path) != wrapper["sha256"]:
        raise ValueError(f"{label} hash mismatch")
    manifest = load_json(path)
    if manifest != wrapper["value"]:
        raise ValueError(f"{label} embedded value mismatch")
    return path, manifest


def _git_object_id(kind: str, payload: bytes) -> str:
    return hashlib.sha1(f"{kind} {len(payload)}\0".encode() + payload).hexdigest()


def _git_file_object_id(path: Path) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_lfs_pointer(payload: bytes) -> bool:
    return (
        re.fullmatch(
            rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n",
            payload,
        )
        is not None
    )


def _git_root_tree_object_id(entries: list[dict[str, Any]]) -> str:
    root: dict[str, Any] = {}
    for entry in entries:
        parts = str(entry["path"]).split("/")
        node = root
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError("Git tree contains a file/directory path collision")
            node = child
        if parts[-1] in node:
            raise ValueError("Git tree contains duplicate paths")
        node[parts[-1]] = (str(entry["mode"]), str(entry["object_id"]))

    def tree_id(node: dict[str, Any]) -> str:
        records = []
        for name, value in node.items():
            if isinstance(value, dict):
                mode, object_id, sort_name = "40000", tree_id(value), f"{name}/"
            else:
                mode, object_id = value
                sort_name = name
            records.append((sort_name.encode(), mode, name, object_id))
        payload = b"".join(
            f"{mode} {name}".encode() + b"\0" + bytes.fromhex(object_id)
            for _, mode, name, object_id in sorted(records, key=lambda item: item[0])
        )
        return _git_object_id("tree", payload)

    return tree_id(root)


def _canonical_symlink_target(path: str, target: str) -> str:
    if not target or target.startswith("/"):
        raise ValueError("Git symlink target escapes the snapshot")
    canonical = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
    if canonical == ".." or canonical.startswith("../"):
        raise ValueError("Git symlink target escapes the snapshot")
    return canonical


def _actual_inventory(root: Path) -> list[dict[str, object]]:
    records = []
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        for name in sorted(dirnames + filenames):
            path = directory_path / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise ValueError(f"Git snapshot contains a symlink: {path}")
            if name in filenames:
                if not stat.S_ISREG(mode):
                    raise ValueError(
                        f"Git snapshot contains a non-regular file: {path}"
                    )
                records.append(
                    {
                        "path": path.relative_to(root).as_posix(),
                        "sha256": _sha256_file(path),
                        "size": path.stat().st_size,
                    }
                )
    records.sort(key=lambda item: item["path"])
    return records


def validate_git_snapshot(
    root: str | Path, *, allowed_generated: set[str] | None = None
) -> dict[str, Any]:
    root = Path(root).resolve(strict=True)
    generated = set() if allowed_generated is None else set(allowed_generated)
    if generated - {"groot.bundle.manifest.json"}:
        raise ValueError("Git snapshot generated-file allowlist is invalid")
    repository = _require_keys(
        load_json(root / ".n2-snapshot-provenance.json"),
        {"branch", "clean", "commit", "url"},
        "Git snapshot provenance",
    )
    if (
        repository["clean"] is not True
        or not _is_commit(repository["commit"])
        or not isinstance(repository["branch"], str)
        or not repository["branch"]
        or not isinstance(repository["url"], str)
        or not repository["url"]
    ):
        raise ValueError("Git snapshot provenance is invalid")
    tree = _require_keys(
        load_json(root / ".n2-git-tree.json"),
        {
            "commit",
            "commit_object_base64",
            "entries",
            "object_format",
            "root_tree_object_id",
            "schema",
        },
        "Git snapshot tree",
    )
    if (
        tree["schema"] != "n2-git-tree-v1"
        or tree["object_format"] != "sha1"
        or tree["commit"] != repository["commit"]
        or not _is_commit(tree["root_tree_object_id"])
    ):
        raise ValueError("Git snapshot tree identity is invalid")
    try:
        commit_object = base64.b64decode(tree["commit_object_base64"], validate=True)
    except (TypeError, ValueError) as error:
        raise ValueError("Git snapshot commit object is invalid") from error
    if _git_object_id("commit", commit_object) != tree[
        "commit"
    ] or not commit_object.startswith(f"tree {tree['root_tree_object_id']}\n".encode()):
        raise ValueError("Git snapshot commit is not bound to its root tree")

    raw_entries = tree["entries"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("Git snapshot tree entries are invalid")
    entries: list[dict[str, Any]] = []
    expected_paths: dict[str, str] = {}
    previous = ""
    for raw in raw_entries:
        if not isinstance(raw, dict):
            raise ValueError("Git snapshot tree entry is invalid")
        mode = raw.get("mode")
        if mode in {"100644", "100755"}:
            regular_keys = {"materialized_sha256", "mode", "object_id", "path", "type"}
            if "lfs" in raw:
                regular_keys.add("lfs")
            entry = _require_keys(
                raw,
                regular_keys,
                "Git snapshot regular entry",
            )
            expected_type = "blob"
        elif mode == "120000":
            entry = _require_keys(
                raw,
                {
                    "materialization",
                    "mode",
                    "object_id",
                    "path",
                    "symlink_target",
                    "type",
                },
                "Git snapshot symlink entry",
            )
            expected_type = "blob"
        elif mode == "160000":
            entry = _require_keys(
                raw, {"mode", "object_id", "path", "type"}, "Git snapshot gitlink entry"
            )
            expected_type = "commit"
        else:
            raise ValueError("Git snapshot tree mode is invalid")
        path_value = entry["path"]
        if (
            not isinstance(path_value, str)
            or not path_value
            or path_value <= previous
            or Path(path_value).is_absolute()
            or ".." in Path(path_value).parts
            or path_value != Path(path_value).as_posix()
            or entry["type"] != expected_type
            or not _is_commit(entry["object_id"])
        ):
            raise ValueError("Git snapshot tree entry is invalid")
        previous = path_value
        entries.append(entry)

        materialized = root / path_value
        if mode in {"100644", "100755"}:
            if not materialized.is_file() or materialized.is_symlink():
                raise ValueError("Git regular blob is not a materialized file")
            materialized_sha256 = _sha256_file(materialized)
            if materialized_sha256 != entry["materialized_sha256"]:
                raise ValueError(
                    f"Git regular blob materialization mismatch: {path_value}"
                )
            if "lfs" in entry:
                lfs = _require_keys(
                    entry["lfs"],
                    {"materialized_sha256", "materialized_size", "pointer_base64"},
                    "Git LFS mapping",
                )
                try:
                    pointer = base64.b64decode(lfs["pointer_base64"], validate=True)
                except (TypeError, ValueError) as error:
                    raise ValueError("Git LFS pointer encoding is invalid") from error
                pointer_match = re.fullmatch(
                    rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n",
                    pointer,
                )
                if (
                    pointer_match is None
                    or _git_object_id("blob", pointer) != entry["object_id"]
                    or lfs["materialized_sha256"] != materialized_sha256
                    or lfs["materialized_size"] != materialized.stat().st_size
                    or pointer_match.group(1).decode("ascii") != materialized_sha256
                    or int(pointer_match.group(2)) != materialized.stat().st_size
                ):
                    raise ValueError(f"Git LFS materialization mismatch: {path_value}")
            else:
                if materialized.stat().st_size <= 1024 and _is_lfs_pointer(
                    materialized.read_bytes()
                ):
                    raise ValueError(
                        f"Git LFS object was not materialized: {path_value}"
                    )
                if _git_file_object_id(materialized) != entry["object_id"]:
                    raise ValueError(f"Git regular blob object mismatch: {path_value}")
            expected_paths[path_value] = str(entry["materialized_sha256"])
        elif mode == "120000":
            target = entry["symlink_target"]
            if (
                not isinstance(target, str)
                or _git_object_id("blob", target.encode()) != entry["object_id"]
            ):
                raise ValueError("Git symlink blob mismatch")
            canonical_target = _canonical_symlink_target(path_value, target)
            materialization = entry["materialization"]
            if not isinstance(materialization, dict):
                raise ValueError("Git symlink materialization is invalid")
            kind = materialization.get("kind")
            if kind == "blob":
                _require_keys(
                    materialization, {"kind", "sha256"}, "Git broken symlink mapping"
                )
                if (
                    not materialized.is_file()
                    or materialized.read_bytes() != target.encode()
                    or _sha256_file(materialized) != materialization["sha256"]
                ):
                    raise ValueError("Git broken symlink materialization mismatch")
                expected_paths[path_value] = str(materialization["sha256"])
            elif kind == "file":
                _require_keys(
                    materialization,
                    {"kind", "sha256", "target"},
                    "Git file symlink mapping",
                )
                target_path = root / canonical_target
                if (
                    materialization["target"] != canonical_target
                    or not materialized.is_file()
                    or not target_path.is_file()
                    or materialized.read_bytes() != target_path.read_bytes()
                    or _sha256_file(materialized) != materialization["sha256"]
                ):
                    raise ValueError("Git file symlink materialization mismatch")
                expected_paths[path_value] = str(materialization["sha256"])
            elif kind == "tree":
                _require_keys(
                    materialization,
                    {"file_count", "inventory_sha256", "kind", "target"},
                    "Git directory symlink mapping",
                )
                target_path = root / canonical_target
                if (
                    materialization["target"] != canonical_target
                    or not materialized.is_dir()
                    or not target_path.is_dir()
                ):
                    raise ValueError("Git directory symlink target mismatch")
                materialized_inventory = _actual_inventory(materialized)
                target_inventory = _actual_inventory(target_path)
                if materialized_inventory != target_inventory:
                    raise ValueError("Git directory symlink subtree mismatch")
                if materialization["file_count"] != len(
                    materialized_inventory
                ) or materialization["inventory_sha256"] != _canonical_sha256(
                    materialized_inventory
                ):
                    raise ValueError("Git directory symlink inventory mismatch")
                for item in materialized_inventory:
                    expected_paths[f"{path_value}/{item['path']}"] = str(item["sha256"])
            else:
                raise ValueError("Git symlink materialization kind is invalid")
        elif materialized.exists() or materialized.is_symlink():
            raise ValueError("Gitlink unexpectedly exists in the materialized snapshot")

    if _git_root_tree_object_id(entries) != tree["root_tree_object_id"]:
        raise ValueError("Git snapshot root tree object mismatch")
    actual = {
        str(item["path"]): str(item["sha256"]) for item in _actual_inventory(root)
    }
    expected_paths.update(
        {
            ".n2-git-tree.json": _sha256_file(root / ".n2-git-tree.json"),
            ".n2-snapshot-provenance.json": _sha256_file(
                root / ".n2-snapshot-provenance.json"
            ),
        }
    )
    for path_value in generated:
        generated_path = root / path_value
        if not generated_path.is_file() or generated_path.is_symlink():
            raise ValueError("Git snapshot generated file is absent")
        if path_value == "groot.bundle.manifest.json":
            bundle = _require_keys(
                load_json(generated_path),
                {"commit", "files", "format", "format_version"},
                "Groot bundle manifest",
            )
            if (
                bundle["commit"] != repository["commit"]
                or bundle["format"] != "groot_source_bundle"
                or bundle["format_version"] != 1
                or bundle["files"] != expected_paths
            ):
                raise ValueError(
                    "Groot bundle manifest does not bind the exact Git snapshot"
                )
        expected_paths[path_value] = _sha256_file(generated_path)
    if actual != expected_paths:
        raise ValueError("Git snapshot has unaccounted materialized descendants")
    return repository


def _validate_source_manifest(value: object, label: str) -> tuple[Path, dict[str, Any]]:
    path, manifest = _validate_manifest_wrapper(value, label)
    manifest = _require_keys(
        manifest,
        {"files", "inventory_sha256", "lockfile", "repository", "root", "schema"},
        f"{label} value",
    )
    if manifest["schema"] != "n2-source-snapshot-v1":
        raise ValueError(f"{label} schema mismatch")
    repository = _require_keys(
        manifest["repository"],
        {"branch", "clean", "commit", "url"},
        f"{label} repository",
    )
    if repository["clean"] is not True or not _is_commit(repository["commit"]):
        raise ValueError(f"{label} repository provenance is invalid")
    if not isinstance(repository["branch"], str) or not isinstance(
        repository["url"], str
    ):
        raise ValueError(f"{label} repository provenance is invalid")
    root, files = _validate_inventory_fields(
        root_value=manifest["root"],
        files_value=manifest["files"],
        inventory_sha256=manifest["inventory_sha256"],
        label=label,
    )
    lockfile = _require_keys(
        manifest["lockfile"], {"path", "sha256", "size"}, f"{label} lockfile"
    )
    if lockfile not in files:
        raise ValueError(f"{label} lockfile is not bound to the complete inventory")
    generated = (
        {"groot.bundle.manifest.json"}
        if any(item["path"] == "groot.bundle.manifest.json" for item in files)
        else set()
    )
    provenance = validate_git_snapshot(root, allowed_generated=generated)
    if provenance != repository:
        raise ValueError(f"{label} snapshot provenance mismatch")
    return path, manifest


def _validate_libero_manifest(value: object) -> dict[str, Any]:
    _, manifest = _validate_manifest_wrapper(value, "LIBERO provenance manifest")
    manifest = _require_keys(
        manifest,
        {
            "category_roots",
            "inventories",
            "repository",
            "root_inventory",
            "schema",
            "selected_init_state_ids",
            "selected_tasks",
            "source_commit",
            "source_root",
        },
        "LIBERO manifest",
    )
    if manifest["schema"] != "n2-libero-provenance-v1" or not _is_commit(
        manifest["source_commit"]
    ):
        raise ValueError("LIBERO manifest provenance is invalid")
    source_root = _resolved(manifest["source_root"], directory=True)
    root_inventory = _require_keys(
        manifest["root_inventory"],
        {"files", "inventory_sha256", "root"},
        "LIBERO root inventory",
    )
    root_from_inventory, root_files = _validate_inventory_fields(
        root_value=root_inventory["root"],
        files_value=root_inventory["files"],
        inventory_sha256=root_inventory["inventory_sha256"],
        label="LIBERO root",
    )
    if root_from_inventory != source_root:
        raise ValueError("LIBERO root inventory does not identify source root")
    repository = _require_keys(
        manifest["repository"],
        {"branch", "clean", "commit", "url"},
        "LIBERO repository",
    )
    if (
        repository["clean"] is not True
        or repository["commit"] != manifest["source_commit"]
        or validate_git_snapshot(source_root) != repository
    ):
        raise ValueError("LIBERO repository provenance is invalid")
    if manifest["category_roots"] != LIBERO_CATEGORY_ROOTS:
        raise ValueError("LIBERO category roots do not match the formal partition")
    contamination = [
        str(item["path"])
        for item in root_files
        if any(
            part in {"build", "dist", "__pycache__"}
            or part.endswith(".egg-info")
            or part.endswith(".pyc")
            for part in Path(str(item["path"])).parts
        )
    ]
    if contamination:
        raise ValueError("LIBERO source inventory contains build contamination")
    if manifest["selected_tasks"] != list(LIBERO_SPATIAL_TASKS) or manifest[
        "selected_init_state_ids"
    ] != list(range(50)):
        raise ValueError("LIBERO manifest selection does not match the formal matrix")
    inventories = _require_keys(
        manifest["inventories"],
        {"assets", "bddl", "init_states", "python_source", "task_definitions"},
        "LIBERO inventories",
    )
    for name, inventory_value in inventories.items():
        inventory = _require_keys(
            inventory_value,
            {"files", "inventory_sha256", "root"},
            f"LIBERO {name} inventory",
        )
        root, category_files = _validate_inventory_fields(
            root_value=inventory["root"],
            files_value=inventory["files"],
            inventory_sha256=inventory["inventory_sha256"],
            label=f"LIBERO {name}",
        )
        expected_root = source_root / LIBERO_CATEGORY_ROOTS[name]
        if root != expected_root:
            raise ValueError(f"LIBERO {name} does not use its exact category root")
        prefix = Path(LIBERO_CATEGORY_ROOTS[name])
        root_paths = {item["path"] for item in root_files}
        expected_records = [
            {
                **item,
                "path": Path(str(item["path"])).relative_to(prefix).as_posix(),
            }
            for item in root_files
            if Path(str(item["path"])).is_relative_to(prefix)
        ]
        if category_files != expected_records or any(
            (prefix / str(item["path"])).as_posix() not in root_paths
            for item in category_files
        ):
            raise ValueError(
                f"LIBERO {name} is not a subset of the complete root inventory"
            )
    return manifest


def _validate_runtime_manifest(value: object) -> dict[str, Any]:
    _, manifest = _validate_manifest_wrapper(value, "runtime environment manifest")
    manifest = _require_keys(
        manifest,
        {
            "allowed_import_roots",
            "dependency_check",
            "distributions",
            "files",
            "installer",
            "inventory_sha256",
            "lock_artifacts",
            "lockfile",
            "lock_source",
            "python_executable",
            "record_attestations",
            "root",
            "schema",
            "versions",
        },
        "runtime environment manifest value",
    )
    if manifest["schema"] != "n2-runtime-environment-v1":
        raise ValueError("runtime environment manifest schema mismatch")
    root, files = _validate_inventory_fields(
        root_value=manifest["root"],
        files_value=manifest["files"],
        inventory_sha256=manifest["inventory_sha256"],
        label="runtime environment",
    )
    tmp_root = Path("/tmp").resolve()
    if root == tmp_root or not root.is_relative_to(tmp_root):
        raise ValueError("runtime environment root must be node-local under /tmp")
    lockfile = _require_keys(
        manifest["lockfile"], {"path", "sha256", "size"}, "runtime environment lockfile"
    )
    if lockfile not in files:
        raise ValueError("runtime environment lockfile is not bound to the inventory")
    lock_source = _require_keys(
        manifest["lock_source"],
        {"path", "sha256", "source", "source_manifest_sha256"},
        "runtime environment lock source",
    )
    if (
        lock_source["source"] != "rlinf"
        or lock_source["path"] != FORMAL_LOCK_PATH
        or lockfile["path"] != FORMAL_LOCK_PATH
        or lock_source["sha256"] != lockfile["sha256"]
        or not _is_sha256(lock_source["sha256"])
        or not _is_sha256(lock_source["source_manifest_sha256"])
    ):
        raise ValueError("runtime environment lock source identity is invalid")
    python_executable = _require_keys(
        manifest["python_executable"],
        {"path", "sha256", "size"},
        "runtime Python executable",
    )
    if python_executable not in files:
        raise ValueError("runtime Python executable is not bound to the inventory")
    python_path = root / python_executable["path"]
    if not stat.S_ISREG(python_path.lstat().st_mode) or not os.access(
        python_path, os.X_OK
    ):
        raise ValueError("runtime Python must be a regular executable file")
    roots = manifest["allowed_import_roots"]
    if (
        not isinstance(roots, list)
        or not roots
        or any(not isinstance(value, str) for value in roots)
        or roots != sorted(set(roots))
    ):
        raise ValueError("runtime allowed import roots must be unique sorted paths")
    for value in roots:
        allowed = _resolved(value, directory=True)
        if not allowed.is_relative_to(root):
            raise ValueError("runtime allowed import root is outside the environment")
    distributions = manifest["distributions"]
    if not isinstance(distributions, list) or distributions != sorted(
        distributions, key=lambda item: (item.get("name", ""), item.get("version", ""))
    ):
        raise ValueError("runtime distribution inventory is invalid")
    for item in distributions:
        _require_keys(item, {"name", "version"}, "runtime distribution")
        if not all(isinstance(item[key], str) and item[key] for key in item):
            raise ValueError("runtime distribution inventory is invalid")
    actual_distributions = sorted(
        [
            {
                "name": re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(),
                "version": dist.version,
            }
            for root_value in roots
            for dist in importlib.metadata.distributions(path=[root_value])
        ],
        key=lambda item: (item["name"], item["version"]),
    )
    if actual_distributions != distributions:
        raise ValueError("runtime installed distributions do not match the manifest")
    lock_artifacts = locked_artifact_attestations(root / FORMAL_LOCK_PATH)
    if manifest["lock_artifacts"] != lock_artifacts:
        raise ValueError("runtime lock artifact hashes do not match the formal lock")
    locked_distributions = [
        {"name": item["name"], "version": item["version"]} for item in lock_artifacts
    ]
    if distributions != locked_distributions:
        raise ValueError(
            "runtime installed distributions do not exactly match the formal lock"
        )
    records = installed_record_attestations(root, [Path(value) for value in roots])
    if manifest["record_attestations"] != records:
        raise ValueError("runtime installed RECORD attestations do not match")
    installer = _require_keys(
        manifest["installer"],
        {
            "command",
            "lock_sha256",
            "output",
            "output_sha256",
            "require_hashes",
            "sync_count",
            "uv_version",
        },
        "runtime installer attestation",
    )
    if (
        installer["command"] != "uv pip sync --require-hashes --no-config --no-cache"
        or installer["lock_sha256"] != lockfile["sha256"]
        or installer["require_hashes"] is not True
        or installer["sync_count"] != 1
        or not isinstance(installer["uv_version"], str)
        or not installer["uv_version"].startswith("uv ")
        or not isinstance(installer["output"], str)
        or installer["output_sha256"]
        != hashlib.sha256(installer["output"].encode()).hexdigest()
    ):
        raise ValueError("runtime installer attestation is invalid")
    dependency_check = _require_keys(
        manifest["dependency_check"],
        {"accepted", "command", "output"},
        "runtime dependency check",
    )
    if (
        dependency_check["accepted"] is not True
        or dependency_check["command"] != "uv pip check --quiet"
        or not isinstance(dependency_check["output"], str)
        or _run_uv_pip_check(python_path) != dependency_check["output"]
    ):
        raise ValueError("runtime uv pip check evidence mismatch")
    versions = _require_keys(
        manifest["versions"],
        {
            "cuda",
            "cuda_available",
            "gpu",
            "libero",
            "mujoco",
            "pyav",
            "python",
            "robosuite",
            "torch",
            "transformers",
        },
        "runtime versions",
    )
    if type(versions["cuda_available"]) is not bool or any(
        not isinstance(item, str)
        for key, item in versions.items()
        if key != "cuda_available"
    ):
        raise ValueError("runtime versions must be exact strings")
    return manifest


def _validate_runtime_lock_source(
    runtime: Mapping[str, Any],
    rlinf: Mapping[str, Any],
    rlinf_source_manifest_sha256: str,
) -> None:
    runtime_lock = runtime["lockfile"]
    runtime_lock_source = runtime["lock_source"]
    rlinf_lock = rlinf["lockfile"]
    if (
        runtime_lock != rlinf_lock
        or runtime_lock_source["path"] != rlinf_lock["path"]
        or runtime_lock_source["sha256"] != rlinf_lock["sha256"]
        or runtime_lock_source["source_manifest_sha256"] != rlinf_source_manifest_sha256
    ):
        raise ValueError(
            "runtime environment lock source does not match RLInf snapshot"
        )


def _run_uv_pip_check(python_executable: Path) -> str:
    proxy_names = {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    }
    environment = {
        key: value for key, value in os.environ.items() if key not in proxy_names
    }
    subprocess.run(
        [
            "uv",
            "pip",
            "check",
            "--quiet",
            "--python",
            str(python_executable),
            "--no-config",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    return "exit-0"


def locked_artifact_attestations(lockfile: Path) -> list[dict[str, object]]:
    attestations = []
    current: dict[str, object] | None = None
    pin_pattern = re.compile(r"^([A-Za-z0-9_.-]+)==([^ ;\\]+)(?:[ ;\\]|$)")
    for line in lockfile.read_text(encoding="utf-8").splitlines():
        match = pin_pattern.match(line)
        if match is not None:
            if current is not None:
                raise ValueError("formal lock requirement block is unterminated")
            current = {
                "hashes": [],
                "name": re.sub(r"[-_.]+", "-", match.group(1)).lower(),
                "version": match.group(2),
            }
        if current is None:
            continue
        current["hashes"].extend(re.findall(r"--hash=sha256:([0-9a-f]{64})", line))
        if not line.rstrip().endswith("\\"):
            hashes = current["hashes"]
            if not hashes or hashes != sorted(set(hashes)):
                raise ValueError(
                    "formal lock hashes must be nonempty, unique, and sorted"
                )
            attestations.append(current)
            current = None
    if current is not None:
        raise ValueError("formal lock requirement block is unterminated")
    attestations.sort(key=lambda item: (str(item["name"]), str(item["version"])))
    if len({str(item["name"]) for item in attestations}) != len(attestations):
        raise ValueError("formal lock contains duplicate distributions")
    return attestations


def installed_record_attestations(
    runtime_root: Path, import_roots: list[Path]
) -> list[dict[str, object]]:
    runtime_root = runtime_root.resolve(strict=True)
    parsed = []
    claims: dict[str, list[dict[str, object]]] = {}
    distributions = [
        distribution
        for import_root in import_roots
        for distribution in importlib.metadata.distributions(path=[str(import_root)])
    ]
    for distribution in distributions:
        distribution_path = Path(distribution._path).resolve(strict=True)  # type: ignore[attr-defined]
        record_path = distribution_path / "RECORD"
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower()
        if not record_path.is_file() or record_path.is_symlink():
            raise ValueError(f"installed distribution lacks a regular RECORD: {name}")
        entries = []
        seen_paths = set()
        with record_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.reader(stream))
        for row in rows:
            if len(row) != 3 or not row[0]:
                raise ValueError("installed distribution RECORD row is invalid")
            candidate = distribution_path.parent / row[0]
            if candidate.is_symlink():
                raise ValueError(f"installed distribution RECORD mismatch: {candidate}")
            installed_path = candidate.resolve(strict=True)
            if not installed_path.is_relative_to(runtime_root):
                raise ValueError("installed distribution RECORD escapes the runtime")
            if not row[1]:
                if installed_path != record_path or row[2]:
                    raise ValueError("only RECORD itself may omit its hash and size")
                continue
            if not row[1].startswith("sha256=") or not row[2].isdigit():
                raise ValueError("installed distribution RECORD hash is invalid")
            encoded = row[1].removeprefix("sha256=")
            encoded += "=" * (-len(encoded) % 4)
            try:
                expected_hash = base64.urlsafe_b64decode(encoded).hex()
            except ValueError as error:
                raise ValueError(
                    "installed distribution RECORD hash is invalid"
                ) from error
            if not _is_sha256(expected_hash):
                raise ValueError("installed distribution RECORD hash is invalid")
            relative = installed_path.relative_to(runtime_root).as_posix()
            if relative in seen_paths:
                raise ValueError(
                    "installed distribution contains a duplicate RECORD path"
                )
            seen_paths.add(relative)
            entry = {
                "path": relative,
                "sha256": expected_hash,
                "size": int(row[2]),
            }
            entries.append(entry)
            claims.setdefault(relative, []).append(
                {
                    "name": name,
                    "sha256": expected_hash,
                    "size": int(row[2]),
                    "version": distribution.version,
                }
            )
        parsed.append((name, distribution.version, record_path, entries))

    attestations = []
    actual: dict[str, tuple[int, str]] = {}
    for name, version, record_path, entries in parsed:
        verified = []
        collisions = []
        for entry in entries:
            relative = str(entry["path"])
            installed_path = runtime_root / relative
            if relative not in actual:
                if not installed_path.is_file() or installed_path.is_symlink():
                    raise ValueError(
                        f"installed distribution RECORD mismatch: {installed_path}"
                    )
                actual[relative] = (
                    installed_path.stat().st_size,
                    _sha256_file(installed_path),
                )
            actual_size, actual_hash = actual[relative]
            path_claims = sorted(
                claims[relative],
                key=lambda item: (
                    str(item["name"]),
                    str(item["version"]),
                    str(item["sha256"]),
                ),
            )
            if not any(
                claim["sha256"] == actual_hash and claim["size"] == actual_size
                for claim in path_claims
            ):
                raise ValueError(
                    f"installed distribution RECORD mismatch: {installed_path}"
                )
            verified_entry = dict(entry)
            distinct_claims = {
                (str(claim["sha256"]), int(claim["size"])) for claim in path_claims
            }
            if len(distinct_claims) > 1:
                collision = {
                    "claims": path_claims,
                    "materialized_sha256": actual_hash,
                    "materialized_size": actual_size,
                    "path": relative,
                }
                collisions.append(collision)
                verified_entry["collision_sha256"] = _canonical_sha256(collision)
            verified.append(verified_entry)
        verified.sort(key=lambda item: str(item["path"]))
        collisions.sort(key=lambda item: str(item["path"]))
        attestations.append(
            {
                "collision_file_count": len(collisions),
                "collisions_sha256": _canonical_sha256(collisions),
                "files_sha256": _canonical_sha256(verified),
                "name": name,
                "record_path": record_path.relative_to(runtime_root).as_posix(),
                "record_sha256": _sha256_file(record_path),
                "verified_file_count": len(verified),
                "version": version,
            }
        )
    attestations.sort(key=lambda item: (str(item["name"]), str(item["version"])))
    return attestations


def _current_process_identity() -> dict[str, object]:
    import av
    import groot
    import libero
    import mujoco
    import robosuite
    import torch
    import transformers

    import rlinf

    executable = _resolved(sys.executable)
    if not stat.S_ISREG(executable.lstat().st_mode) or not os.access(
        executable, os.X_OK
    ):
        raise ValueError("current runtime Python is not a regular executable file")
    cuda_available = torch.cuda.is_available()
    libero_setup = Path(libero.__file__).resolve().parents[1] / "setup.py"
    libero_match = re.search(
        r"\bversion\s*=\s*['\"]([^'\"]+)['\"]", libero_setup.read_text(encoding="utf-8")
    )
    if libero_match is None:
        raise ValueError("verified LIBERO source does not declare an exact version")
    return {
        "executable": {
            "path": str(executable),
            "sha256": _sha256_file(executable),
            "size": executable.stat().st_size,
        },
        "imports": {
            "av": str(Path(av.__file__).resolve()),
            "groot": str(Path(groot.__file__).resolve()),
            "libero": str(Path(libero.__file__).resolve()),
            "mujoco": str(Path(mujoco.__file__).resolve()),
            "rlinf": str(Path(rlinf.__file__).resolve()),
            "robosuite": str(Path(robosuite.__file__).resolve()),
            "torch": str(Path(torch.__file__).resolve()),
            "transformers": str(Path(transformers.__file__).resolve()),
        },
        "runtime": {
            "cuda": torch.version.cuda or "unavailable",
            "cuda_available": cuda_available,
            "gpu": torch.cuda.get_device_name(0) if cuda_available else "unavailable",
            "libero": libero_match.group(1),
            "mujoco": mujoco.__version__,
            "pyav": av.__version__,
            "python": platform.python_version(),
            "robosuite": robosuite.__version__,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
    }


def _reject_placeholder_or_nonfinite(value: object, path: str = "provenance") -> None:
    placeholders = {"unknown", "n/a", "na", "none", "null", "tbd", "placeholder"}
    if isinstance(value, str):
        if not value.strip() or value.strip().lower() in placeholders:
            raise ValueError(f"{path} contains a placeholder value")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must contain only finite values")
    elif isinstance(value, dict):
        for key, item in value.items():
            _reject_placeholder_or_nonfinite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_placeholder_or_nonfinite(item, f"{path}[{index}]")


def validate_gate0_evidence(
    value: object, current_inputs: Mapping[str, str]
) -> dict[str, Any]:
    evidence = _require_keys(
        value,
        {
            "accepted",
            "checkpoint_cache",
            "evaluator_configs",
            "imports",
            "libero_manifest",
            "lineage",
            "protocol",
            "runtime",
            "runtime_environment_manifest",
            "source_manifests",
            "verified_protocol",
        },
        "Gate 0 verification evidence",
    )
    _reject_placeholder_or_nonfinite(evidence)
    if evidence["accepted"] is not True or evidence["protocol"] != PROTOCOL_NAME:
        raise ValueError("Gate 0 verification evidence lineage mismatch")
    if evidence["lineage"] != dict(current_inputs):
        raise ValueError("Gate 0 verification evidence lineage mismatch")

    verified = _require_keys(
        evidence["verified_protocol"],
        {
            "accepted",
            "checkpoint_manifest_sha256",
            "groot_commit",
            "groot_tree_sha256",
            "language_cache_manifest_sha256",
            "protocol",
            "protocol_manifest_sha256",
        },
        "verified protocol",
    )
    if (
        verified["accepted"] is not True
        or verified["protocol"] != PROTOCOL_NAME
        or verified["protocol_manifest_sha256"]
        != current_inputs["protocol_manifest_sha256"]
        or verified["checkpoint_manifest_sha256"]
        != current_inputs["checkpoint_manifest_sha256"]
        or verified["language_cache_manifest_sha256"]
        != current_inputs["language_cache_manifest_sha256"]
        or not _is_commit(verified["groot_commit"])
        or verified["groot_tree_sha256"] != current_inputs["groot_bundle_sha256"]
    ):
        raise ValueError("verified protocol lineage mismatch")

    sources = _require_keys(
        evidence["source_manifests"], {"groot", "rlinf"}, "source manifests"
    )
    groot_manifest_path, groot = _validate_source_manifest(
        sources["groot"], "Groot source manifest"
    )
    rlinf_manifest_path, rlinf = _validate_source_manifest(
        sources["rlinf"], "RLInf source manifest"
    )
    if (
        groot["root"] != current_inputs["groot_bundle_path"]
        or groot["repository"]["commit"] != verified["groot_commit"]
    ):
        raise ValueError("Groot source manifest lineage mismatch")
    libero = _validate_libero_manifest(evidence["libero_manifest"])
    configs = _require_keys(
        evidence["evaluator_configs"], {"native", "rlinf"}, "evaluator configs"
    )
    validated_configs = {
        name: _validate_artifact(configs[name], f"{name} evaluator config")
        for name in ("native", "rlinf")
    }
    artifact_root = Path(groot["root"]).parents[1]
    expected_layout = {
        "groot": artifact_root / "sources/groot",
        "rlinf": artifact_root / "sources/rlinf",
        "libero": artifact_root / "libero-source",
        "checkpoint": artifact_root / "checkpoint/checkpoint-2000",
        "checkpoint_manifest": artifact_root / "checkpoint/checkpoint.manifest.json",
        "cache_manifest": artifact_root / "cache/cache.manifest.json",
        "protocol_manifest": artifact_root / "manifests/protocol.manifest.json",
        "groot_source_manifest": artifact_root / "manifests/groot-source.manifest.json",
        "rlinf_source_manifest": artifact_root / "manifests/rlinf-source.manifest.json",
        "libero_manifest": artifact_root / "manifests/libero-provenance.manifest.json",
        "runtime_manifest": artifact_root
        / "manifests/runtime-environment.manifest.json",
        "native_config": artifact_root / "configs/native-evaluator.resolved.json",
        "rlinf_config": artifact_root / "configs/rlinf-evaluator.resolved.json",
    }
    if (
        Path(current_inputs["protocol_manifest_path"])
        != expected_layout["protocol_manifest"]
        or groot_manifest_path != expected_layout["groot_source_manifest"]
        or rlinf_manifest_path != expected_layout["rlinf_source_manifest"]
        or _resolved(evidence["libero_manifest"]["path"])
        != expected_layout["libero_manifest"]
        or _resolved(evidence["runtime_environment_manifest"]["path"])
        != expected_layout["runtime_manifest"]
        or _resolved(validated_configs["native"]["path"])
        != expected_layout["native_config"]
        or _resolved(validated_configs["rlinf"]["path"])
        != expected_layout["rlinf_config"]
    ):
        raise ValueError(
            "Gate 0 manifests and configs must be inside the published artifact"
        )

    protocol_manifest = load_json(current_inputs["protocol_manifest_path"])
    verified_bundle_manifest = _resolved(
        protocol_manifest["groot_bundle_manifest_path"]
    )
    try:
        relative_bundle_manifest = verified_bundle_manifest.relative_to(
            Path(groot["root"])
        ).as_posix()
    except ValueError as error:
        raise ValueError(
            "protocol-verified Groot manifest is outside the source snapshot"
        ) from error
    expected_bundle_entry = {
        "path": relative_bundle_manifest,
        "sha256": current_inputs["groot_bundle_sha256"],
        "size": verified_bundle_manifest.stat().st_size,
    }
    if expected_bundle_entry not in groot["files"]:
        raise ValueError(
            "Groot source manifest does not bind the protocol-verified bundle manifest"
        )

    checkpoint_cache = _require_keys(
        evidence["checkpoint_cache"],
        {
            "checkpoint_manifest_path",
            "checkpoint_manifest_sha256",
            "checkpoint_root",
            "language_cache_manifest_path",
            "language_cache_manifest_sha256",
        },
        "checkpoint/cache provenance",
    )
    for key, expected in current_inputs.items():
        if key in checkpoint_cache and checkpoint_cache[key] != expected:
            raise ValueError("checkpoint/cache lineage mismatch")

    runtime_manifest = _validate_runtime_manifest(
        evidence["runtime_environment_manifest"]
    )
    _validate_runtime_lock_source(
        runtime_manifest, rlinf, str(sources["rlinf"]["sha256"])
    )
    rlinf_lock = rlinf["lockfile"]
    if rlinf_lock["path"] != FORMAL_LOCK_PATH:
        raise ValueError(
            "RLInf source snapshot does not bind the dedicated formal lock"
        )

    if (
        Path(groot["root"]) != expected_layout["groot"]
        or Path(rlinf["root"]) != expected_layout["rlinf"]
        or Path(libero["source_root"]) != expected_layout["libero"]
        or Path(current_inputs["checkpoint_root"]) != expected_layout["checkpoint"]
        or Path(current_inputs["checkpoint_manifest_path"])
        != expected_layout["checkpoint_manifest"]
        or Path(current_inputs["language_cache_manifest_path"])
        != expected_layout["cache_manifest"]
    ):
        raise ValueError(
            "checkpoint and frozen inputs must be inside the published artifact"
        )
    from rlinf.models.embodiment.n2.checkpoint_manifest import (
        verify_checkpoint_manifest,
    )

    verify_checkpoint_manifest(
        expected_layout["checkpoint"],
        expected_layout["checkpoint_manifest"],
        current_inputs["checkpoint_manifest_sha256"],
    )
    runtime_root = Path(runtime_manifest["root"])
    runtime_python = runtime_manifest["python_executable"]
    expected_executable = {
        "path": current_inputs["runtime_python_path"],
        "sha256": current_inputs["runtime_python_sha256"],
        "size": int(current_inputs["runtime_python_size"]),
    }
    if (
        runtime_root / runtime_python["path"] != Path(expected_executable["path"])
        or runtime_python["sha256"] != expected_executable["sha256"]
        or runtime_python["size"] != expected_executable["size"]
    ):
        raise ValueError("runtime Python executable lineage mismatch")

    current_process = _current_process_identity()
    if current_process["executable"] != expected_executable:
        raise ValueError("current process executable does not match runtime lineage")

    imports = _require_keys(
        evidence["imports"],
        {
            "av",
            "groot",
            "libero",
            "mujoco",
            "rlinf",
            "robosuite",
            "torch",
            "transformers",
        },
        "imports",
    )
    if current_process["imports"] != imports:
        raise ValueError("current process imports do not match Gate 0 evidence")
    for name, path_value in imports.items():
        path = _resolved(path_value)
        if name == "groot":
            roots = [Path(groot["root"])]
        elif name == "rlinf":
            roots = [Path(rlinf["root"])]
        elif name == "libero":
            roots = [Path(libero["inventories"]["python_source"]["root"])]
        else:
            roots = [Path(root) for root in runtime_manifest["allowed_import_roots"]]
        if not any(path.is_relative_to(root) for root in roots):
            raise ValueError(
                f"imported {name} module is outside its verified import root"
            )

    runtime = _require_keys(
        evidence["runtime"],
        {
            "cuda",
            "cuda_available",
            "gpu",
            "libero",
            "mujoco",
            "pyav",
            "python",
            "robosuite",
            "torch",
            "transformers",
        },
        "runtime versions",
    )
    if runtime != runtime_manifest["versions"] or current_process["runtime"] != runtime:
        raise ValueError(
            "current process runtime does not match the verified environment manifest"
        )
    return evidence


def collect_gate0_evidence(
    *,
    current_inputs: Mapping[str, str],
    verified_protocol: Mapping[str, object],
    rlinf_source_manifest: str | Path,
    groot_source_manifest: str | Path,
    libero_provenance_manifest: str | Path,
    runtime_environment_manifest: str | Path,
    native_evaluator_config: str | Path,
    rlinf_evaluator_config: str | Path,
) -> dict[str, Any]:
    """Collect complete Gate-0 evidence from verified local runtime state."""

    def artifact(path_value: str | Path) -> dict[str, str]:
        path = _resolved(path_value)
        return {"path": str(path), "sha256": _sha256_file(path)}

    def manifest(path_value: str | Path) -> dict[str, object]:
        result = artifact(path_value)
        result["value"] = load_json(path_value)
        return result

    current_process = _current_process_identity()
    evidence = {
        "accepted": True,
        "checkpoint_cache": {
            key: current_inputs[key]
            for key in (
                "checkpoint_manifest_path",
                "checkpoint_manifest_sha256",
                "checkpoint_root",
                "language_cache_manifest_path",
                "language_cache_manifest_sha256",
            )
        },
        "evaluator_configs": {
            "native": artifact(native_evaluator_config),
            "rlinf": artifact(rlinf_evaluator_config),
        },
        "imports": current_process["imports"],
        "libero_manifest": manifest(libero_provenance_manifest),
        "lineage": dict(current_inputs),
        "protocol": PROTOCOL_NAME,
        "runtime": current_process["runtime"],
        "runtime_environment_manifest": manifest(runtime_environment_manifest),
        "source_manifests": {
            "groot": manifest(groot_source_manifest),
            "rlinf": manifest(rlinf_source_manifest),
        },
        "verified_protocol": dict(verified_protocol),
    }
    return validate_gate0_evidence(evidence, current_inputs)


def _validate_frozen_modes(root: Path, *, preserve_executable: bool) -> None:
    root = root.resolve(strict=True)
    for path in [root, *root.rglob("*")]:
        mode = path.lstat().st_mode
        permissions = stat.S_IMODE(mode)
        if stat.S_ISLNK(mode):
            raise ValueError(f"finalized tree contains a symlink: {path}")
        if stat.S_ISDIR(mode):
            if permissions != 0o555:
                raise ValueError(f"finalized directory mode mismatch: {path}")
        elif stat.S_ISREG(mode):
            allowed = {0o444, 0o555} if preserve_executable else {0o444}
            if permissions not in allowed:
                raise ValueError(f"finalized file mode mismatch: {path}")
        else:
            raise ValueError(f"finalized tree contains a special file: {path}")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_tree(root: Path) -> None:
    directories = [root]
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        directory_path = Path(directory)
        directories.extend(directory_path / name for name in dirnames)
        for name in filenames:
            path = directory_path / name
            if path.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError(f"Gate 0 tree contains a non-regular file: {path}")
            descriptor = os.open(path, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    for directory in sorted(
        set(directories), key=lambda value: len(value.parts), reverse=True
    ):
        _fsync_directory(directory)


def _sha256sums_payload(root: Path, *, excluded_names: set[str] | None = None) -> bytes:
    excluded = {"SHA256SUMS"} if excluded_names is None else excluded_names
    records: list[tuple[bytes, bytes]] = []
    for path in root.rglob("*"):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"checksum tree contains a special file: {path}")
        relative_path = path.relative_to(root)
        if relative_path.as_posix() in excluded:
            continue
        relative = relative_path.as_posix()
        relative_bytes = os.fsencode(f"./{relative}")
        escaped = relative_bytes.replace(b"\\", b"\\\\").replace(b"\n", b"\\n")
        prefix = b"\\" if escaped != relative_bytes else b""
        line = prefix + _sha256_file(path).encode("ascii") + b"  " + escaped + b"\n"
        records.append((relative_bytes, line))
    return b"".join(line for _, line in sorted(records, key=lambda item: item[0]))


def _gate0_artifact_root(evidence: Mapping[str, Any]) -> Path:
    sources = _require_keys(
        evidence["source_manifests"], {"groot", "rlinf"}, "source manifests"
    )
    groot_value = _require_keys(
        sources["groot"], {"path", "sha256", "value"}, "Groot source manifest"
    )["value"]
    groot_manifest = _require_keys(
        groot_value,
        {"files", "inventory_sha256", "lockfile", "repository", "root", "schema"},
        "Groot source manifest value",
    )
    return Path(groot_manifest["root"]).parents[1].resolve(strict=True)


def _validate_gate0_frozen_inputs(evidence: Mapping[str, Any]) -> tuple[Path, Path]:
    artifact_root = _gate0_artifact_root(evidence)

    runtime_wrapper = _require_keys(
        evidence["runtime_environment_manifest"],
        {"path", "sha256", "value"},
        "runtime environment manifest",
    )
    runtime_value = _require_keys(
        runtime_wrapper["value"],
        {
            "allowed_import_roots",
            "dependency_check",
            "distributions",
            "files",
            "installer",
            "inventory_sha256",
            "lock_artifacts",
            "lockfile",
            "lock_source",
            "python_executable",
            "record_attestations",
            "root",
            "schema",
            "versions",
        },
        "runtime environment manifest value",
    )
    runtime_root = Path(runtime_value["root"]).resolve(strict=True)
    runtime_manifest_path = _resolved(runtime_wrapper["path"])

    expected_top_level = {
        "SHA256SUMS",
        "cache",
        "checkpoint",
        "configs",
        "libero-source",
        "manifests",
        "sources",
    }
    if {path.name for path in artifact_root.iterdir()} != expected_top_level:
        raise ValueError("finalized artifact top-level inventory mismatch")
    _validate_frozen_modes(artifact_root, preserve_executable=False)
    _validate_frozen_modes(runtime_root, preserve_executable=True)
    if stat.S_IMODE(runtime_manifest_path.stat().st_mode) != 0o444:
        raise ValueError("finalized runtime manifest mode mismatch")
    checksums = artifact_root / "SHA256SUMS"
    if (
        not checksums.is_file()
        or checksums.is_symlink()
        or checksums.read_bytes() != _sha256sums_payload(artifact_root)
    ):
        raise ValueError("finalized artifact SHA256SUMS inventory mismatch")
    return artifact_root, runtime_root


def _gate0_completion_value(
    result_path: Path, result: Mapping[str, Any]
) -> dict[str, object]:
    artifact_root, _ = _validate_gate0_frozen_inputs(result["evidence"])
    gate_root = result_path.parent
    gate_sums = gate_root / "sha256sums.txt"
    expected_gate_sums = _sha256sums_payload(
        gate_root, excluded_names={"completion.json", "sha256sums.txt"}
    )
    if (
        stat.S_IMODE(result_path.stat().st_mode) != 0o444
        or not gate_sums.is_file()
        or gate_sums.is_symlink()
        or stat.S_IMODE(gate_sums.stat().st_mode) != 0o444
        or gate_sums.read_bytes() != expected_gate_sums
    ):
        raise ValueError("Gate 0 checksum inventory is not finalized")
    runtime_manifest = _require_keys(
        result["evidence"]["runtime_environment_manifest"],
        {"path", "sha256", "value"},
        "runtime environment manifest",
    )["value"]
    return {
        "artifact_root": str(artifact_root),
        "artifact_sha256sums_sha256": _sha256_file(artifact_root / "SHA256SUMS"),
        "gate_result_sha256": _sha256_file(result_path),
        "gate_sha256sums_sha256": _sha256_file(gate_sums),
        "runtime_inventory_sha256": runtime_manifest["inventory_sha256"],
        "schema": "n2-gate0-completion-v1",
    }


def write_gate0_completion_marker(path: str | Path) -> Path:
    result_path = _resolved(path)
    result = load_gate_result(result_path)
    if result["accepted"] is not True or result["gate"] != 0:
        raise ValueError("Gate 0 result is not accepted")
    validate_gate0_evidence(result["evidence"], result["metadata"]["inputs"])
    artifact_root = _gate0_artifact_root(result["evidence"])
    if result_path.parent.name != "gate-0" or result_path.is_relative_to(artifact_root):
        raise ValueError("Gate 0 result must be in an external evaluation-run root")
    value = _gate0_completion_value(result_path, result)
    completion = result_path.parent / "completion.json"
    if completion.exists() or completion.is_symlink():
        raise FileExistsError(completion)
    _fsync_tree(result_path.parent)
    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".completion.json.staging-", dir=result_path.parent
    )
    temporary = Path(temporary_name)
    committed = False
    linked = False
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o444)
        temporary_descriptor = os.open(temporary, os.O_RDONLY)
        try:
            os.fsync(temporary_descriptor)
        finally:
            os.close(temporary_descriptor)
        os.link(temporary, completion)
        linked = True
        _fsync_directory(result_path.parent)
        temporary.unlink()
        _fsync_directory(result_path.parent)
        committed = True
        return completion
    finally:
        temporary.unlink(missing_ok=True)
        if linked and not committed:
            completion.unlink(missing_ok=True)
            _fsync_directory(result_path.parent)


def _validate_gate0_completion(path: str | Path, result: Mapping[str, Any]) -> None:
    result_path = _resolved(path)
    artifact_root = _gate0_artifact_root(result["evidence"])
    if result_path.parent.name != "gate-0" or result_path.is_relative_to(artifact_root):
        raise ValueError("Gate 0 result must be in an external evaluation-run root")
    completion = result_path.parent / "completion.json"
    if (
        not completion.is_file()
        or completion.is_symlink()
        or stat.S_IMODE(completion.stat().st_mode) != 0o444
        or load_json(completion) != _gate0_completion_value(result_path, result)
    ):
        raise ValueError("Gate 0 atomic completion marker is invalid")


def validate_prior_result(
    path: str | Path, *, expected_gate: int, current_inputs: Mapping[str, str]
) -> dict[str, Any]:
    result = load_gate_result(path)
    if result["accepted"] is not True or result["gate"] != expected_gate:
        raise ValueError("prior gate is not accepted with the expected identity")
    if result["metadata"]["inputs"] != dict(current_inputs):
        raise ValueError("prior gate lineage does not match current inputs")
    if expected_gate == 0:
        validate_gate0_evidence(result["evidence"], current_inputs)
        _validate_gate0_completion(path, result)
    return result


def _trace_sha256(value: object) -> str:
    return _canonical_sha256(value)


def validate_transition_evidence(
    value: object, current_inputs: Mapping[str, str]
) -> dict[str, Any]:
    keys = {
        "accepted",
        "exact_equal",
        "first_terminal_index",
        "first_terminal_observation_sha256",
        "native_trace",
        "native_trace_sha256",
        "protocol",
        "rlinf_trace",
        "rlinf_trace_sha256",
        "scripted_action_count",
        "scripted_actions",
        "scripted_actions_sha256",
        "source_lineage",
    }
    evidence = _require_keys(value, keys, "transition evidence")
    _reject_placeholder_or_nonfinite(evidence, "transition evidence")
    actions = evidence["scripted_actions"]
    count = evidence["scripted_action_count"]
    if count != 240 or actions != list(GATE1_ACTIONS):
        raise ValueError("scripted actions do not match the pinned Gate 1 fixture")
    if evidence["scripted_actions_sha256"] != GATE1_ACTIONS_SHA256:
        raise ValueError(
            "scripted action payload hash does not match the pinned fixture"
        )
    if (
        evidence["accepted"] is not True
        or evidence["exact_equal"] is not True
        or evidence["protocol"] != PROTOCOL_NAME
        or evidence["source_lineage"] != dict(current_inputs)
        or evidence["native_trace"] != evidence["rlinf_trace"]
        or evidence["native_trace_sha256"] != _trace_sha256(evidence["native_trace"])
        or evidence["rlinf_trace_sha256"] != _trace_sha256(evidence["rlinf_trace"])
    ):
        raise ValueError("transition trace equality, hash, or lineage mismatch")
    if not isinstance(evidence["native_trace"], list) or not evidence["native_trace"]:
        raise ValueError("transition trace must be a nonempty list")
    _validate_transition_trace(evidence["native_trace"], actions)
    terminal_index = evidence["first_terminal_index"]
    if (
        type(terminal_index) is not int
        or terminal_index != len(evidence["native_trace"]) - 1
        or evidence["native_trace"][terminal_index]["first_terminal"] is not True
        or evidence["first_terminal_observation_sha256"]
        != evidence["native_trace"][terminal_index]["observation_sha256"]
    ):
        raise ValueError(
            "transition trace is missing its exact first terminal observation"
        )
    return evidence


def _validate_transition_trace(trace: list[object], actions: list[object]) -> None:
    keys = {
        "action_id",
        "action_sha256",
        "first_terminal",
        "init_state_id",
        "main_image_sha256",
        "numeric_observation",
        "observation_sha256",
        "phase",
        "reward",
        "state_sha256",
        "step",
        "success",
        "task_name",
        "terminated",
        "truncated",
        "wrist_image_sha256",
    }
    phases = []
    for index, item in enumerate(trace):
        step = _require_keys(item, keys, "transition step schema")
        if step["step"] != index or type(step["step"]) is not int:
            raise ValueError("transition step schema has non-sequential IDs")
        if step["phase"] not in {"reset", "settle", "scripted"}:
            raise ValueError("transition step schema has an invalid phase")
        if step["phase"] != "scripted" and step["action_id"] is not None:
            raise ValueError(
                "transition reset/settle steps cannot claim scripted action IDs"
            )
        phases.append(step["phase"])
        if (
            step["task_name"] != GATE1_TASK_NAME
            or step["init_state_id"] != GATE1_INIT_STATE_ID
        ):
            raise ValueError(
                "transition step does not match the pinned task/init-state fixture"
            )
        for field in (
            "action_sha256",
            "main_image_sha256",
            "observation_sha256",
            "state_sha256",
            "wrist_image_sha256",
        ):
            if not _is_sha256(step[field]):
                raise ValueError("transition step schema has an invalid byte hash")
        for field in ("first_terminal", "success", "terminated", "truncated"):
            if type(step[field]) is not bool:
                raise ValueError("transition step schema has a non-Boolean flag")
        if (
            isinstance(step["reward"], bool)
            or not isinstance(step["reward"], int | float)
            or not math.isfinite(step["reward"])
        ):
            raise ValueError("transition step schema reward must be finite")
        observation = step["numeric_observation"]
        if (
            not isinstance(observation, list)
            or not observation
            or any(
                isinstance(number, bool)
                or not isinstance(number, int | float)
                or not math.isfinite(number)
                for number in observation
            )
        ):
            raise ValueError("transition numeric observations must be finite")
        if step["first_terminal"] and index != len(trace) - 1:
            raise ValueError("transition first terminal observation must end the trace")
        if step["first_terminal"] and not (
            step["success"] or step["terminated"] or step["truncated"]
        ):
            raise ValueError("transition first terminal step lacks a terminal signal")
    if phases[:6] != ["reset", "settle", "settle", "settle", "settle", "settle"]:
        raise ValueError(
            "transition trace must contain reset plus exactly five settle steps"
        )
    if not phases[6:] or any(phase != "scripted" for phase in phases[6:]):
        raise ValueError(
            "transition trace must contain scripted actions after settling"
        )
    if len(trace) != 6 + len(actions):
        raise ValueError("transition trace length does not match scripted action count")
    if (
        trace[0]["action_id"] is not None
        or trace[0]["action_sha256"] != GATE1_RESET_ACTION_SHA256
    ):
        raise ValueError(
            "transition reset action does not match the pinned no-action sentinel"
        )
    if any(
        step["action_id"] is not None
        or step["action_sha256"] != GATE1_SETTLE_ACTION_SHA256
        for step in trace[1:6]
    ):
        raise ValueError(
            "transition settle actions do not match the pinned zero action"
        )
    for index, step in enumerate(trace[6:]):
        if step["action_id"] != index or step["action_sha256"] != GATE1_ACTION_SHA256:
            raise ValueError("transition scripted action identity/hash mismatch")
    if (
        any(step["first_terminal"] for step in trace[:-1])
        or trace[-1]["first_terminal"] is not True
    ):
        raise ValueError(
            "transition trace must contain exactly one final first terminal step"
        )
    for step in trace[:-1]:
        if step["success"] or step["terminated"] or step["truncated"]:
            raise ValueError("transition fixture terminated before the pinned horizon")
    if (
        trace[-1]["success"]
        or trace[-1]["terminated"]
        or trace[-1]["truncated"] is not True
    ):
        raise ValueError(
            "transition final step must be the pinned unsuccessful horizon truncation"
        )


def _case_metadata(case_id: str) -> dict[str, object]:
    batch, camera, mode, kv = case_id.split("_")
    return {
        "batch_size": int(batch[1:]),
        "camera_valid_mask": [character == "1" for character in camera[3:]],
        "diagnostic": False,
        "mode": mode,
        "use_kv_cache": kv == "kvon",
    }


def _validate_metrics(
    value: object, *, case_id: str, cross_batch: bool = False
) -> None:
    keys = {
        "accepted",
        "action_dim",
        "executed_horizon",
        "gripper_sign_inversion",
        "max_absolute_error",
        "max_absolute_error_limit",
        "mean_absolute_error",
        "mean_absolute_error_limit",
        "reasons",
    }
    if cross_batch:
        keys |= {"b1_case_id", "b8_case_id"}
    else:
        keys |= {"acceptance_blocking", "metadata"}
    metrics = _require_keys(value, keys, f"frozen case {case_id}")
    if (
        metrics["accepted"] is not True
        or metrics["action_dim"] != 7
        or metrics["executed_horizon"] != 16
        or metrics["gripper_sign_inversion"] is not False
        or metrics["max_absolute_error_limit"] != 6e-3
        or metrics["mean_absolute_error_limit"] != 2e-3
        or metrics["reasons"] != []
    ):
        raise ValueError(f"frozen case metrics reject: {case_id}")
    for value_key, limit_key in (
        ("max_absolute_error", "max_absolute_error_limit"),
        ("mean_absolute_error", "mean_absolute_error_limit"),
    ):
        value_number = metrics[value_key]
        limit_number = metrics[limit_key]
        if (
            isinstance(value_number, bool)
            or not isinstance(value_number, int | float)
            or not math.isfinite(value_number)
            or value_number < 0
            or value_number > limit_number
        ):
            raise ValueError(f"frozen case numerical metrics reject: {case_id}")
    if not cross_batch:
        if metrics["acceptance_blocking"] is not True or metrics[
            "metadata"
        ] != _case_metadata(case_id):
            raise ValueError(f"frozen case metadata mismatch: {case_id}")


def validate_frozen_gate_evidence(value: object, gate: int) -> dict[str, Any]:
    record = _require_keys(
        value,
        {"accepted", "cases", "cross_batch", "gate", "protocol", "reasons"},
        "frozen gate record",
    )
    if (
        record["accepted"] is not True
        or record["gate"] != gate
        or record["protocol"] != PROTOCOL_NAME
        or record["reasons"] != []
    ):
        raise ValueError("frozen gate record is not accepted")
    cases = record["cases"]
    expected_cases = set(BLOCKING_CASE_IDS) | (
        {"B64_diagnostic"} if gate == 4 else set()
    )
    if not isinstance(cases, dict) or set(cases) != expected_cases:
        if gate == 4:
            raise ValueError("frozen gate B64 diagnostic case geometry mismatch")
        raise ValueError("frozen gate case geometry mismatch")
    for case_id in BLOCKING_CASE_IDS:
        _validate_metrics(cases[case_id], case_id=case_id)
    if gate == 4:
        diagnostic = _require_keys(
            cases["B64_diagnostic"],
            {
                "accepted",
                "action_dim",
                "executed_horizon",
                "gripper_sign_inversion",
                "max_absolute_error",
                "max_absolute_error_limit",
                "mean_absolute_error",
                "mean_absolute_error_limit",
                "reasons",
                "acceptance_blocking",
                "metadata",
            },
            "B64 diagnostic",
        )
        if (
            type(diagnostic["accepted"]) is not bool
            or diagnostic["acceptance_blocking"] is not False
            or diagnostic["metadata"] != {"batch_size": 64, "diagnostic": True}
            or diagnostic["action_dim"] != 7
            or diagnostic["executed_horizon"] != 16
        ):
            raise ValueError("B64 diagnostic metrics mismatch")
        for name in ("max_absolute_error", "mean_absolute_error"):
            number = diagnostic[name]
            if (
                isinstance(number, bool)
                or not isinstance(number, int | float)
                or not math.isfinite(number)
                or number < 0
            ):
                raise ValueError(
                    "B64 diagnostic metrics must be finite and nonnegative"
                )
        if type(diagnostic["gripper_sign_inversion"]) is not bool:
            raise ValueError("B64 diagnostic gripper flag must be Boolean")
        reasons = diagnostic["reasons"]
        if not isinstance(reasons, list) or any(
            not isinstance(reason, str) or not reason for reason in reasons
        ):
            raise ValueError("B64 diagnostic reasons schema mismatch")
        if diagnostic["accepted"] is not (not reasons):
            raise ValueError(
                "B64 diagnostic accepted flag and reasons are inconsistent"
            )
        if (
            diagnostic["max_absolute_error_limit"] != 6e-3
            or diagnostic["mean_absolute_error_limit"] != 2e-3
        ):
            raise ValueError("B64 diagnostic metric limits mismatch")
    cross = record["cross_batch"]
    if gate in (2, 3):
        if cross != {}:
            raise ValueError("cross-batch metrics are only valid for Gate 4")
    elif gate == 4:
        suffixes = {
            case_id.removeprefix("B1_")
            for case_id in BLOCKING_CASE_IDS
            if case_id.startswith("B1_")
        }
        if not isinstance(cross, dict) or set(cross) != suffixes:
            raise ValueError("Gate 4 cross-batch geometry mismatch")
        for suffix, sides in cross.items():
            if not isinstance(sides, dict) or set(sides) != {"left", "right"}:
                raise ValueError("Gate 4 cross-batch side schema mismatch")
            for side, metrics in sides.items():
                _validate_metrics(metrics, case_id=f"{suffix}:{side}", cross_batch=True)
                if (
                    metrics["b1_case_id"] != f"B1_{suffix}"
                    or metrics["b8_case_id"] != f"B8_{suffix}"
                ):
                    raise ValueError("Gate 4 cross-batch case identity mismatch")
    else:
        raise ValueError("frozen records are only valid for Gates 2--4")
    return record


def _validate_raw_payload(path: Path) -> dict[str, Any]:
    value = _require_keys(load_json(path), _RAW_RESULT_KEYS, "formal raw result")
    ids = value["libero_init_state_id"]
    scores = value["scores"]
    crashes = value["libero_env_crash"]
    steps = value["first_success_step"]
    if ids != list(range(50)) or crashes != [False] * 50:
        raise ValueError("formal result IDs or crash flags mismatch")
    if (
        not isinstance(scores, list)
        or len(scores) != 50
        or any(type(item) is not bool for item in scores)
    ):
        raise ValueError("formal scores must be 50 strict booleans")
    if not isinstance(steps, list) or len(steps) != 50:
        raise ValueError("formal first-success steps must contain 50 values")
    for score, step in zip(scores, steps, strict=True):
        if score and (type(step) is not int or not 1 <= step <= 240):
            raise ValueError(
                "successful formal result has an invalid first-success step"
            )
        if not score and step is not None:
            raise ValueError("failed formal result must have a null first-success step")
    return value


def _validate_bank_root(root: str | Path, gate_root: str | Path | None) -> Path:
    lexical = Path(root).expanduser()
    if lexical.is_symlink():
        raise ValueError("result bank root cannot be a symlink")
    resolved = reject_amlfs_07_path(lexical)
    if gate_root is not None:
        parent = Path(gate_root).expanduser().resolve(strict=True)
        if (
            not lexical.is_absolute()
            or lexical != resolved
            or resolved.parent != parent
            or resolved.name not in {"native-results", "rlinf-results"}
        ):
            raise ValueError(
                "result bank root must remain an exact child of the gate root"
            )
    if not resolved.is_dir():
        raise ValueError("result bank root is absent")
    if any(path.is_symlink() for path in resolved.rglob("*")):
        raise ValueError("result bank cannot contain any symlink")
    return resolved


def validate_task_bank(
    root: str | Path, task: str, *, gate_root: str | Path | None = None
) -> dict[str, object]:
    if task not in LIBERO_SPATIAL_TASKS:
        raise ValueError("Gate 5 task is not canonical")
    root_path = _validate_bank_root(root, gate_root)
    expected = root_path.joinpath(*task.split("/"), "raw_result.json")
    files = {
        path for path in root_path.rglob("*") if path.is_file() or path.is_symlink()
    }
    if files != {expected}:
        raise ValueError("Gate 5 result bank contains an extra or missing file")
    if expected.is_symlink():
        raise ValueError("Gate 5 result bank cannot contain a symlink")
    _validate_raw_payload(expected)
    return {
        "raw_result_path": str(expected),
        "raw_result_sha256": _sha256_file(expected),
    }


def validate_formal_bank(
    root: str | Path, *, gate_root: str | Path | None = None
) -> dict[str, object]:
    root_path = _validate_bank_root(root, gate_root)
    expected = {
        root_path.joinpath(*task.split("/"), "raw_result.json")
        for task in LIBERO_SPATIAL_TASKS
    }
    files = {
        path for path in root_path.rglob("*") if path.is_file() or path.is_symlink()
    }
    if files != expected:
        raise ValueError("Gate 6 result bank contains an extra or missing file")
    if any(path.is_symlink() for path in expected):
        raise ValueError("Gate 6 result bank cannot contain a symlink")
    hashes = {}
    for task in LIBERO_SPATIAL_TASKS:
        path = root_path.joinpath(*task.split("/"), "raw_result.json")
        _validate_raw_payload(path)
        hashes[task] = _sha256_file(path)
    return {"raw_result_sha256": hashes}


def hash_tree(root: str | Path) -> dict[str, str]:
    root_path = Path(root).resolve(strict=True)
    return {
        path.relative_to(root_path).as_posix(): _sha256_file(path)
        for path in sorted(root_path.rglob("*"))
        if path.is_file() and not path.is_symlink()
    }
