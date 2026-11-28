# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""In-process frozen Joint-step10000 dynamics runtime for Task2 GRPO.

Each environment worker deliberately reproduces the historical evaluator's
single-GPU, world-size-one Edge loader.  The independently loaded full model is
frozen, receives the byte-verified historical Euler4 sampler, and exposes the
strict batched tensor API consumed by RLinf's imagined environment.
"""

from __future__ import annotations

import base64
import binascii
from contextlib import contextmanager
import hashlib
import importlib
from importlib import metadata as importlib_metadata
import io
import json
import logging
import os
import stat
import subprocess
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Iterator

import numpy as np
import torch
from PIL import Image
from torch import nn

from dreamrl_cosmos3.constants import LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS
from dreamrl_cosmos3.edge_imagined_task2.contracts import (
    FD_ACTION_SHAPE,
    FD_CONDITION_SHAPE,
    FD_VIDEO_FRAMES,
    FD_VIDEO_SHAPE,
    IMAGE_HEIGHT,
    TASK2,
    validate_fd_action_batch,
    validate_fd_condition,
    validate_fd_condition_batch,
    validate_fd_video,
    validate_fd_video_batch,
)
from dreamrl_cosmos3.edge_imagined_task2.frozen import (
    _materialize_fingerprint_tensor,
    assert_module_frozen,
    freeze_module,
    module_state_fingerprint,
)
from dreamrl_cosmos3.edge_imagined_task2.euler4_adapter import (
    EULER4_SOLVER_IDENTITY,
    assert_task2_euler4_sampler,
    euler4_solver_identity,
    make_task2_euler4_sampler,
)


FD_FRAMEWORK_COMMIT = "67a53a1160088b4806220515b71c380c3cd3aed9"
FD_RUNTIME_PACKAGE_VERSIONS = {
    "tokenizers": "0.22.2",
    "transformers": "4.57.6",
}
HISTORICAL_SIMULATOR_RUNTIME_PACKAGE_VERSIONS = {
    "bddl": "3.6.0",
    "libero": "0.1.0",
    "mujoco": "3.3.5",
    "robosuite": "1.4.1",
}
FD_EXPERIMENT = "action_policy_forward_dynamics_libero_edge"
FD10000_DCP_URI = (
    "s3://GearHome/release/INPUT_REQUIRED"
    "checkpoints/iter_000010000/dcp"
)
FD10000_DCP_MANIFEST_SHA256 = (
    "8fc3cf643c671c6f403f1939874c27cdb6c6fc18baf3be84d8b706b3380fe039"
)
FD10000_RESOLVED_CONFIG_SHA256 = (
    "9e06c97c6c90c444e42951d9799e4affb67b9907f1062b9c2b47130b0b55b9b5"
)
FD_VAE_SHA256 = (
    "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36"
)
FD_VAE_SIZE = 2_818_839_170
SOURCE_ATTESTATION_FILENAME = ".dreamrl-source-attestation.json"
SOURCE_ATTESTATION_KIND = "dreamrl_source_attestation"
SOURCE_ATTESTATION_SCHEMA_VERSION = 1
SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL = "auto"
SERVER_SAMPLER_TRANSPORT_SENTINEL = "unipc"
HISTORICAL_EXACT50_PREFIX_PROMPTS = tuple(
    LIBERO_SPATIAL_TASK_ID_INSTRUCTIONS[:3]
)

log = logging.getLogger(__name__)

_CONFIG_FILE_ENV = "TASK2_FD_CONFIG_FILE"
_OUTPUT_DIR_ENV = "TASK2_FD_OUTPUT_DIR"
_VAE_PATH_ENV = "WAN_VAE_PATH"
_CREDENTIAL_PATH_ENVS = (
    "TASK2_FD_CREDENTIAL_PATH",
    "DREAMRL_EDGE_CREDENTIALS",
    "DREAMRL_S3_CREDENTIAL_PATH",
)
_SHA256_HEX_LENGTH = 64
_GIT_SHA_HEX_LENGTH = 40
_MISSING = object()


def _is_lower_hex(value: Any, length: int) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and all(character in "0123456789abcdef" for character in value)
    )


def _cfg_get(cfg: Any, name: str, default: Any = _MISSING) -> Any:
    if cfg is None:
        if default is _MISSING:
            raise KeyError(name)
        return default
    if isinstance(cfg, Mapping):
        if name in cfg:
            return cfg[name]
    else:
        getter = getattr(cfg, "get", None)
        if callable(getter):
            sentinel = object()
            value = getter(name, sentinel)
            if value is not sentinel:
                return value
        if hasattr(cfg, name):
            return getattr(cfg, name)
    if default is _MISSING:
        raise KeyError(name)
    return default


def _first_nonempty(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def _environment_first(names: tuple[str, ...]) -> str | None:
    return _first_nonempty(*(os.environ.get(name) for name in names))


def _require_sha256(value: Any, name: str) -> str:
    if not _is_lower_hex(value, _SHA256_HEX_LENGTH):
        raise ValueError(f"{name} must be a lowercase SHA256")
    return value


def _require_git_sha(value: Any, name: str) -> str:
    if not _is_lower_hex(value, _GIT_SHA_HEX_LENGTH):
        raise ValueError(f"{name} must be a lowercase 40-character Git SHA")
    return value


def _shape_tuple(value: Any, name: str) -> tuple[int, ...]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a sequence of integers")
    try:
        items = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a sequence of integers") from error
    if any(type(item) is not int for item in items):
        raise ValueError(f"{name} must be a sequence of integers")
    return items


def _resolved_directory(value: Any, name: str) -> Path:
    unresolved = Path(str(value)).expanduser()
    if unresolved.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {unresolved}")
    path = unresolved.resolve(strict=True)
    if not path.is_dir():
        raise NotADirectoryError(f"{name} is not a directory: {path}")
    return path


def _resolved_file(value: Any, name: str) -> Path:
    unresolved = Path(str(value)).expanduser()
    if unresolved.is_symlink():
        raise ValueError(f"{name} must not be a symlink: {unresolved}")
    path = unresolved.resolve(strict=True)
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not a regular file: {path}")
    return path


def _hash_regular_file(path: Path) -> tuple[str, int]:
    """Hash one ordinary file without following a final-component symlink."""

    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise RuntimeError(f"cannot safely open source file {path}: {error}") from error
    digest = hashlib.sha256()
    size = 0
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f"source inventory entry is not a regular file: {path}")
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
        after = os.fstat(descriptor)
        if (
            before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or size != after.st_size
        ):
            raise RuntimeError(f"source file changed while hashing: {path}")
    finally:
        os.close(descriptor)
    return digest.hexdigest(), size


def _resolve_fd_vae_identity() -> tuple[Path, dict[str, Any]]:
    value = os.environ.get(_VAE_PATH_ENV)
    if not value:
        raise RuntimeError(f"{_VAE_PATH_ENV} is required for frozen FD inference")
    path = _resolved_file(value, "frozen FD VAE")
    sha256, size = _hash_regular_file(path)
    if sha256 != FD_VAE_SHA256 or size != FD_VAE_SIZE:
        raise RuntimeError("frozen FD VAE identity differs")
    return path, {"path": str(path), "sha256": sha256, "size": size}


def _strict_json_object(data: bytes, path: Path) -> dict[str, Any]:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> Any:
        raise ValueError(f"invalid JSON constant {value!r} in {path}")

    try:
        value = json.loads(
            data.decode("utf-8"),
            object_pairs_hook=object_pairs,
            parse_constant=invalid_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid source attestation JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"source attestation root must be an object: {path}")
    return value


def _canonical_inventory_sha256(inventory: list[dict[str, Any]]) -> str:
    canonical = json.dumps(
        inventory,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _canonical_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("source inventory path must be nonempty text")
    if "\x00" in value or "\\" in value:
        raise ValueError(f"source inventory path is not canonical POSIX: {value!r}")
    path = Path(value)
    if (
        path.is_absolute()
        or value.startswith("./")
        or value.endswith("/")
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.as_posix() != value
    ):
        raise ValueError(f"source inventory path is not canonical POSIX: {value!r}")
    if value == SOURCE_ATTESTATION_FILENAME:
        raise ValueError("source inventory must exclude its attestation marker")
    return value


def _validate_attested_inventory(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError("source attestation inventory must be a list")
    if not value:
        raise ValueError("source attestation inventory must not be empty")
    inventory: list[dict[str, Any]] = []
    previous_path: str | None = None
    for index, entry in enumerate(value):
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "size"}:
            raise ValueError(
                f"source attestation inventory[{index}] has invalid fields"
            )
        relative = _canonical_relative_path(entry["path"])
        if previous_path is not None and relative <= previous_path:
            raise ValueError(
                "source attestation inventory paths must be strictly sorted"
            )
        sha256 = _require_sha256(
            entry["sha256"],
            f"source attestation inventory[{index}].sha256",
        )
        size = entry["size"]
        if type(size) is not int or size < 0:
            raise ValueError(
                f"source attestation inventory[{index}].size must be nonnegative"
            )
        inventory.append({"path": relative, "sha256": sha256, "size": size})
        previous_path = relative
    return inventory


def _actual_source_inventory(root: Path) -> list[dict[str, Any]]:
    inventory: list[dict[str, Any]] = []
    for current_text, directory_names, file_names in os.walk(
        root,
        topdown=True,
        followlinks=False,
    ):
        current = Path(current_text)
        for name in directory_names:
            directory = current / name
            if directory.is_symlink():
                raise ValueError(
                    f"attested source tree contains a symlink: {directory}"
                )
        for name in file_names:
            path = current / name
            relative = path.relative_to(root).as_posix()
            if relative == SOURCE_ATTESTATION_FILENAME:
                continue
            if path.is_symlink():
                raise ValueError(f"attested source tree contains a symlink: {path}")
            sha256, size = _hash_regular_file(path)
            inventory.append({"path": relative, "sha256": sha256, "size": size})
    inventory.sort(key=lambda entry: entry["path"])
    return inventory


@dataclass(frozen=True)
class SourceIdentity:
    git_commit: str
    mode: str
    tree_sha256: str | None


def _verify_source_attestation(
    root: Path,
    *,
    expected_commit: str,
    expected_tree_sha256: str,
    role: str,
) -> SourceIdentity:
    marker = root / SOURCE_ATTESTATION_FILENAME
    if not marker.exists():
        raise FileNotFoundError(
            f"{role} has no .git metadata and is missing {marker.name}"
        )
    if marker.is_symlink() or not marker.is_file():
        raise ValueError(f"{role} source attestation must be a regular file")
    marker_sha256, marker_size = _hash_regular_file(marker)
    if marker_size > 128 * 1024 * 1024:
        raise ValueError(f"{role} source attestation is unexpectedly large")
    marker_data = marker.read_bytes()
    if (
        len(marker_data) != marker_size
        or hashlib.sha256(marker_data).hexdigest() != marker_sha256
    ):
        raise RuntimeError(f"{role} source attestation changed while reading")
    value = _strict_json_object(marker_data, marker)
    expected_fields = {
        "git_commit",
        "inventory",
        "kind",
        "schema_version",
        "tree_sha256",
    }
    if set(value) != expected_fields:
        raise ValueError(f"{role} source attestation fields differ: {sorted(value)}")
    if (
        value["schema_version"] != SOURCE_ATTESTATION_SCHEMA_VERSION
        or value["kind"] != SOURCE_ATTESTATION_KIND
    ):
        raise ValueError(f"{role} source attestation schema/kind differs")
    attested_commit = _require_git_sha(
        value["git_commit"],
        f"{role} attested git_commit",
    )
    if attested_commit != expected_commit:
        raise RuntimeError(
            f"{role} attested Git commit {attested_commit} != {expected_commit}"
        )
    attested_tree = _require_sha256(
        value["tree_sha256"],
        f"{role} attested tree_sha256",
    )
    if attested_tree != expected_tree_sha256:
        raise RuntimeError(
            f"{role} attested tree SHA256 {attested_tree} " f"!= {expected_tree_sha256}"
        )
    inventory = _validate_attested_inventory(value["inventory"])
    canonical_tree = _canonical_inventory_sha256(inventory)
    if canonical_tree != attested_tree:
        raise RuntimeError(
            f"{role} canonical inventory SHA256 {canonical_tree} "
            f"!= attested {attested_tree}"
        )
    actual_inventory = _actual_source_inventory(root)
    if actual_inventory != inventory:
        expected_by_path = {entry["path"]: entry for entry in inventory}
        actual_by_path = {entry["path"]: entry for entry in actual_inventory}
        missing = sorted(set(expected_by_path) - set(actual_by_path))
        unexpected = sorted(set(actual_by_path) - set(expected_by_path))
        changed = sorted(
            path
            for path in set(expected_by_path) & set(actual_by_path)
            if expected_by_path[path] != actual_by_path[path]
        )
        raise RuntimeError(
            f"{role} source inventory mismatch: missing={missing[:5]} "
            f"unexpected={unexpected[:5]} changed={changed[:5]}"
        )
    return SourceIdentity(
        git_commit=attested_commit,
        mode="bundle_attestation",
        tree_sha256=attested_tree,
    )


def _git_head(path: Path) -> str:
    environment = dict(os.environ)
    environment["GIT_NO_LAZY_FETCH"] = "1"
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        env=environment,
        text=True,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"cannot resolve Git HEAD for {path}: {detail}")
    return _require_git_sha(result.stdout.strip(), f"Git HEAD for {path}")


def _resolve_source_identity(
    root: Path,
    *,
    expected_commit: str | None,
    expected_tree_sha256: str | None,
    role: str,
) -> SourceIdentity:
    if os.path.lexists(root / ".git"):
        actual_commit = _git_head(root)
        if expected_commit is not None and actual_commit != expected_commit:
            raise RuntimeError(
                f"{role} Git checkout mismatch: "
                f"{actual_commit} != {expected_commit}"
            )
        return SourceIdentity(
            git_commit=actual_commit,
            mode="git_rev_parse",
            tree_sha256=None,
        )
    if expected_commit is None:
        raise ValueError(
            f"{role} bundle without .git requires an explicit expected commit"
        )
    if expected_tree_sha256 is None:
        raise ValueError(
            f"{role} bundle without .git requires an explicit expected tree SHA256"
        )
    return _verify_source_attestation(
        root,
        expected_commit=_require_git_sha(expected_commit, f"{role} expected commit"),
        expected_tree_sha256=_require_sha256(
            expected_tree_sha256,
            f"{role} expected tree SHA256",
        ),
        role=role,
    )


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _prepend_source_paths(
    cosmos_source_path: Path,
    framework_path: Path,
    dependency_path: Path | None = None,
    simulator_dependency_path: Path | None = None,
) -> None:
    """Put the selected Edge sources first without retaining duplicate entries."""

    selected = [str(cosmos_source_path), str(framework_path)]
    if simulator_dependency_path is not None:
        selected.append(str(simulator_dependency_path))
    if dependency_path is not None:
        selected.append(str(dependency_path))
    sys.path[:] = [value for value in sys.path if value not in set(selected)]
    sys.path[:0] = selected


def _loaded_package_origins(package_name: str) -> tuple[Path, ...]:
    package = sys.modules.get(package_name)
    if package is None:
        return ()
    origins: list[Path] = []
    module_file = getattr(package, "__file__", None)
    if module_file:
        origins.append(Path(module_file).resolve())
    for value in getattr(package, "__path__", ()):
        origins.append(Path(value).resolve())
    return tuple(origins)


def _assert_loaded_package_under(package_name: str, root: Path) -> None:
    origins = _loaded_package_origins(package_name)
    if origins and not all(_path_is_within(origin, root) for origin in origins):
        raise RuntimeError(
            f"{package_name} was already imported outside required source "
            f"{root}: {[str(value) for value in origins]}"
        )


def _pin_loaded_package_under(package_name: str, root: Path) -> None:
    """Reject loaded files outside ``root`` and remove namespace fallbacks."""

    prefix = f"{package_name}."
    for module_name, module in tuple(sys.modules.items()):
        if module_name != package_name and not module_name.startswith(prefix):
            continue
        module_file = getattr(module, "__file__", None)
        if module_file is not None and not _path_is_within(
            Path(module_file).resolve(), root
        ):
            raise RuntimeError(
                f"{module_name} was already imported outside required source "
                f"{root}: {Path(module_file).resolve()}"
            )
        module_paths = getattr(module, "__path__", None)
        if module_paths is None:
            continue
        retained: list[str] = []
        for value in module_paths:
            resolved = Path(value).resolve()
            if _path_is_within(resolved, root) and str(resolved) not in retained:
                retained.append(str(resolved))
        if not retained:
            raise RuntimeError(
                f"{module_name} has no package path under required source {root}"
            )
        module.__path__ = retained
    _assert_loaded_package_under(package_name, root)


def _prepare_fd_runtime_imports(
    cosmos_source_path: Path,
    framework_path: Path,
    dependency_path: Path | None = None,
    simulator_dependency_path: Path | None = None,
) -> None:
    # The production image pins Torch 2.7 while the selected frozen FD
    # framework imports the Torch 2.10 hf_storage API eagerly.  Install the
    # inference-only compatibility module before importing that framework; the
    # helper is a no-op when Torch provides the API natively.
    from dreamrl_cosmos3.torch_hf_storage_compat import (
        install_torch_hf_storage_compat,
    )

    install_torch_hf_storage_compat()
    if dependency_path is None:
        dependency_path = Path(
            os.environ.get(
                "TASK2_FD_RUNTIME_ROOT",
                str(cosmos_source_path.parent / "rlinf/task2_fd_runtime"),
            )
        )
    if dependency_path.is_symlink():
        raise RuntimeError("FD runtime dependency root is a symlink")
    dependency_path = dependency_path.resolve(strict=True)
    if not dependency_path.is_dir():
        raise RuntimeError("FD runtime dependency root is not a directory")
    if simulator_dependency_path is None:
        configured_simulator_root = os.environ.get(
            "TASK2_HISTORICAL_SIMULATOR_RUNTIME_ROOT"
        )
        if configured_simulator_root:
            simulator_dependency_path = Path(configured_simulator_root)
    if simulator_dependency_path is not None:
        if simulator_dependency_path.is_symlink():
            raise RuntimeError("historical simulator runtime root is a symlink")
        simulator_dependency_path = simulator_dependency_path.resolve(strict=True)
        if not simulator_dependency_path.is_dir():
            raise RuntimeError(
                "historical simulator runtime root is not a directory"
            )
        for package_name in HISTORICAL_SIMULATOR_RUNTIME_PACKAGE_VERSIONS:
            _pin_loaded_package_under(package_name, simulator_dependency_path)
    for package_name in FD_RUNTIME_PACKAGE_VERSIONS:
        _assert_loaded_package_under(package_name, dependency_path)
    _assert_loaded_package_under("cosmos_framework", framework_path)
    _prepend_source_paths(
        cosmos_source_path,
        framework_path,
        dependency_path,
        simulator_dependency_path,
    )
    importlib.import_module("cosmos_framework")
    _assert_loaded_package_under("cosmos_framework", framework_path)
    for package_name, expected_version in FD_RUNTIME_PACKAGE_VERSIONS.items():
        importlib.import_module(package_name)
        _assert_loaded_package_under(package_name, dependency_path)
        actual_version = importlib_metadata.version(package_name)
        if actual_version != expected_version:
            raise RuntimeError(
                f"FD runtime package version differs: {package_name} "
                f"{actual_version} != {expected_version}"
            )
    if simulator_dependency_path is not None:
        for package_name, expected_version in (
            HISTORICAL_SIMULATOR_RUNTIME_PACKAGE_VERSIONS.items()
        ):
            importlib.import_module(package_name)
            _pin_loaded_package_under(package_name, simulator_dependency_path)
            actual_version = importlib_metadata.version(package_name)
            if actual_version != expected_version:
                raise RuntimeError(
                    "historical simulator runtime package version differs: "
                    f"{package_name} {actual_version} != {expected_version}"
                )


def _import_action_server(
    cosmos_source_path: Path,
    framework_path: Path,
    dependency_path: Path | None = None,
    simulator_dependency_path: Path | None = None,
) -> ModuleType:
    """Retain the legacy import helper for diagnostics, not Task2 production."""

    _prepare_fd_runtime_imports(
        cosmos_source_path,
        framework_path,
        dependency_path,
        simulator_dependency_path,
    )
    module = importlib.import_module(
        "cosmos_framework.scripts.action_policy_server_libero"
    )
    module_file = Path(str(module.__file__)).resolve()
    if not _path_is_within(module_file, framework_path):
        raise RuntimeError(
            "loaded ActionModelService from the wrong framework source: "
            f"{module_file} is not under {framework_path}"
        )
    return module


@dataclass(frozen=True)
class FrozenFDRuntimeConfig:
    """Fully resolved production loader inputs."""

    cosmos_source_path: Path
    framework_path: Path
    framework_commit: str
    framework_identity_mode: str
    framework_tree_sha256: str | None
    cosmos_commit: str
    cosmos_identity_mode: str
    cosmos_tree_sha256: str | None
    checkpoint_uri: str
    checkpoint_manifest_sha256: str
    config_file: Path
    config_sha256: str
    output_dir: Path
    credential_path: Path
    checkpoint_cache_dir: Path | None
    experiment: str
    sampler: str
    seed: int
    guidance: float
    num_steps: int
    fps: int

    @classmethod
    def resolve(
        cls,
        *,
        cfg: Any,
        config_file: str | Path | None,
        output_dir: str | Path | None,
        credential_path: str | Path | None,
        checkpoint_cache_dir: str | Path | None,
        experiment: str | None,
        expected_cosmos_commit: str | None,
        expected_cosmos_tree_sha256: str | None,
        expected_framework_tree_sha256: str | None,
        sampler: str,
        seed: int,
        guidance: float,
        num_steps: int,
        fps: int,
    ) -> "FrozenFDRuntimeConfig":
        checkpoint_uri = str(_cfg_get(cfg, "checkpoint_uri"))
        manifest_sha = _require_sha256(
            _cfg_get(cfg, "checkpoint_manifest_sha256"), "Task2 FD manifest"
        )
        native_comparison = checkpoint_uri != FD10000_DCP_URI
        if native_comparison:
            from dreamrl_cosmos3.task2_wm_comparison.contracts import selected_checkpoint

            selected_checkpoint(checkpoint_uri, manifest_sha)
        elif manifest_sha != FD10000_DCP_MANIFEST_SHA256:
            raise ValueError("Task2 FD checkpoint manifest differs from Joint step10000")
        if _cfg_get(cfg, "action_normalization", _MISSING) is not None:
            raise ValueError("Task2 FD requires action_normalization=None")

        expected_condition = _cfg_get(
            cfg,
            "expected_condition_shape",
            list(FD_CONDITION_SHAPE),
        )
        if _shape_tuple(expected_condition, "expected_condition_shape") != (
            FD_CONDITION_SHAPE
        ):
            raise ValueError(
                f"expected_condition_shape must equal {FD_CONDITION_SHAPE}"
            )
        expected_action = _cfg_get(
            cfg,
            "expected_action_shape",
            list(FD_ACTION_SHAPE),
        )
        if _shape_tuple(expected_action, "expected_action_shape") != FD_ACTION_SHAPE:
            raise ValueError(f"expected_action_shape must equal {FD_ACTION_SHAPE}")
        if int(_cfg_get(cfg, "expected_output_frames", FD_VIDEO_FRAMES)) != (
            FD_VIDEO_FRAMES
        ):
            raise ValueError(f"expected_output_frames must equal {FD_VIDEO_FRAMES}")

        cosmos_root = _resolved_directory(
            _cfg_get(cfg, "source_path"),
            "Task2 Cosmos source_path",
        )
        framework_root = _resolved_directory(
            _cfg_get(cfg, "framework_path"),
            "Task2 FD framework_path",
        )
        configured_framework_commit = _require_git_sha(
            _cfg_get(cfg, "framework_sha"),
            "Task2 FD framework_sha",
        )
        if configured_framework_commit != FD_FRAMEWORK_COMMIT:
            raise ValueError(f"Task2 FD framework_sha must equal {FD_FRAMEWORK_COMMIT}")
        expected_source_commit = _first_nonempty(
            expected_cosmos_commit,
            _cfg_get(cfg, "source_sha", None),
            _cfg_get(cfg, "cosmos_sha", None),
        )
        if expected_source_commit is not None:
            expected_source_commit = _require_git_sha(
                str(expected_source_commit),
                "Task2 Cosmos source SHA",
            )
        cosmos_expected_tree = _first_nonempty(
            expected_cosmos_tree_sha256,
            _cfg_get(cfg, "source_tree_sha256", None),
            _cfg_get(cfg, "cosmos_tree_sha256", None),
        )
        framework_expected_tree = _first_nonempty(
            expected_framework_tree_sha256,
            _cfg_get(cfg, "framework_tree_sha256", None),
        )
        framework_identity = _resolve_source_identity(
            framework_root,
            expected_commit=configured_framework_commit,
            expected_tree_sha256=framework_expected_tree,
            role="Task2 FD framework",
        )
        cosmos_identity = _resolve_source_identity(
            cosmos_root,
            expected_commit=expected_source_commit,
            expected_tree_sha256=cosmos_expected_tree,
            role="Task2 Cosmos source",
        )
        runtime_file = Path(__file__).resolve()
        if not _path_is_within(runtime_file, cosmos_root):
            raise RuntimeError(
                "Task2 FD factory was imported from the wrong Cosmos source: "
                f"{runtime_file} is not under {cosmos_root}"
            )

        config_file_value = _first_nonempty(
            config_file,
            _cfg_get(cfg, "config_file", None),
            os.environ.get(_CONFIG_FILE_ENV),
        )
        if config_file_value is None:
            raise ValueError(
                "Task2 FD requires config_file via factory_kwargs, fd.config_file, "
                f"or ${_CONFIG_FILE_ENV}"
            )
        resolved_config_file = _resolved_file(
            config_file_value,
            "Task2 FD training config_file",
        )
        config_sha256, _config_size = _hash_regular_file(resolved_config_file)
        expected_config_sha256 = FD10000_RESOLVED_CONFIG_SHA256
        if native_comparison:
            from dreamrl_cosmos3.task2_wm_comparison.contracts import inference_contract_sha256

            expected_config_sha256 = inference_contract_sha256()
        if config_sha256 != expected_config_sha256:
            raise RuntimeError(
                "Task2 FD resolved training config SHA256 "
                f"{config_sha256} != {expected_config_sha256}"
            )

        credential_value = _first_nonempty(
            credential_path,
            _cfg_get(cfg, "credential_path", None),
            _environment_first(_CREDENTIAL_PATH_ENVS),
        )
        if credential_value is None:
            raise ValueError(
                "Task2 FD requires an S3 credential path via factory_kwargs, "
                "fd.credential_path, or TASK2_FD_CREDENTIAL_PATH/"
                "DREAMRL_EDGE_CREDENTIALS"
            )
        resolved_credential = _resolved_file(
            credential_value,
            "Task2 FD S3 credential_path",
        )

        output_value = _first_nonempty(
            output_dir,
            _cfg_get(cfg, "output_dir", None),
            os.environ.get(_OUTPUT_DIR_ENV),
        )
        if output_value is None:
            rank = os.environ.get("RANK", "0")
            output_value = (
                Path("/tmp")
                / "dreamrl_task2_frozen_fd"
                / f"rank_{rank}_pid_{os.getpid()}"
            )
        resolved_output = Path(str(output_value)).expanduser().resolve()
        resolved_output.mkdir(parents=True, exist_ok=True)
        if not resolved_output.is_dir():
            raise NotADirectoryError(resolved_output)

        cache_value = _first_nonempty(
            checkpoint_cache_dir,
            _cfg_get(cfg, "checkpoint_cache_dir", None),
        )
        resolved_cache: Path | None = None
        if cache_value is not None:
            resolved_cache = Path(str(cache_value)).expanduser().resolve()
            resolved_cache.mkdir(parents=True, exist_ok=True)
            if not resolved_cache.is_dir():
                raise NotADirectoryError(resolved_cache)

        resolved_experiment = str(
            _first_nonempty(
                experiment,
                _cfg_get(cfg, "experiment", None),
                FD_EXPERIMENT,
            )
        )
        if resolved_experiment != FD_EXPERIMENT:
            raise ValueError(f"Task2 FD experiment must equal {FD_EXPERIMENT}")
        configured_solver = _cfg_get(cfg, "solver", None)
        if not isinstance(configured_solver, Mapping):
            raise ValueError("Task2 FD requires its full historical Euler4 solver seal")
        if set(configured_solver) != set(EULER4_SOLVER_IDENTITY):
            raise ValueError("Task2 FD solver seal fields changed")
        for name, expected in EULER4_SOLVER_IDENTITY.items():
            actual = configured_solver[name]
            if name == "time_grid":
                actual = list(actual)
            if actual != expected:
                raise ValueError(
                    f"Task2 FD solver seal {name}={actual!r}, expected {expected!r}"
                )
        if sampler != "euler4":
            raise ValueError("Task2 FD sampler must be historical Euler4")
        if type(seed) is not int or seed != EULER4_SOLVER_IDENTITY["seed"]:
            raise ValueError("Task2 FD seed must equal the historical value 42")
        if (
            type(num_steps) is not int
            or num_steps != EULER4_SOLVER_IDENTITY["forward_calls_per_action_chunk"]
            or type(fps) is not int
            or fps <= 0
        ):
            raise ValueError("Task2 FD requires num_steps=4 and a positive integer fps")
        if (
            not isinstance(guidance, (int, float))
            or not np.isfinite(guidance)
            or float(guidance) != EULER4_SOLVER_IDENTITY["guidance"]
        ):
            raise ValueError("Task2 FD guidance must equal 1.0")

        return cls(
            cosmos_source_path=cosmos_root,
            framework_path=framework_root,
            framework_commit=framework_identity.git_commit,
            framework_identity_mode=framework_identity.mode,
            framework_tree_sha256=framework_identity.tree_sha256,
            cosmos_commit=cosmos_identity.git_commit,
            cosmos_identity_mode=cosmos_identity.mode,
            cosmos_tree_sha256=cosmos_identity.tree_sha256,
            checkpoint_uri=checkpoint_uri,
            checkpoint_manifest_sha256=manifest_sha,
            config_file=resolved_config_file,
            config_sha256=config_sha256,
            output_dir=resolved_output,
            credential_path=resolved_credential,
            checkpoint_cache_dir=resolved_cache,
            experiment=resolved_experiment,
            sampler=sampler,
            seed=seed,
            guidance=float(guidance),
            num_steps=num_steps,
            fps=fps,
        )


def _nonempty_optimizer_attributes(service: Any) -> list[str]:
    """Detect training optimizers without confusing diffusion schedulers for one."""

    found: list[str] = []
    owners = (
        ("service", service),
        ("service.pipe", getattr(service, "pipe", None)),
        ("service.model", getattr(service, "model", None)),
    )
    for owner_name, owner in owners:
        if owner is None:
            continue
        for attribute in ("optimizer", "optimizers"):
            if getattr(owner, attribute, None) is not None:
                found.append(f"{owner_name}.{attribute}")
    return found


def _assert_no_optimizer(service: Any) -> None:
    found = _nonempty_optimizer_attributes(service)
    if found:
        raise RuntimeError(
            "frozen FD inference service unexpectedly owns optimizer state: " f"{found}"
        )


def _assert_effective_action_normalization_none(service: Any) -> None:
    service_config = getattr(service, "cfg", None)
    if service_config is None:
        raise RuntimeError("FD ActionModelService omitted its resolved config")
    if getattr(service_config, "action_stats_path", _MISSING) is not None:
        raise RuntimeError("FD service must not configure action normalization stats")
    if getattr(service_config, "action_normalization", None) != (
        SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL
    ):
        raise RuntimeError(
            "FD service changed its action-normalization transport sentinel"
        )
    normalization_state = {
        name: getattr(service, name, None)
        for name in (
            "action_mean",
            "action_std",
            "action_min",
            "action_range",
        )
    }
    if any(value is not None for value in normalization_state.values()):
        raise RuntimeError(
            "FD service unexpectedly loaded action-normalization tensors: "
            f"{normalization_state}"
        )
    if (
        getattr(service, "action_normalization", _MISSING) is not None
        or getattr(
            service,
            "_dreamrl_effective_action_normalization",
            _MISSING,
        )
        is not None
    ):
        raise RuntimeError("FD service effective action normalization must remain None")


def _materialize_lazy_edge_vision_state(service: Any) -> dict[str, Any]:
    """Load Edge's registered lazy vision tower before the frozen fingerprint."""

    language_model = getattr(
        getattr(getattr(service, "model", None), "net", None),
        "language_model",
        None,
    )
    ensure_vision_tower = getattr(language_model, "_ensure_vision_tower", None)
    if not callable(ensure_vision_tower):
        return {"status": "not_exposed"}
    asset: dict[str, Any] | None = None
    if getattr(language_model, "visual", None) is None:
        from dreamrl_cosmos3.spatial_sft.action_policy_server_compat import (
            validate_edge_vision_asset,
        )

        asset = validate_edge_vision_asset(verify_weights_hash=False)
        language_model._local_checkpoint_dir = str(asset["root"])
        with torch.inference_mode():
            ensure_vision_tower()
    if getattr(language_model, "visual", None) is None:
        raise RuntimeError("FD service did not materialize the Edge vision tower")
    return {
        "asset": asset,
        "status": "materialized_before_fingerprint",
    }


def _encode_condition_png(condition: torch.Tensor) -> str:
    condition = condition.detach().to(device="cpu").contiguous()
    array = condition.permute(1, 2, 0).numpy()
    image = Image.fromarray(array, mode="RGB")
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _decode_video_frame(value: Any, frame_index: int) -> torch.Tensor:
    if not isinstance(value, str):
        raise TypeError(f"FD response video[{frame_index}] must be base64 text")
    try:
        payload = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(
            f"FD response video[{frame_index}] is not valid base64"
        ) from error
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            if image.mode != "RGB":
                raise ValueError(
                    f"FD response video[{frame_index}] must be RGB, got {image.mode}"
                )
            expected_size = (FD_VIDEO_SHAPE[-1], FD_VIDEO_SHAPE[-2])
            if image.size != expected_size:
                raise ValueError(
                    f"FD response video[{frame_index}] must have size "
                    f"{expected_size}, got {image.size}"
                )
            array = np.asarray(image, dtype=np.uint8).copy()
    except (OSError, SyntaxError) as error:
        raise ValueError(
            f"FD response video[{frame_index}] is not a valid PNG"
        ) from error
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


@dataclass(frozen=True)
class _FrozenVisionTokenizerState:
    interface: Any
    container: Any
    module: nn.Module
    identity: dict[str, Any]


def _vision_tokenizer_scale(container: Any) -> tuple[torch.Tensor, torch.Tensor]:
    scale = getattr(container, "scale", None)
    if (
        not isinstance(scale, tuple)
        or len(scale) != 2
        or not all(isinstance(value, torch.Tensor) for value in scale)
        or any(tuple(value.shape) != (48,) for value in scale)
        or any(not bool(torch.isfinite(value).all()) for value in scale)
        or any(value.requires_grad for value in scale)
    ):
        raise RuntimeError("FD Wan2.2 VAE scale tensors changed identity")
    return scale


def _assert_vision_tokenizer_device(
    state: _FrozenVisionTokenizerState,
    expected: torch.device,
) -> None:
    devices = {
        value.device
        for value in (
            *state.module.parameters(),
            *state.module.buffers(),
            *_vision_tokenizer_scale(state.container),
        )
    }
    try:
        container_device = torch.device(state.container.device)
    except (RuntimeError, TypeError) as error:
        raise RuntimeError("FD Wan2.2 VAE container device is invalid") from error
    if (
        not devices
        or devices != {expected}
        or container_device != expected
    ):
        raise RuntimeError(
            "FD Wan2.2 VAE device placement changed: "
            f"actual={sorted(map(str, devices))}, "
            f"container={container_device}, expected={expected}"
        )


def _resolve_frozen_vision_tokenizer(
    model: nn.Module,
) -> _FrozenVisionTokenizerState:
    interface = getattr(model, "tokenizer_vision_gen", None)
    container = getattr(interface, "model", None)
    vae_model = getattr(container, "model", None)
    expected_module = "cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16"
    if (
        type(interface).__module__ != expected_module
        or type(interface).__name__ != "Wan2pt2VAEInterface"
        or type(container).__module__ != expected_module
        or type(container).__name__ != "WanVAE"
        or type(vae_model).__module__ != expected_module
        or type(vae_model).__name__ != "WanVAE_"
        or not isinstance(vae_model, nn.Module)
    ):
        raise RuntimeError("FD vision tokenizer is not the pinned Wan2.2 VAE")
    _vision_tokenizer_scale(container)
    freeze_module(vae_model)
    status = assert_module_frozen(vae_model)
    parameter = next(vae_model.parameters(), None)
    if parameter is None:
        raise RuntimeError("FD Wan2.2 VAE has no parameters")
    container.device = parameter.device
    state = _FrozenVisionTokenizerState(
        interface=interface,
        container=container,
        module=vae_model,
        identity={
            "container_type": f"{type(container).__module__}.{type(container).__name__}",
            "interface_type": f"{type(interface).__module__}.{type(interface).__name__}",
            "module_type": f"{type(vae_model).__module__}.{type(vae_model).__name__}",
            "parameter_count": status["parameter_count"],
            "state_tensors": status["state_tensors"],
            "status": "frozen",
        },
    )
    _assert_vision_tokenizer_device(state, parameter.device)
    return state


def _scale_state_fingerprint(container: Any) -> str:
    digest = hashlib.sha256()
    for index, value in enumerate(_vision_tokenizer_scale(container)):
        tensor = _materialize_fingerprint_tensor(
            value,
            f"vision_tokenizer_scale[{index}]",
        )
        metadata = json.dumps(
            {
                "dtype": str(tensor.dtype),
                "index": index,
                "shape": list(tensor.shape),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        for payload in (
            metadata,
            tensor.reshape(-1).view(torch.uint8).numpy().tobytes(),
        ):
            digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
            digest.update(payload)
    return digest.hexdigest()


def _rank_local_fd_state_fingerprint(
    module: nn.Module,
    vision_tokenizer: _FrozenVisionTokenizerState,
) -> tuple[str, dict[str, Any]]:
    """Hash main-model shards plus the replicated frozen Wan2.2 VAE."""

    components = {
        "main_model": {
            "sha256": module_state_fingerprint(module),
            "state_count": len(module.state_dict()),
        },
        "vision_tokenizer_module": {
            "sha256": module_state_fingerprint(vision_tokenizer.module),
            "state_count": len(vision_tokenizer.module.state_dict()),
        },
        "vision_tokenizer_scale": {
            "sha256": _scale_state_fingerprint(vision_tokenizer.container),
            "state_count": 2,
        },
    }
    local_sha256 = hashlib.sha256(
        json.dumps(
            components,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    state_count = sum(value["state_count"] for value in components.values())
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        backend = str(torch.distributed.get_backend())
    else:
        world_size = 1
        rank = 0
        backend = "none"
    return local_sha256, {
        "algorithm": "sha256",
        "backend": backend,
        "components": components,
        "coverage": "all_fd_model_and_vision_tokenizer_state_rank_local_shard",
        "rank": rank,
        "sha256": local_sha256,
        "state_count": state_count,
        "world_size": world_size,
    }


class FrozenForwardDynamicsRuntime:
    """Strict serial adapter around one independently loaded FD service."""

    def __init__(
        self,
        service: Any,
        config: FrozenFDRuntimeConfig,
        *,
        edge_processor_identity: Mapping[str, Any] | None = None,
        transport: str = "png",
        minimum_free_cuda_bytes: int = 0,
    ) -> None:
        if transport not in ("png", "tensor"):
            raise ValueError("FD transport must be png or tensor")
        if transport == "tensor" and not callable(getattr(service, "predict_tensor", None)):
            raise TypeError("FD tensor transport requires predict_tensor")
        self._transport = transport
        self._minimum_free_cuda_bytes = int(minimum_free_cuda_bytes)
        self._transport_memory_observed = False
        model = getattr(service, "model", None)
        if not isinstance(model, nn.Module):
            raise TypeError("FD ActionModelService must expose a torch.nn.Module")
        self._service = service
        self._config = config
        self._sampler = getattr(model, "sampler", None)
        assert_task2_euler4_sampler(self._sampler)
        attached_solver_identity = getattr(
            service, "_dreamrl_fd_solver_identity", None
        )
        if attached_solver_identity != euler4_solver_identity():
            raise RuntimeError("FD service omitted its historical Euler4 identity")
        self._solver_forward_calls_at_start = self._sampler.forward_calls
        self._edge_processor_identity = dict(edge_processor_identity or {})
        self._vae_identity = dict(
            getattr(service, "_dreamrl_fd_vae_identity", {})
        )
        if self._vae_identity.get("sha256") != FD_VAE_SHA256:
            raise RuntimeError("FD ActionModelService omitted its frozen VAE identity")
        self._vision_state = dict(getattr(service, "_dreamrl_edge_vision_state", {}))
        self._historical_singleton_load = dict(
            getattr(service, "_dreamrl_historical_singleton_load", {})
        )
        if self._historical_singleton_load.get("status") != "passed":
            raise RuntimeError(
                "FD service omitted its historical singleton-load receipt"
            )
        dtensor_initialization = getattr(
            service, "_dreamrl_edge_dtensor_initialization", None
        )
        self._dtensor_initialization = (
            dict(dtensor_initialization)
            if isinstance(dtensor_initialization, dict)
            else {}
        )
        networks = self._dtensor_initialization.get("networks")
        if (
            self._dtensor_initialization.get("status") != "passed"
            or self._dtensor_initialization.get("ema_network") != "absent"
            or not isinstance(networks, dict)
            or set(networks) != {"net"}
        ):
            raise RuntimeError(
                "FD ActionModelService omitted its guarded DTensor "
                "initialization receipt"
            )
        self.model = freeze_module(model)
        _assert_no_optimizer(service)
        _assert_effective_action_normalization_none(service)
        self._vision_tokenizer = _resolve_frozen_vision_tokenizer(self.model)
        self._request_lock = threading.Lock()
        self._request_id = 0
        self._onload_device = self.device
        (
            self._start_local_digest,
            self._start_fingerprint,
        ) = _rank_local_fd_state_fingerprint(
            self.model,
            self._vision_tokenizer,
        )

    @property
    def device(self) -> torch.device:
        parameter = next(self.model.parameters(), None)
        if parameter is not None:
            return parameter.device
        buffer = next(self.model.buffers(), None)
        return torch.device("cpu") if buffer is None else buffer.device

    @property
    def start_fingerprint(self) -> dict[str, Any]:
        return dict(self._start_fingerprint)

    def artifact_identity(self) -> dict[str, Any]:
        return {
            "action_normalization": None,
            "effective_action_normalization": None,
            "checkpoint_manifest_sha256": (self._config.checkpoint_manifest_sha256),
            "checkpoint_uri": self._config.checkpoint_uri,
            "config_file": str(self._config.config_file),
            "config_sha256": self._config.config_sha256,
            "cosmos_identity_mode": self._config.cosmos_identity_mode,
            "cosmos_sha": self._config.cosmos_commit,
            "cosmos_tree_sha256": self._config.cosmos_tree_sha256,
            "dtensor_initialization": self._dtensor_initialization,
            "edge_processor": dict(self._edge_processor_identity),
            "fd_framework_sha": self._config.framework_commit,
            "framework_identity_mode": self._config.framework_identity_mode,
            "framework_sha": self._config.framework_commit,
            "framework_tree_sha256": self._config.framework_tree_sha256,
            "historical_singleton_load": self._historical_singleton_load,
            "load_training_state": False,
            "optimizer_created": False,
            "solver": euler4_solver_identity(),
            "server_action_normalization_transport_sentinel": (
                SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL
            ),
            "task_id": TASK2.task_id,
            "transport": self._transport,
            "use_ema_weights": False,
            "vae": dict(self._vae_identity),
            "vision_tokenizer": self._vision_tokenizer.identity,
            "vision_state": self._vision_state,
            "weight_source": "model",
        }

    def fingerprint(self) -> dict[str, Any]:
        assert_module_frozen(self.model)
        assert_module_frozen(self._vision_tokenizer.module)
        _local_sha256, fingerprint = _rank_local_fd_state_fingerprint(
            self.model,
            self._vision_tokenizer,
        )
        return fingerprint

    def frozen_report(self) -> dict[str, Any]:
        status = assert_module_frozen(self.model)
        vision_tokenizer_status = assert_module_frozen(self._vision_tokenizer.module)
        local_sha256, fingerprint = _rank_local_fd_state_fingerprint(
            self.model,
            self._vision_tokenizer,
        )
        if (
            local_sha256 != self._start_local_digest
            or fingerprint != self._start_fingerprint
        ):
            raise RuntimeError("frozen FD model state fingerprint changed")
        _assert_no_optimizer(self._service)
        _assert_effective_action_normalization_none(self._service)
        solver = self._solver_report()
        return {
            **status,
            "dtensor_initialization": self._dtensor_initialization,
            "effective_action_normalization": None,
            "fingerprint": fingerprint,
            "historical_singleton_load": self._historical_singleton_load,
            "optimizer_created": False,
            "solver": solver,
            "server_action_normalization_transport_sentinel": (
                SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL
            ),
            "start_fingerprint": self.start_fingerprint,
            "vision_tokenizer": {
                **self._vision_tokenizer.identity,
                "frozen_status": vision_tokenizer_status,
            },
        }

    def eval(self) -> "FrozenForwardDynamicsRuntime":
        self.model.eval()
        self._vision_tokenizer.module.eval()
        assert_module_frozen(self.model)
        assert_module_frozen(self._vision_tokenizer.module)
        return self

    def to(
        self,
        device: str | int | torch.device,
    ) -> "FrozenForwardDynamicsRuntime":
        target = torch.device(device)
        self.model.to(target)
        actual_target = self.device
        clear_decoder_cache = getattr(
            self._vision_tokenizer.module,
            "clear_decoder_cache",
            None,
        )
        if callable(clear_decoder_cache):
            clear_decoder_cache()
        self._vision_tokenizer.module.to(actual_target)
        self._vision_tokenizer.container.scale = tuple(
            value.to(actual_target)
            for value in _vision_tokenizer_scale(self._vision_tokenizer.container)
        )
        self._vision_tokenizer.container.device = actual_target
        freeze_module(self.model)
        freeze_module(self._vision_tokenizer.module)
        assert_module_frozen(self.model)
        assert_module_frozen(self._vision_tokenizer.module)
        _assert_vision_tokenizer_device(self._vision_tokenizer, actual_target)
        local_sha256, _fingerprint = _rank_local_fd_state_fingerprint(
            self.model,
            self._vision_tokenizer,
        )
        if local_sha256 != self._start_local_digest:
            raise RuntimeError("frozen FD local model state fingerprint changed")
        if actual_target.type == "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    def offload(self) -> None:
        current = self.device
        if current.type != "cpu":
            self._onload_device = current
        self.to("cpu")

    def onload(self) -> None:
        target = self._onload_device
        if target.type == "cpu":
            if not torch.cuda.is_available():
                raise RuntimeError("cannot onload frozen FD without CUDA")
            target = torch.device("cuda")
        self.to(target)

    def close(self) -> None:
        """The in-process service owns no background server or executor."""

    def _next_request_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _solver_report(self) -> dict[str, Any]:
        sampler = getattr(self.model, "sampler", None)
        if sampler is not self._sampler:
            raise RuntimeError("Task2 FD historical Euler4 sampler object changed")
        assert_task2_euler4_sampler(sampler)
        observed = sampler.forward_calls - self._solver_forward_calls_at_start
        expected = self._request_id * EULER4_SOLVER_IDENTITY[
            "forward_calls_per_action_chunk"
        ]
        if observed != expected:
            raise RuntimeError(
                "Task2 FD Euler4 forward count changed: "
                f"observed={observed}, expected={expected}"
            )
        return {
            **euler4_solver_identity(),
            "action_chunks": self._request_id,
            "model_forward_calls": observed,
        }

    def solver_report(self) -> dict[str, Any]:
        """Expose the live fail-closed Euler4 call-count receipt."""

        return self._solver_report()

    def _generate_one(
        self,
        condition: torch.Tensor,
        action: torch.Tensor,
        *,
        prompt: str,
    ) -> torch.Tensor:
        self._solver_report()
        request_id = self._next_request_id()
        request = {
            "action": action.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .tolist(),
            "domain_name": "libero",
            "fd_request_id": request_id,
            "image": (
                condition.detach().to(device="cpu").contiguous()
                if self._transport == "tensor"
                else _encode_condition_png(condition)
            ),
            "image_size": IMAGE_HEIGHT,
            "mode": "forward_dynamics",
            "prompt": prompt,
            "request_id": request_id,
        }
        response = (
            self._service.predict_tensor(request)
            if self._transport == "tensor"
            else self._service.predict_policy(request)
        )
        self._solver_report()
        if not isinstance(response, Mapping):
            raise TypeError("FD ActionModelService returned a non-mapping response")
        expected_identity = {
            "fd_request_id": request_id,
            "mode": "forward_dynamics",
            "request_id": request_id,
        }
        for name, expected in expected_identity.items():
            if response.get(name) != expected:
                raise RuntimeError(
                    f"FD response {name}={response.get(name)!r}, expected {expected!r}"
                )
        if self._transport == "tensor":
            return validate_fd_video(response.get("video"))
        encoded = response.get("video")
        if not isinstance(encoded, list) or len(encoded) != FD_VIDEO_FRAMES:
            raise RuntimeError(
                f"FD response must contain exactly {FD_VIDEO_FRAMES} video frames"
            )
        return torch.stack(
            [
                _decode_video_frame(value, frame_index)
                for frame_index, value in enumerate(encoded)
            ],
            dim=1,
        )

    def _generate_batch(
        self,
        *,
        condition: torch.Tensor,
        action: torch.Tensor,
        prompt: str,
    ) -> torch.Tensor:
        """Generate uint8 ``[B,3,17,256,512]`` video on the CPU.

        The underlying original-framework service accepts one request at a
        time.  Batching is therefore a strict serial lane around that service;
        model inference itself remains under its own inference-mode lock.
        """

        condition_batch = validate_fd_condition_batch(condition)
        action_batch = validate_fd_action_batch(action)
        if condition_batch.shape[0] != action_batch.shape[0]:
            raise ValueError("FD condition/action batch sizes must match")
        assert_module_frozen(self.model)
        assert_module_frozen(self._vision_tokenizer.module)
        _assert_no_optimizer(self._service)
        _assert_effective_action_normalization_none(self._service)
        self._solver_report()
        with self._request_lock:
            with torch.inference_mode():
                videos = [
                    self._generate_one(
                        condition_batch[index],
                        action_batch[index],
                        prompt=prompt,
                    )
                    for index in range(condition_batch.shape[0])
                ]
        result = torch.stack(videos, dim=0)
        if self._minimum_free_cuda_bytes:
            free, total = torch.cuda.mem_get_info(self.device)
            if free < self._minimum_free_cuda_bytes:
                raise RuntimeError(f"FD transport memory headroom gate not met: free={free}, total={total}")
            if not self._transport_memory_observed:
                log.info("FD transport colocated memory gate passed: free=%d total=%d", free, total)
                self._transport_memory_observed = True
        validate_fd_video_batch(result)
        assert_module_frozen(self.model)
        assert_module_frozen(self._vision_tokenizer.module)
        _assert_no_optimizer(self._service)
        _assert_effective_action_normalization_none(self._service)
        self._solver_report()
        return result

    def generate(
        self,
        *,
        condition: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Generate one Task2 FD chunk through the frozen training path."""

        return self._generate_batch(
            condition=condition,
            action=action,
            prompt=TASK2.prompt,
        )

    def generate_for_historical_exact50(
        self,
        *,
        condition: torch.Tensor,
        action: torch.Tensor,
        prompt: str,
    ) -> torch.Tensor:
        """Replay the task0/task1 prefix used by the sealed exact500 worker."""

        if prompt not in HISTORICAL_EXACT50_PREFIX_PROMPTS:
            raise ValueError("historical exact50 prefix prompt is outside tasks 0-2")
        return self._generate_batch(
            condition=condition,
            action=action,
            prompt=prompt,
        )


_DISTRIBUTED_ENVIRONMENT_KEYS = (
    "GROUP_RANK",
    "GROUP_WORLD_SIZE",
    "LOCAL_RANK",
    "LOCAL_WORLD_SIZE",
    "MASTER_ADDR",
    "MASTER_PORT",
    "RANK",
    "ROLE_RANK",
    "ROLE_WORLD_SIZE",
    "TORCHELASTIC_MAX_RESTARTS",
    "TORCHELASTIC_RESTART_COUNT",
    "TORCHELASTIC_RUN_ID",
    "TORCHELASTIC_USE_AGENT_STORE",
    "WORLD_SIZE",
)


def _assert_default_process_group_uninitialized(stage: str) -> None:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise RuntimeError(
            "Task2 historical singleton FD forbids an initialized default "
            f"process group ({stage})"
        )


@contextmanager
def _historical_singleton_loader_environment() -> Iterator[dict[str, Any]]:
    """Hide worker/rank transport variables while the historical loader runs."""

    _assert_default_process_group_uninitialized("before load")
    previous = {name: os.environ.get(name) for name in _DISTRIBUTED_ENVIRONMENT_KEYS}
    worker_environment = {
        name: value for name, value in previous.items() if value is not None
    }
    for name in _DISTRIBUTED_ENVIRONMENT_KEYS:
        os.environ.pop(name, None)
    try:
        yield worker_environment
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    _assert_default_process_group_uninitialized("after load")


def _singleton_cuda_topology() -> dict[str, Any]:
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Task2 historical singleton FD requires exactly one visible CUDA device"
        )
    current_device = torch.cuda.current_device()
    if current_device != 0:
        raise RuntimeError(
            "Task2 historical singleton FD requires visible CUDA device index 0"
        )
    return {
        "cuda_device_count": 1,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "current_cuda_device": current_device,
    }


def _credential_environment_receipt(path: Path) -> dict[str, Any]:
    payload = _strict_json_object(path.read_bytes(), path)
    mapping = {
        "aws_access_key_id": "AWS_ACCESS_KEY_ID",
        "aws_secret_access_key": "AWS_SECRET_ACCESS_KEY",
        "endpoint_url": "AWS_ENDPOINT_URL",
        "region_name": "AWS_DEFAULT_REGION",
    }
    if set(payload) != set(mapping):
        raise RuntimeError("Task2 FD credential file fields changed")
    mismatches = [
        env_name
        for field, env_name in mapping.items()
        if os.environ.get(env_name) != payload[field]
    ]
    if mismatches:
        raise RuntimeError(
            "Task2 historical loader credential environment differs from the "
            f"sealed credential file: {sorted(mismatches)}"
        )
    sha256, size = _hash_regular_file(path)
    return {
        "credential_file_sha256": sha256,
        "credential_file_size": size,
        "environment_fields_verified": sorted(mapping.values()),
    }


def _historical_asset_receipt(
    edge_processor_identity: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from dreamrl_cosmos3.edge_spatial_sft.processor import PROCESSOR_FILES
    from dreamrl_cosmos3.joint_policy_fd.contracts import PROCESSOR_ROOT, VAE_PATH

    configured_vae, configured_vae_identity = _resolve_fd_vae_identity()
    historical_vae = _resolved_file(VAE_PATH, "historical Task2 FD VAE")
    if historical_vae != configured_vae:
        historical_sha256, historical_size = _hash_regular_file(historical_vae)
        if (
            historical_sha256 != configured_vae_identity["sha256"]
            or historical_size != configured_vae_identity["size"]
        ):
            raise RuntimeError("historical Task2 FD VAE differs from the sealed VAE")
    vae_identity = {
        **configured_vae_identity,
        "historical_load_path": str(historical_vae),
    }

    bundle_root = _resolved_directory(
        edge_processor_identity.get("root"),
        "bundle-local Task2 Edge processor",
    )
    historical_root = _resolved_directory(
        PROCESSOR_ROOT,
        "historical Task2 Edge processor",
    )
    inventory = []
    for relative in PROCESSOR_FILES:
        historical_file = _resolved_file(
            historical_root / relative,
            f"historical Task2 Edge processor {relative}",
        )
        bundle_file = _resolved_file(
            bundle_root / relative,
            f"bundle-local Task2 Edge processor {relative}",
        )
        historical_sha256, historical_size = _hash_regular_file(historical_file)
        bundle_sha256, bundle_size = _hash_regular_file(bundle_file)
        if (historical_sha256, historical_size) != (bundle_sha256, bundle_size):
            raise RuntimeError(
                f"historical Task2 Edge processor file differs: {relative}"
            )
        inventory.append(
            {
                "path": relative,
                "sha256": historical_sha256,
                "size": historical_size,
            }
        )
    return vae_identity, {
        "bundle_root": str(bundle_root),
        "historical_load_root": str(historical_root),
        "inventory_sha256": _canonical_inventory_sha256(inventory),
        "status": "bytewise_identical",
    }


def _validate_historical_singleton_policy(policy: Any) -> dict[str, Any]:
    model = getattr(policy, "model", None)
    if not isinstance(policy, nn.Module) or not isinstance(model, nn.Module):
        raise TypeError("historical Task2 FD loader did not return a policy module")
    _assert_default_process_group_uninitialized("model validation")
    expected_policy = {
        "action_chunk_size": FD_ACTION_SHAPE[0],
        "action_normalization": "quantile_rot",
        "denoise_step_order": (2, 1, 0),
        "eval_num_steps": 4,
        "eval_sampler": "deterministic_flow",
        "eval_seed": 42,
        "format_prompt_as_json": True,
        "fps": 20,
        "image_size": IMAGE_HEIGHT,
        "max_action_dim": 64,
        "raw_action_dim": FD_ACTION_SHAPE[1],
        "seed": 0,
        "stochastic_denoise_steps": 3,
        "train_num_steps": 4,
    }
    for name, expected in expected_policy.items():
        actual = getattr(policy, name, _MISSING)
        if name == "denoise_step_order" and actual is not _MISSING:
            actual = tuple(actual)
        if actual != expected:
            raise RuntimeError(
                f"historical Task2 FD policy {name}={actual!r}, expected {expected!r}"
            )

    model_config = getattr(model, "config", None)
    tokenizer_config = _cfg_get(model_config, "tokenizer", None)
    configured_durations = _cfg_get(
        tokenizer_config, "encode_exact_durations", ()
    )
    try:
        exact_durations = list(configured_durations)
    except TypeError:
        exact_durations = []
    max_tokens = _cfg_get(model_config, "max_num_tokens_after_packing", None)
    if exact_durations != [17, 61, 73] or max_tokens != 74000:
        raise RuntimeError(
            "historical Task2 Edge model config changed: "
            f"encode_exact_durations={exact_durations}, max_tokens={max_tokens}"
        )
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = ()  # type: ignore[assignment,misc]
    distributed_state = [
        name
        for name, value in model.state_dict().items()
        if isinstance(value, DTensor)
    ]
    if distributed_state:
        raise RuntimeError(
            "historical Task2 singleton FD unexpectedly contains DTensor state: "
            f"{distributed_state[:3]}"
        )
    reported_model_device = torch.device(policy._model_device())
    if reported_model_device.type != "cuda" or reported_model_device.index not in (
        None,
        0,
    ):
        raise RuntimeError(
            "historical Task2 singleton FD loaded on "
            f"{reported_model_device}, expected logical cuda:0"
        )
    model_device = torch.device("cuda", 0)
    return {
        "compile_config": {"enabled": False},
        "default_process_group_initialized": False,
        "distributed_tensor_count": 0,
        "encode_exact_durations": exact_durations,
        "max_num_tokens_after_packing": max_tokens,
        "model_device": str(model_device),
        "parallelism_config": {
            "cfg_parallel_shard_degree": 1,
            "context_parallel_shard_degree": 1,
            "data_parallel_shard_degree": 1,
            "enable_inference_mode": True,
        },
        "policy_contract": expected_policy,
    }


def _historical_fd_batch_from_model_actions(
    policy: Any,
    front: torch.Tensor,
    wrist: torch.Tensor,
    prompt: str,
    model_actions: torch.Tensor,
) -> dict[str, Any]:
    """Apply the historical FD batch recipe to already-converted 10D actions."""

    from cosmos_framework.data.generator.action.action_processing import (
        pad_action_to_max_dim,
    )
    from cosmos_framework.data.generator.action.transforms import (
        build_sequence_plan_from_mode,
    )
    from dreamrl_cosmos3.edge_spatial_sft.forward_dynamics_server_compat import (
        _forward_dynamics_prompt,
    )
    from dreamrl_cosmos3.policy import _format_plain_prompt

    batch = policy._build_batch(
        front.unsqueeze(0).contiguous(),
        wrist.unsqueeze(0).contiguous(),
        [prompt],
    )
    padded_action = pad_action_to_max_dim(model_actions, 64)
    fd_prompt = _format_plain_prompt(
        _forward_dynamics_prompt(prompt),
        video_length=FD_ACTION_SHAPE[0] + 1,
        fps=20,
        height=IMAGE_HEIGHT,
        width=FD_CONDITION_SHAPE[-1],
    )
    batch.update(
        {
            "action": [[padded_action]],
            "mode": ["forward_dynamics"],
            "ai_caption": [fd_prompt],
            "prompt": [fd_prompt],
            "sequence_plan": [
                build_sequence_plan_from_mode(
                    mode="forward_dynamics",
                    video_length=FD_ACTION_SHAPE[0] + 1,
                    action_length=FD_ACTION_SHAPE[0],
                    has_text=True,
                )
            ],
        }
    )
    return batch


class _HistoricalSingletonFDService:
    """Minimal request adapter around the exact historical singleton policy."""

    def __init__(
        self,
        policy: nn.Module,
        config: FrozenFDRuntimeConfig,
        *,
        load_receipt: Mapping[str, Any],
        processor_receipt: Mapping[str, Any],
        vae_identity: Mapping[str, Any],
    ) -> None:
        self._policy = policy
        self.model = policy.model
        self.cfg = SimpleNamespace(
            action_chunk_size=FD_ACTION_SHAPE[0],
            action_normalization=SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL,
            action_stats_path=None,
            fps=config.fps,
            guidance=config.guidance,
            max_action_dim=64,
            num_steps=config.num_steps,
            raw_action_dim=FD_ACTION_SHAPE[1],
            seed=config.seed,
        )
        self.action_mean = None
        self.action_std = None
        self.action_min = None
        self.action_range = None
        self.action_normalization = None
        self._dreamrl_effective_action_normalization = None
        self._dreamrl_fd_vae_identity = dict(vae_identity)
        self._dreamrl_historical_singleton_load = {
            **dict(load_receipt),
            "processor": dict(processor_receipt),
            "status": "passed",
        }

    def predict_policy(self, req: dict[str, Any]) -> dict[str, Any]:
        return self._predict(req, tensor_transport=False)

    def predict_tensor(self, req: dict[str, Any]) -> dict[str, Any]:
        """Use lossless CPU uint8 tensors for the in-process image transport."""
        return self._predict(req, tensor_transport=True)

    def _predict(
        self, req: dict[str, Any], *, tensor_transport: bool
    ) -> dict[str, Any]:
        if req.get("mode") != "forward_dynamics":
            raise ValueError("historical Task2 FD service only accepts forward_dynamics")
        request_id = req.get("request_id")
        fd_request_id = req.get("fd_request_id")
        if (
            type(request_id) is not int
            or request_id <= 0
            or type(fd_request_id) is not int
            or fd_request_id <= 0
        ):
            raise ValueError("Task2 FD request identities must be positive integers")
        prompt = req.get("prompt")
        if prompt not in HISTORICAL_EXACT50_PREFIX_PROMPTS:
            raise ValueError("historical exact50 FD prompt identity changed")
        condition = (
            validate_fd_condition(req.get("image")).detach().to("cpu").contiguous()
            if tensor_transport
            else _decode_video_frame(req.get("image"), 0)
        )
        condition_hwc = condition.permute(1, 2, 0).contiguous()
        front = condition_hwc[:, :IMAGE_HEIGHT]
        wrist = condition_hwc[:, IMAGE_HEIGHT:]
        if tuple(front.shape) != (IMAGE_HEIGHT, IMAGE_HEIGHT, 3) or tuple(
            wrist.shape
        ) != tuple(front.shape):
            raise RuntimeError("Task2 historical FD camera split changed")
        model_actions = torch.as_tensor(req.get("action"), dtype=torch.float32)
        if (
            tuple(model_actions.shape) != FD_ACTION_SHAPE
            or not bool(torch.isfinite(model_actions).all())
        ):
            raise ValueError(
                f"Task2 historical FD action must be finite {FD_ACTION_SHAPE}"
            )
        batch = _historical_fd_batch_from_model_actions(
            self._policy,
            front,
            wrist,
            prompt,
            model_actions.contiguous(),
        )
        samples = self.model.generate_samples_from_batch(
            batch,
            sampler=self.model.sampler,
            guidance=self.cfg.guidance,
            seed=[self.cfg.seed],
            num_steps=self.cfg.num_steps,
            has_negative_prompt=False,
        )
        prediction = self.model.decode(samples["vision"][0]).squeeze(0)
        from cosmos_framework.data.generator.action.transforms import (
            remove_reflection_padding,
        )
        from dreamrl_cosmos3.joint_policy_fd_eval.model import _decoded_uint8

        prediction = remove_reflection_padding(prediction, batch["image_size"])
        video = _decoded_uint8(prediction)
        if tensor_transport:
            tensor = torch.from_numpy(video).permute(3, 0, 1, 2).contiguous()
            validate_fd_video(tensor)
            return {
                "fd_request_id": fd_request_id,
                "mode": "forward_dynamics",
                "request_id": request_id,
                "video": tensor,
            }
        encoded = []
        for frame in video:
            image = Image.fromarray(frame, mode="RGB")
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            encoded.append(base64.b64encode(stream.getvalue()).decode("ascii"))
        if len(encoded) != FD_VIDEO_FRAMES:
            raise RuntimeError("Task2 historical FD returned the wrong frame count")
        return {
            "fd_request_id": fd_request_id,
            "mode": "forward_dynamics",
            "request_id": request_id,
            "video": encoded,
        }


def _construct_service(
    config: FrozenFDRuntimeConfig,
    *,
    edge_processor_identity: Mapping[str, Any],
) -> Any:
    cuda_topology = _singleton_cuda_topology()
    credential_receipt = _credential_environment_receipt(config.credential_path)
    vae_identity, processor_receipt = _historical_asset_receipt(
        edge_processor_identity
    )
    checkpoint_path = f"{config.checkpoint_uri.rstrip('/')}/model"
    with _historical_singleton_loader_environment() as worker_environment:
        from dreamrl_cosmos3.joint_policy_fd_eval.model import load_edge

        policy = load_edge(
            checkpoint_path,
            prompt=HISTORICAL_EXACT50_PREFIX_PROMPTS[0],
        )
    _assert_default_process_group_uninitialized("loaded runtime")
    model_receipt = _validate_historical_singleton_policy(policy)
    service = _HistoricalSingletonFDService(
        policy,
        config,
        load_receipt={
            "checkpoint_path": checkpoint_path,
            "checkpoint_manifest_sha256": config.checkpoint_manifest_sha256,
            "compile_config": model_receipt["compile_config"],
            "credential": credential_receipt,
            "cuda_topology": cuda_topology,
            "default_process_group_initialized": False,
            "experiment": "action_policy_libero_edge",
            "load_ema_to_reg": False,
            "load_training_state": False,
            "loader": "dreamrl_cosmos3.joint_policy_fd_eval.model.load_edge",
            "loader_prompt": HISTORICAL_EXACT50_PREFIX_PROMPTS[0],
            "mode": "historical_singleton_non_dtensor",
            "model": model_receipt,
            "use_cache_checkpoint": False,
            "weight_source": "regular_model_only",
            "worker_distributed_environment_hidden_during_load": worker_environment,
        },
        processor_receipt=processor_receipt,
        vae_identity=vae_identity,
    )
    _install_task2_euler4_sampler(service.model)
    service._dreamrl_fd_solver_identity = euler4_solver_identity()
    service._dreamrl_edge_dtensor_initialization = {
        "backend": "none",
        "default_process_group_initialized": False,
        "ema_network": "absent",
        "mode": "historical_singleton_non_dtensor",
        "networks": {
            "net": {
                "distributed_tensor_count": 0,
                "state": "full_local_singleton",
            }
        },
        "status": "passed",
        "world_size": 1,
    }
    service._dreamrl_edge_vision_state = _materialize_lazy_edge_vision_state(service)
    freeze_module(service.model)
    _assert_no_optimizer(service)
    _assert_no_optimizer(policy)
    _assert_effective_action_normalization_none(service)
    log.info(
        "Task2 FD historical singleton identity: %s",
        json.dumps(service._dreamrl_historical_singleton_load, sort_keys=True),
    )
    log.info(
        "Task2 FD solver identity: %s",
        json.dumps(service._dreamrl_fd_solver_identity, sort_keys=True),
    )
    return service


def _install_task2_euler4_sampler(model: Any) -> None:
    """Replace the construction-only sampler without retaining its module slot."""

    if not hasattr(model, "sampler"):
        raise RuntimeError("FD model omitted its construction-only sampler")
    delattr(model, "sampler")
    model.sampler = make_task2_euler4_sampler()
    assert_task2_euler4_sampler(model.sampler)
    modules = getattr(model, "_modules", None)
    if isinstance(modules, dict) and "sampler" in modules:
        raise RuntimeError("historical Euler4 was registered as a model submodule")


def _register_fd_experiment(config: FrozenFDRuntimeConfig) -> None:
    module = importlib.import_module("dreamrl_cosmos3.edge_spatial_sft.experiment")
    module_file = Path(str(module.__file__)).resolve()
    if not _path_is_within(module_file, config.cosmos_source_path):
        raise RuntimeError(
            "registered Task2 FD experiment from the wrong Cosmos source: "
            f"{module_file}"
        )


def _install_runtime_compat(action_server: ModuleType) -> None:
    """Install the inference-only Edge patches after the selected framework loads."""

    from dreamrl_cosmos3.edge_spatial_sft.forward_dynamics_server_compat import (
        install_forward_dynamics_endpoint,
    )
    from dreamrl_cosmos3.edge_spatial_sft.runtime_guards import (
        install_frozen_fd_dtensor_init_guard,
    )
    from dreamrl_cosmos3.spatial_sft.action_policy_server_compat import (
        install_action_server_guardrails_disabled,
        install_eval_export_admission,
    )

    install_frozen_fd_dtensor_init_guard()
    install_eval_export_admission()
    install_action_server_guardrails_disabled(action_server)
    install_forward_dynamics_endpoint(action_server)


def create_frozen_fd_runtime(
    *,
    cfg: Any,
    config_file: str | Path | None = None,
    output_dir: str | Path | None = None,
    credential_path: str | Path | None = None,
    checkpoint_cache_dir: str | Path | None = None,
    experiment: str | None = None,
    expected_cosmos_commit: str | None = None,
    expected_cosmos_tree_sha256: str | None = None,
    expected_framework_tree_sha256: str | None = None,
    sampler: str = "euler4",
    seed: int = 42,
    guidance: float = 1.0,
    num_steps: int = 4,
    fps: int = 20,
    transport: str = "png",
    minimum_free_cuda_bytes: int = 0,
    _action_server_module: ModuleType | None = None,
) -> FrozenForwardDynamicsRuntime:
    """Load and freeze a historical singleton Joint-step10000 FD instance.

    RLinf calls this function as ``factory(cfg=fd_section, **factory_kwargs)``.
    The training YAML used to load the DCP is required through ``config_file``,
    ``fd.config_file``, or ``TASK2_FD_CONFIG_FILE``.  The S3 credential file is
    similarly required; no optimizer, scheduler, or joint-SFT trainer state is
    constructed or restored.
    """

    from dreamrl_cosmos3.edge_spatial_sft.processor import (
        require_bundle_local_edge_processor,
    )

    edge_processor_identity = require_bundle_local_edge_processor()

    config = FrozenFDRuntimeConfig.resolve(
        cfg=cfg,
        config_file=config_file,
        output_dir=output_dir,
        credential_path=credential_path,
        checkpoint_cache_dir=checkpoint_cache_dir,
        experiment=experiment,
        expected_cosmos_commit=expected_cosmos_commit,
        expected_cosmos_tree_sha256=expected_cosmos_tree_sha256,
        expected_framework_tree_sha256=expected_framework_tree_sha256,
        sampler=sampler,
        seed=seed,
        guidance=guidance,
        num_steps=num_steps,
        fps=fps,
    )
    if _action_server_module is not None:
        raise ValueError(
            "Task2 historical singleton FD forbids ActionModelService injection"
        )
    _prepare_fd_runtime_imports(
        config.cosmos_source_path,
        config.framework_path,
    )
    service = _construct_service(
        config,
        edge_processor_identity=edge_processor_identity,
    )
    return FrozenForwardDynamicsRuntime(
        service,
        config,
        edge_processor_identity=edge_processor_identity,
        transport=transport,
        minimum_free_cuda_bytes=minimum_free_cuda_bytes,
    )


__all__ = [
    "FD_EXPERIMENT",
    "FD_FRAMEWORK_COMMIT",
    "FrozenFDRuntimeConfig",
    "FrozenForwardDynamicsRuntime",
    "FD10000_DCP_MANIFEST_SHA256",
    "FD10000_DCP_URI",
    "FD10000_RESOLVED_CONFIG_SHA256",
    "FD_VAE_SHA256",
    "FD_VAE_SIZE",
    "SERVER_ACTION_NORMALIZATION_TRANSPORT_SENTINEL",
    "SERVER_SAMPLER_TRANSPORT_SENTINEL",
    "SOURCE_ATTESTATION_FILENAME",
    "SOURCE_ATTESTATION_KIND",
    "SOURCE_ATTESTATION_SCHEMA_VERSION",
    "create_frozen_fd_runtime",
]
