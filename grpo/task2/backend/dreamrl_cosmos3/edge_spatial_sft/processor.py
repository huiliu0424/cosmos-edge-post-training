# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Small, immutable Cosmos3-Edge processor snapshot loader."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .contracts import EDGE_HF_REPOSITORY, EDGE_HF_REVISION, PROCESSOR_ROOT


PROCESSOR_ROOT_ENV = "COSMOS3_EDGE_PROCESSOR_ROOT"
PROCESSOR_MANIFEST_SHA256_ENV = "COSMOS3_EDGE_PROCESSOR_MANIFEST_SHA256"
PROCESSOR_MANIFEST_NAME = "processor_manifest.json"
PROCESSOR_FILES = (
    "chat_template.jinja",
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _bundle_local_processor_root() -> Path | None:
    raw_root = os.environ.get(PROCESSOR_ROOT_ENV)
    expected_manifest_sha256 = os.environ.get(PROCESSOR_MANIFEST_SHA256_ENV)
    if raw_root is None and expected_manifest_sha256 is None:
        return None
    if not raw_root or not expected_manifest_sha256:
        raise RuntimeError(
            "bundle-local Edge processor root and manifest SHA256 must be set together"
        )
    if len(expected_manifest_sha256) != 64 or any(
        character not in "0123456789abcdef"
        for character in expected_manifest_sha256
    ):
        raise RuntimeError("bundle-local Edge processor manifest SHA256 is invalid")

    requested = Path(raw_root)
    if not requested.is_absolute():
        raise RuntimeError("bundle-local Edge processor root must be absolute")
    root = requested.resolve(strict=True)
    if requested != root or requested.is_symlink() or not root.is_dir():
        raise RuntimeError(
            "bundle-local Edge processor root must be one physical directory"
        )

    manifest_path = root / PROCESSOR_MANIFEST_NAME
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise RuntimeError("bundle-local Edge processor manifest is missing")
    if _sha256(manifest_path) != expected_manifest_sha256:
        raise RuntimeError("bundle-local Edge processor manifest SHA256 changed")
    try:
        manifest: Any = json.loads(manifest_path.read_bytes())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            "bundle-local Edge processor manifest is unreadable"
        ) from error
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != "cosmos3_edge_processor_snapshot"
        or manifest.get("format_version") != 1
        or manifest.get("repository") != EDGE_HF_REPOSITORY
        or manifest.get("revision") != EDGE_HF_REVISION
    ):
        raise RuntimeError("bundle-local Edge processor identity changed")
    rows = manifest.get("files")
    if not isinstance(rows, list):
        raise RuntimeError("bundle-local Edge processor inventory is invalid")
    inventory = {
        row.get("path"): row
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("path"), str)
    }
    if set(inventory) != set(PROCESSOR_FILES) or len(inventory) != len(rows):
        raise RuntimeError("bundle-local Edge processor inventory changed")
    observed_names = {
        path.name for path in root.iterdir() if path.is_file()
    }
    if observed_names != {*PROCESSOR_FILES, PROCESSOR_MANIFEST_NAME}:
        raise RuntimeError("bundle-local Edge processor directory inventory changed")
    for relative in PROCESSOR_FILES:
        path = root / relative
        row = inventory[relative]
        if path.is_symlink() or not path.is_file():
            raise RuntimeError(
                f"bundle-local Edge processor file is missing: {relative}"
            )
        if (
            row.get("size_bytes") != path.stat().st_size
            or row.get("sha256") != _sha256(path)
        ):
            raise RuntimeError(
                f"bundle-local Edge processor file identity changed: {relative}"
            )
    return root


def require_bundle_local_edge_processor() -> dict[str, Any]:
    """Require and attest the sealed processor used by Task1 FD workers."""

    root = _bundle_local_processor_root()
    if root is None:
        raise RuntimeError(
            "Task1 frozen FD requires the bundle-local Edge processor; "
            f"set ${PROCESSOR_ROOT_ENV} and "
            f"${PROCESSOR_MANIFEST_SHA256_ENV}"
        )
    return {
        "bundle_manifest_sha256": os.environ[PROCESSOR_MANIFEST_SHA256_ENV],
        "network_access": False,
        "repository": EDGE_HF_REPOSITORY,
        "revision": EDGE_HF_REVISION,
        "root": str(root),
        "source": "bundle_local_sealed_snapshot",
    }


def build_pinned_edge_processor(
    *,
    repository: str = EDGE_HF_REPOSITORY,
    revision: str = EDGE_HF_REVISION,
):
    """Load the sealed local processor, or retain the legacy pinned-HF fallback."""

    if repository != EDGE_HF_REPOSITORY or revision != EDGE_HF_REVISION:
        raise ValueError("Cosmos3-Edge processor repository/revision is immutable")
    from cosmos_framework.data.generator.processors import build_processor

    root = _bundle_local_processor_root()
    if root is None:
        from cosmos_framework.utils.checkpoint_db import CheckpointDirHf

        root = Path(
            CheckpointDirHf(
                repository=repository,
                revision=revision,
                include=PROCESSOR_FILES,
            ).download()
        ).resolve(strict=True)
    missing = [relative for relative in PROCESSOR_FILES if not (root / relative).is_file()]
    if missing:
        raise RuntimeError(f"pinned Edge processor snapshot is incomplete: {missing}")
    return build_processor(str(root))


__all__ = [
    "PROCESSOR_FILES",
    "PROCESSOR_MANIFEST_NAME",
    "PROCESSOR_MANIFEST_SHA256_ENV",
    "PROCESSOR_ROOT_ENV",
    "build_pinned_edge_processor",
    "require_bundle_local_edge_processor",
]
