# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Strict identity checks for DreamDojo single-file inference weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_SINGLE_FILE_NAME = "full_weights.safetensors"
_SINGLE_FILE_METADATA_FIELDS = {
    "floating_dtype",
    "format",
    "source_checkpoint_uri",
    "step",
    "weight_source",
}


def single_file_checkpoint_contract(
    path: str | Path,
) -> dict[str, Any] | None:
    """Read the strict DreamDojo eval-weight identity from one local file."""

    candidate = Path(path)
    if candidate.name != _SINGLE_FILE_NAME:
        if candidate.suffix == ".safetensors":
            raise ValueError(
                f"DreamDojo single-file checkpoint must be named {_SINGLE_FILE_NAME}"
            )
        return None
    if not candidate.is_absolute() or candidate.is_symlink() or not candidate.is_file():
        raise ValueError(
            "DreamDojo single-file checkpoint must be an absolute regular "
            f"non-symlink file: {candidate}"
        )

    from safetensors import safe_open

    with safe_open(candidate, framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
    if set(metadata) != _SINGLE_FILE_METADATA_FIELDS:
        raise ValueError("DreamDojo single-file checkpoint metadata fields differ")
    if (
        metadata["format"] != "dreamdojo-eval-weights-v1"
        or metadata["weight_source"] != "ema"
        or metadata["floating_dtype"] != "bfloat16"
    ):
        raise ValueError("DreamDojo single-file checkpoint metadata is unsupported")

    raw_step = metadata["step"]
    if not raw_step.isdigit() or str(int(raw_step)) != raw_step:
        raise ValueError("DreamDojo single-file checkpoint step is invalid")
    step = int(raw_step)
    source_checkpoint_uri = metadata["source_checkpoint_uri"]
    parsed = urlsplit(source_checkpoint_uri)
    expected_suffix = f"/checkpoints/iter_{step:09d}"
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not parsed.path.endswith(expected_suffix)
        or parsed.path != parsed.path.rstrip("/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            "DreamDojo single-file source checkpoint URI does not match its step"
        )
    return {
        "file_format": "safetensors",
        "source_checkpoint_uri": source_checkpoint_uri,
        "step": step,
    }
