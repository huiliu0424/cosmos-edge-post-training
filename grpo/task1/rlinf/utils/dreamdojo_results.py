# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Exact, atomic result publication for Panda DreamDojo evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Iterable


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_record(record: dict[str, Any]) -> None:
    required = {
        "episode_index",
        "task_id",
        "init_state_id",
        "reference_success",
        "predicted_success",
        "return",
        "episode_len",
        "first_fire_end_exclusive",
        "first_fire_score",
        "evaluation_padding",
        "world_model_checkpoint",
        "reward_model_checkpoint_sha256",
    }
    if set(record) != required:
        raise ValueError(f"DreamDojo result fields mismatch: {set(record) ^ required}")
    if type(record["predicted_success"]) is not bool:
        raise ValueError("predicted_success must be bool")
    if type(record["evaluation_padding"]) is not bool:
        raise ValueError("evaluation_padding must be bool")
    if not 1 <= int(record["episode_len"]) <= 239:
        raise ValueError("episode_len must be in [1, 239]")
    fired = record["first_fire_end_exclusive"] is not None
    if fired != record["predicted_success"]:
        raise ValueError("first-fire metadata disagrees with predicted_success")
    digest = str(record["reward_model_checkpoint_sha256"])
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("reward-model checkpoint identity must be lowercase SHA-256")


def write_dreamdojo_results(
    records: Iterable[dict[str, Any]],
    output_root: str | Path,
    *,
    episode_start: int,
    episode_end: int,
    expected_total_records: int,
) -> dict[str, Any]:
    """Validate one evaluation matrix and publish it without overwriting."""
    records = [dict(record) for record in records]
    if len(records) != expected_total_records:
        raise ValueError(
            f"expected {expected_total_records} evaluation records, got {len(records)}"
        )
    for record in records:
        _validate_record(record)

    exact = [record for record in records if not record["evaluation_padding"]]
    padding = [record for record in records if record["evaluation_padding"]]
    expected_episode_ids = list(range(episode_start, episode_end))
    if sorted(int(record["episode_index"]) for record in exact) != expected_episode_ids:
        raise ValueError("non-padding records do not cover the exact episode range")
    task_init_pairs = {
        (int(record["task_id"]), int(record["init_state_id"])) for record in exact
    }
    if len(task_init_pairs) != len(exact):
        raise ValueError("non-padding task/init-state identities are not unique")

    wm_checkpoints = {str(record["world_model_checkpoint"]) for record in records}
    rm_checkpoints = {
        str(record["reward_model_checkpoint_sha256"]) for record in records
    }
    if len(wm_checkpoints) != 1 or len(rm_checkpoints) != 1:
        raise ValueError("evaluation mixed checkpoint identities")

    exact.sort(key=lambda record: int(record["episode_index"]))
    padding.sort(
        key=lambda record: (
            int(record["episode_index"]),
            int(record["task_id"]),
            int(record["init_state_id"]),
        )
    )
    successes = sum(bool(record["predicted_success"]) for record in exact)
    per_task = {}
    for task_id in sorted({int(record["task_id"]) for record in exact}):
        task_records = [record for record in exact if int(record["task_id"]) == task_id]
        task_successes = sum(
            bool(record["predicted_success"]) for record in task_records
        )
        per_task[str(task_id)] = {
            "episodes": len(task_records),
            "predicted_successes": task_successes,
            "predicted_success_rate": task_successes / len(task_records),
        }
    metrics = {
        "episode_start": episode_start,
        "episode_end": episode_end,
        "episodes": len(exact),
        "padding_records": len(padding),
        "predicted_successes": successes,
        "predicted_success_rate": successes / len(exact),
        "world_model_checkpoint": next(iter(wm_checkpoints)),
        "reward_model_checkpoint_sha256": next(iter(rm_checkpoints)),
        "per_task": per_task,
    }

    destination = Path(output_root)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent)
    )
    try:
        payloads = {
            "episodes.jsonl": b"".join(_json_bytes(record) for record in exact),
            "padding_episodes.jsonl": b"".join(
                _json_bytes(record) for record in padding
            ),
            "metrics.json": _json_bytes(metrics),
        }
        for name, payload in payloads.items():
            path = staging / name
            with path.open("xb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
        hashes = {name: _sha256(staging / name) for name in payloads}
        complete = {
            "contract": "panda-dreamdojo-rm-v1",
            "files": hashes,
            "episodes": len(exact),
            "padding_records": len(padding),
        }
        with (staging / "COMPLETE.json").open("xb") as stream:
            stream.write(_json_bytes(complete))
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(staging, destination)
        return {"metrics": metrics, "files": hashes}
    finally:
        if staging.exists():
            shutil.rmtree(staging)
