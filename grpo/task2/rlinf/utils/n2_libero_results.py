# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Canonical cell records and result files for formal N2 LIBERO evaluation."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

N2_LIBERO_SPATIAL_PARITY_PROTOCOL = "n2-libero-spatial-parity-v1"

LIBERO_SPATIAL_TASKS = (
    "libero_sim/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
)


@dataclass(frozen=True)
class LiberoEpisodeRecord:
    task_name: str
    libero_init_state_id: int
    score: bool
    libero_env_crash: bool
    first_success_step: int | None


@dataclass(frozen=True)
class ResultPublication:
    committed: bool
    hashes: dict[str, str]
    durability_warning: str | None = None


class CommittedResultCorruptionError(RuntimeError):
    """The result tree is live but failed post-commit validation."""


def canonical_libero_task_name(task_description: str) -> str:
    if task_description.startswith("libero_sim/"):
        return task_description
    return f"libero_sim/{task_description.strip().replace(' ', '_')}"


def _config_get(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def n2_libero_spatial_expected_tasks(cfg: Any) -> tuple[str, ...]:
    """Return the exact result task set for a formal full or subset run."""
    task_ids = _config_get(cfg, "canonical_eval_task_ids")
    task_names = _config_get(cfg, "canonical_eval_tasks")
    if task_ids is None and task_names is None:
        return LIBERO_SPATIAL_TASKS
    if task_ids is None or task_names is None:
        raise ValueError(
            "canonical_eval_task_ids and canonical_eval_tasks must be set together"
        )

    task_ids = tuple(task_ids)
    task_names = tuple(task_names)
    if not task_ids or len(task_ids) != len(task_names):
        raise ValueError(
            "canonical eval task IDs and names must be nonempty and aligned"
        )
    if any(
        type(task_id) is not int or task_id not in range(10) for task_id in task_ids
    ):
        raise ValueError("canonical eval task IDs must be unique integers in [0, 9]")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("canonical eval task IDs must be unique integers in [0, 9]")
    if any(
        type(task) is not str or task not in LIBERO_SPATIAL_TASKS for task in task_names
    ):
        raise ValueError("canonical eval tasks must be known LIBERO Spatial task names")
    if len(set(task_names)) != len(task_names):
        raise ValueError("canonical eval tasks must be unique")
    return task_names


def is_n2_libero_spatial_parity_config(cfg: Any) -> bool:
    """Return whether cfg explicitly selects the exact formal environment matrix."""
    if _config_get(cfg, "protocol") != N2_LIBERO_SPATIAL_PARITY_PROTOCOL:
        return False
    expected = {
        "env_type": "libero",
        "task_suite_name": "libero_spatial",
        "is_eval": True,
        "group_size": 1,
        "specific_reset_id": None,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "reset_warmup_steps": 5,
        "reset_gripper_open": False,
        "max_episode_steps": 240,
    }
    mismatches: dict[str, Any] = {
        key: _config_get(cfg, key)
        for key, value in expected.items()
        if _config_get(cfg, key) != value
    }
    if _config_get(cfg, "is_eval") is not True:
        mismatches["is_eval"] = _config_get(cfg, "is_eval")
    group_size = _config_get(cfg, "group_size")
    if type(group_size) is not int or group_size != 1:
        mismatches["group_size"] = group_size
    if mismatches:
        raise ValueError(f"formal N2 LIBERO protocol config mismatch: {mismatches}")
    task_filter = _config_get(cfg, "task_id_filter")
    if task_filter is not None:
        raise ValueError("formal N2 LIBERO protocol forbids task_id_filter")
    n2_libero_spatial_expected_tasks(cfg)
    return True


def _write_payload_file(path: Path, payload: dict[str, list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_result_tree(
    root: Path, payloads: dict[str, dict[str, list[Any]]]
) -> dict[str, str]:
    hashes = {}
    for task, expected_payload in payloads.items():
        path = root / task / "raw_result.json"
        if json.loads(path.read_text(encoding="utf-8")) != expected_payload:
            raise ValueError(f"staged LIBERO result failed validation: {task}")
        hashes[task] = hashlib.sha256(path.read_bytes()).hexdigest()
    if set(hashes) != set(payloads):
        raise ValueError("staged LIBERO result hashes are incomplete")
    return hashes


def _fsync_result_tree(root: Path) -> None:
    for directory in sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        _fsync_directory(directory)
    _fsync_directory(root)


def _renameat2_noreplace(staging: Path, destination: Path) -> None:
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(staging),
        -100,
        os.fsencode(destination),
        1,
    )
    if result != 0:
        error_number = ctypes.get_errno()
        if error_number == errno.EEXIST:
            raise FileExistsError(f"result destination already exists: {destination}")
        raise OSError(error_number, os.strerror(error_number), destination)


def _publish_staging_tree(staging: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"result destination already exists: {destination}")
    try:
        _renameat2_noreplace(staging, destination)
        return
    except OSError as error:
        unsupported = {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}
        if error.errno not in unsupported:
            raise

    if destination.exists():
        raise FileExistsError(f"result destination already exists: {destination}")
    try:
        os.rename(staging, destination)
    except OSError as error:
        if error.errno in {errno.EEXIST, errno.ENOTEMPTY}:
            raise FileExistsError(
                f"result destination already exists: {destination}"
            ) from error
        raise


def _fsync_parent_after_publish(destination: Path) -> None:
    _fsync_directory(destination.parent)


def write_raw_results(
    records: Iterable[LiberoEpisodeRecord],
    output_root: str | Path,
    *,
    expected_tasks: Sequence[str] = LIBERO_SPATIAL_TASKS,
    expected_init_state_ids: Iterable[int] = range(50),
) -> ResultPublication:
    """Validate and atomically write one exact flat result file per task."""
    tasks = tuple(expected_tasks)
    init_state_ids = tuple(expected_init_state_ids)
    if len(set(tasks)) != len(tasks):
        raise ValueError("expected tasks must be unique")
    if len(set(init_state_ids)) != len(init_state_ids):
        raise ValueError("expected init-state IDs must be unique")

    by_key: dict[tuple[str, int], LiberoEpisodeRecord] = {}
    for record in records:
        key = (record.task_name, record.libero_init_state_id)
        if key in by_key:
            raise ValueError(f"duplicate LIBERO result cell: {key}")
        by_key[key] = record

    expected_keys = {(task, init_id) for task in tasks for init_id in init_state_ids}
    observed_keys = set(by_key)
    missing = expected_keys - observed_keys
    extra = observed_keys - expected_keys
    if missing:
        raise ValueError(f"missing LIBERO result cells: {sorted(missing)[:3]}")
    if extra:
        raise ValueError(f"extra LIBERO result cells: {sorted(extra)[:3]}")

    for key, record in by_key.items():
        if type(record.score) is not bool:
            raise TypeError(f"score must be a strict bool for {key}")
        if type(record.libero_env_crash) is not bool:
            raise TypeError(f"crash flag must be a strict bool for {key}")
        if record.libero_env_crash:
            raise ValueError(f"formal LIBERO result cell crashed: {key}")
        step = record.first_success_step
        if record.score:
            if type(step) is not int or not 1 <= step <= 240:
                raise ValueError(f"successful LIBERO cell needs step in 1..240: {key}")
        elif step is not None:
            raise ValueError(f"unsuccessful LIBERO cell needs null success step: {key}")

    payloads = {}
    for task in tasks:
        ordered = [by_key[(task, init_id)] for init_id in init_state_ids]
        payloads[task] = {
            "scores": [record.score for record in ordered],
            "libero_init_state_id": [record.libero_init_state_id for record in ordered],
            "libero_env_crash": [record.libero_env_crash for record in ordered],
            "first_success_step": [record.first_success_step for record in ordered],
        }

    root = Path(output_root)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        raise FileExistsError(f"result destination already exists: {root}")
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.staging.", dir=root.parent))
    try:
        for task in tasks:
            _write_payload_file(staging / task / "raw_result.json", payloads[task])
        hashes = _validate_result_tree(staging, payloads)
        _fsync_result_tree(staging)
        _publish_staging_tree(staging, root)
        try:
            _fsync_parent_after_publish(root)
        except OSError as error:
            try:
                live_hashes = _validate_result_tree(root, payloads)
                if live_hashes != hashes:
                    raise ValueError("live result hashes changed after commit")
            except BaseException as validation_error:
                raise CommittedResultCorruptionError(
                    f"committed result tree is corrupt after durability failure: "
                    f"{validation_error}"
                ) from validation_error
            return ResultPublication(
                committed=True,
                hashes=hashes,
                durability_warning=str(error),
            )
        return ResultPublication(committed=True, hashes=hashes)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
