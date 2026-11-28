"""Task-2 exact-eval sealing for the immutable 61b/e2 GRPO runtime.

This module changes only the formal evaluation I/O boundary. It contains no
rollout, log-probability, advantage, loss, actor, or optimizer implementation.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from rlinf.utils.cosmos3_libero_results import (
    _get,
    _read_canonical_json,
    _valid_eval_weights_receipt,
    _valid_live_eval_sync_receipt,
    _validate_cosmos3_result_policy_identity,
    _validate_cosmos3_result_provenance,
    _write_exclusive_json,
    validate_cosmos3_live_eval_sync_receipt,
)


COSMOS3_LIBERO_SPATIAL_TASK2_DETERMINISTIC_FLOW4_PROTOCOL = (
    "cosmos3-libero-spatial-task1-deterministic-flow4-json-quantile-rot-"
    "parallel32-osmesa-v1"
)
COSMOS3_LIBERO_SPATIAL_TASK2_NAME = (
    "libero_sim/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate"
)
_RESULT_FORMAT = "cosmos3_libero_single_task_result"
_COMPLETE_FORMAT = "cosmos3_libero_single_task_result_complete"


def is_cosmos3_libero_spatial_task2_eval_config(cfg: Any) -> bool:
    """Validate the deterministic-flow4 exact-50 Spatial Task 2 matrix."""

    if _get(cfg, "protocol") != (
        COSMOS3_LIBERO_SPATIAL_TASK2_DETERMINISTIC_FLOW4_PROTOCOL
    ):
        return False
    required = {
        "env_type": "libero",
        "task_suite_name": "libero_spatial",
        "is_eval": True,
        "group_size": 1,
        "total_num_envs": 32,
        "rollout_epoch": 2,
        "auto_reset": True,
        "ignore_terminations": False,
        "specific_reset_id": None,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "eval_reset_state_distribution": "contiguous",
        "reset_gripper_open": True,
        "seed": 42,
        "fixed_seed_across_workers": True,
        "reset_warmup_steps": 5,
        "max_episode_steps": 240,
        "max_steps_per_rollout_epoch": 240,
        "serialize_subproc_env": False,
        "serialize_renderer_reconfiguration": True,
    }
    mismatches = {
        key: _get(cfg, key)
        for key, expected in required.items()
        if _get(cfg, key) != expected
    }
    exact_lists = {
        "task_id_filter": (1,),
        "canonical_eval_task_ids": (1,),
        "canonical_eval_tasks": (COSMOS3_LIBERO_SPATIAL_TASK2_NAME,),
    }
    for key, expected in exact_lists.items():
        if tuple(_get(cfg, key, ())) != expected:
            mismatches[key] = _get(cfg, key)
    if mismatches:
        raise ValueError(
            f"formal Cosmos3 LIBERO Spatial Task 2 config mismatch: {mismatches}"
        )
    return True


def _exact50_raw_result(root: Path, expected_hash: str) -> tuple[Path, bytes, int]:
    if len(expected_hash) != 64:
        raise ValueError("Cosmos3 Task 2 result hash is invalid")
    raw_path = root / COSMOS3_LIBERO_SPATIAL_TASK2_NAME / "raw_result.json"
    if not raw_path.is_file() or raw_path.is_symlink():
        raise ValueError("Cosmos3 Task 2 raw result must be a regular file")
    raw_payload = raw_path.read_bytes()
    if hashlib.sha256(raw_payload).hexdigest() != expected_hash:
        raise ValueError("Cosmos3 Task 2 raw result hash changed after publication")
    try:
        result = json.loads(raw_payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Cosmos3 Task 2 raw result is not valid JSON") from error
    if (
        not isinstance(result, dict)
        or result.get("libero_init_state_id") != list(range(50))
        or len(result.get("scores", ())) != 50
        or any(type(score) is not bool for score in result["scores"])
        or result.get("libero_env_crash") != [False] * 50
    ):
        raise ValueError("Cosmos3 Task 2 raw result is not exact-50")
    return raw_path, raw_payload, sum(result["scores"])


def write_cosmos3_task2_result_completion(
    result_root: str | Path,
    *,
    raw_result_hashes: Mapping[str, str],
    protocol: str,
    global_step: int,
    model_path: str,
    eval_weights: Mapping[str, Any] | None,
    code_provenance: Mapping[str, Any],
    submission_id: str,
    workflow_id: str,
    live_eval_sync: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind one exact-50 Task 2 result to code and policy identities."""

    if protocol != COSMOS3_LIBERO_SPATIAL_TASK2_DETERMINISTIC_FLOW4_PROTOCOL:
        raise ValueError("unsupported Cosmos3 Task 2 result protocol")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("Cosmos3 result global step must be non-negative")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("Cosmos3 result model path is required")
    if not isinstance(submission_id, str) or not submission_id:
        raise ValueError("Cosmos3 result submission ID is required")
    if not isinstance(workflow_id, str) or not workflow_id:
        raise ValueError("Cosmos3 result workflow ID is required")
    _validate_cosmos3_result_provenance(
        code_provenance,
        submission_id=submission_id,
        workflow_id=workflow_id,
    )
    _validate_cosmos3_result_policy_identity(
        global_step=global_step,
        eval_weights=eval_weights,
        live_eval_sync=live_eval_sync,
    )
    if set(raw_result_hashes) != {COSMOS3_LIBERO_SPATIAL_TASK2_NAME}:
        raise ValueError("Cosmos3 Task 2 result hash inventory mismatch")

    root = Path(result_root).absolute()
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")
    raw_path, raw_payload, success_count = _exact50_raw_result(
        root, raw_result_hashes[COSMOS3_LIBERO_SPATIAL_TASK2_NAME]
    )
    manifest = {
        "code_provenance": dict(code_provenance),
        "evaluation": {
            "global_step": global_step,
            "init_state_ids": list(range(50)),
            "protocol": protocol,
            "task_id": 1,
            "task_name": COSMOS3_LIBERO_SPATIAL_TASK2_NAME,
            "topology": {
                "evaluators": 32,
                "n_vec_envs": 1,
                "spawn_workers_per_evaluator": 1,
            },
        },
        "format": _RESULT_FORMAT,
        "format_version": 2,
        "model": {
            "base_model_path": model_path,
            "eval_weights": None if eval_weights is None else dict(eval_weights),
            "live_eval_sync": (
                None if live_eval_sync is None else dict(live_eval_sync)
            ),
        },
        "result": {
            "episode_count": 50,
            "files": [
                {
                    "path": raw_path.relative_to(root).as_posix(),
                    "sha256": raw_result_hashes[
                        COSMOS3_LIBERO_SPATIAL_TASK2_NAME
                    ],
                    "size_bytes": len(raw_payload),
                }
            ],
            "success_count": success_count,
            "success_rate": success_count / 50,
        },
        "submission_id": submission_id,
        "workflow_id": workflow_id,
    }
    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    if manifest_path.exists() or complete_path.exists():
        raise FileExistsError("Cosmos3 result completion boundary already exists")
    _write_exclusive_json(manifest_path, manifest)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    _write_exclusive_json(
        complete_path,
        {
            "format": _COMPLETE_FORMAT,
            "format_version": 2,
            "global_step": global_step,
            "manifest_sha256": manifest_sha256,
            "status": "complete",
            "success_count": success_count,
        },
    )
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return manifest


def validate_cosmos3_task2_result_completion(
    result_root: str | Path,
    *,
    expected_protocol: str,
    expected_global_step: int,
    expected_model_path: str,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate one sealed deterministic-flow4 exact-50 Task 2 result."""

    if expected_protocol != COSMOS3_LIBERO_SPATIAL_TASK2_DETERMINISTIC_FLOW4_PROTOCOL:
        raise ValueError("unsupported expected Cosmos3 Task 2 protocol")
    if type(expected_global_step) is not int or expected_global_step < 0:
        raise ValueError("expected Cosmos3 result global step must be non-negative")
    if not isinstance(expected_model_path, str) or not expected_model_path:
        raise ValueError("expected Cosmos3 result model path is required")
    if expected_manifest_sha256 is not None and (
        not isinstance(expected_manifest_sha256, str)
        or len(expected_manifest_sha256) != 64
    ):
        raise ValueError("expected Cosmos3 result manifest SHA-256 is invalid")

    root = Path(result_root).absolute()
    if root != root.resolve(strict=True) or root.is_symlink() or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")
    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    manifest = _read_canonical_json(manifest_path, "Cosmos3 result manifest")
    complete = _read_canonical_json(
        complete_path, "Cosmos3 result completion marker"
    )
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if expected_manifest_sha256 is not None and (
        manifest_sha256 != expected_manifest_sha256
    ):
        raise ValueError("Cosmos3 result manifest SHA-256 mismatch")
    if set(manifest) != {
        "code_provenance",
        "evaluation",
        "format",
        "format_version",
        "model",
        "result",
        "submission_id",
        "workflow_id",
    }:
        raise ValueError("Cosmos3 result manifest schema mismatch")
    if manifest.get("format") != _RESULT_FORMAT or manifest.get("format_version") != 2:
        raise ValueError("Cosmos3 result manifest metadata mismatch")
    expected_complete = {
        "format": _COMPLETE_FORMAT,
        "format_version": 2,
        "global_step": expected_global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    if set(complete) != {*expected_complete, "success_count"} or any(
        complete.get(key) != value for key, value in expected_complete.items()
    ):
        raise ValueError("Cosmos3 result completion identity mismatch")
    expected_evaluation = {
        "global_step": expected_global_step,
        "init_state_ids": list(range(50)),
        "protocol": expected_protocol,
        "task_id": 1,
        "task_name": COSMOS3_LIBERO_SPATIAL_TASK2_NAME,
        "topology": {
            "evaluators": 32,
            "n_vec_envs": 1,
            "spawn_workers_per_evaluator": 1,
        },
    }
    if manifest.get("evaluation") != expected_evaluation:
        raise ValueError("Cosmos3 result evaluation identity mismatch")
    model = manifest.get("model")
    if (
        not isinstance(model, dict)
        or set(model) != {"base_model_path", "eval_weights", "live_eval_sync"}
        or model.get("base_model_path") != expected_model_path
    ):
        raise ValueError("Cosmos3 result model identity mismatch")
    eval_weights = model["eval_weights"]
    live_eval_sync = model["live_eval_sync"]
    if expected_global_step == 0:
        if eval_weights is not None or live_eval_sync is not None:
            raise ValueError("Cosmos3 step-0 result must use its base model identity")
    elif (eval_weights is None) == (live_eval_sync is None):
        raise ValueError("Cosmos3 result policy identity is ambiguous")
    elif eval_weights is not None:
        if not isinstance(eval_weights, dict) or not _valid_eval_weights_receipt(
            eval_weights, expected_global_step
        ):
            raise ValueError("Cosmos3 result eval-weights identity mismatch")
    else:
        if not isinstance(live_eval_sync, dict) or not _valid_live_eval_sync_receipt(
            live_eval_sync, expected_global_step
        ):
            raise ValueError("Cosmos3 result live-sync identity mismatch")
        observed = validate_cosmos3_live_eval_sync_receipt(
            live_eval_sync["receipt_path"],
            expected_global_step=expected_global_step,
            expected_actor_ranks=live_eval_sync["actor_ranks"],
            expected_rollout_ranks=live_eval_sync["rollout_ranks"],
        )
        if observed != live_eval_sync:
            raise ValueError("Cosmos3 result live-sync receipt changed")
    _validate_cosmos3_result_provenance(
        manifest.get("code_provenance"),
        submission_id=manifest.get("submission_id"),
        workflow_id=manifest.get("workflow_id"),
    )
    result = manifest.get("result")
    expected_path = (
        Path(COSMOS3_LIBERO_SPATIAL_TASK2_NAME) / "raw_result.json"
    ).as_posix()
    if (
        not isinstance(result, dict)
        or set(result) != {"episode_count", "files", "success_count", "success_rate"}
        or result.get("episode_count") != 50
        or not isinstance(result.get("files"), list)
        or len(result["files"]) != 1
    ):
        raise ValueError("Cosmos3 result summary schema mismatch")
    file_record = result["files"][0]
    if (
        not isinstance(file_record, dict)
        or set(file_record) != {"path", "sha256", "size_bytes"}
        or file_record.get("path") != expected_path
        or len(str(file_record.get("sha256", ""))) != 64
        or type(file_record.get("size_bytes")) is not int
        or file_record["size_bytes"] <= 0
    ):
        raise ValueError("Cosmos3 raw-result file identity is invalid")
    raw_path, raw_payload, success_count = _exact50_raw_result(
        root, file_record["sha256"]
    )
    if len(raw_payload) != file_record["size_bytes"] or raw_path.relative_to(
        root
    ).as_posix() != expected_path:
        raise ValueError("Cosmos3 raw-result file identity mismatch")
    if (
        type(result.get("success_count")) is not int
        or result["success_count"] != success_count
        or complete.get("success_count") != success_count
        or result.get("success_rate") != success_count / 50
    ):
        raise ValueError("Cosmos3 result success summary mismatch")
    return {
        "complete_path": str(complete_path),
        "global_step": expected_global_step,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "model_path": expected_model_path,
        "protocol": expected_protocol,
        "result_root": str(root),
        "submission_id": manifest["submission_id"],
        "success_count": success_count,
        "success_rate": success_count / 50,
        "workflow_id": manifest["workflow_id"],
    }
