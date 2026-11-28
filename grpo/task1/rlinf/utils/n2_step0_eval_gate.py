"""Fail-closed comparison of N2 step-0 results with a sealed PPO reference."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from rlinf.utils.checkpoint_storage import is_s3_checkpoint_uri
from rlinf.utils.n2_libero_results import LIBERO_SPATIAL_TASKS

_REFERENCE_REQUIRED_KEYS = {
    "episodes",
    "groot_commit",
    "run_id",
    "successes",
    "task_successes",
}
_FRESH_REFERENCE_KEYS = {
    "initial_state_dict_path",
    "initial_state_dict_sha256",
    "initial_state_dict_size",
    "fresh_global_step",
}
_REFERENCE_OPTIONAL_KEYS = {
    "checkpoint_path",
    "renderer_backend",
    *_FRESH_REFERENCE_KEYS,
}
_RECORD_REFERENCE_KEYS = {
    "canonical_eval_task_ids",
    "canonical_eval_tasks",
    "episodes",
    "mode",
    "protocol",
    "renderer_backend",
    "schema_version",
}
_RESULT_KEYS = {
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


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes(), object_pairs_hook=_strict_object)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"JSON artifact must contain an object: {path}")
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_reference(path: Path) -> dict[str, Any]:
    reference = _load_json(path)
    reference_keys = set(reference)
    if (
        not _REFERENCE_REQUIRED_KEYS.issubset(reference_keys)
        or reference_keys - _REFERENCE_REQUIRED_KEYS - _REFERENCE_OPTIONAL_KEYS
    ):
        raise ValueError("PPO step-0 reference schema mismatch")

    renderer_backend = reference.get("renderer_backend")
    if renderer_backend is not None and renderer_backend not in {"egl", "osmesa"}:
        raise ValueError("PPO step-0 reference renderer backend is invalid")
    checkpoint_path = reference.get("checkpoint_path")
    if checkpoint_path is not None and (
        not isinstance(checkpoint_path, str) or not checkpoint_path.startswith("/")
    ):
        raise ValueError("PPO step-0 reference checkpoint path is invalid")
    present_fresh_keys = _FRESH_REFERENCE_KEYS.intersection(reference)
    if present_fresh_keys and present_fresh_keys != _FRESH_REFERENCE_KEYS:
        raise ValueError("PPO step-0 fresh reference binding is incomplete")
    if present_fresh_keys:
        initial_path = reference["initial_state_dict_path"]
        initial_sha256 = reference["initial_state_dict_sha256"]
        initial_size = reference["initial_state_dict_size"]
        if not isinstance(initial_path, str) or not (
            initial_path.startswith("/") or is_s3_checkpoint_uri(initial_path)
        ):
            raise ValueError("PPO step-0 fresh reference path is invalid")
        if (
            not isinstance(initial_sha256, str)
            or len(initial_sha256) != 64
            or any(
                character not in "0123456789abcdef"
                for character in initial_sha256
            )
        ):
            raise ValueError("PPO step-0 fresh reference SHA-256 is invalid")
        if type(initial_size) is not int or initial_size <= 0:
            raise ValueError("PPO step-0 fresh reference size is invalid")
        if (
            type(reference["fresh_global_step"]) is not int
            or reference["fresh_global_step"] != 0
        ):
            raise ValueError("PPO step-0 fresh reference global step is invalid")

    task_names = tuple(
        task.removeprefix("libero_sim/") for task in LIBERO_SPATIAL_TASKS
    )
    task_successes = reference["task_successes"]
    if not isinstance(task_successes, dict) or set(task_successes) != set(task_names):
        raise ValueError("PPO step-0 reference task set mismatch")
    if any(
        type(value) is not int or not 0 <= value <= 50
        for value in task_successes.values()
    ):
        raise ValueError("PPO step-0 reference task count is invalid")
    if reference["episodes"] != 500:
        raise ValueError("PPO step-0 reference must contain 500 episodes")
    if (
        type(reference["successes"]) is not int
        or not 0 <= reference["successes"] <= 500
    ):
        raise ValueError("PPO step-0 reference success total is invalid")
    if reference["successes"] != sum(task_successes.values()):
        raise ValueError("PPO step-0 reference success total is inconsistent")
    if not isinstance(reference["run_id"], str) or not reference["run_id"]:
        raise ValueError("PPO step-0 reference run ID is invalid")
    commit = reference["groot_commit"]
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
    ):
        raise ValueError("PPO step-0 reference GROOT commit is invalid")
    return reference


def validate_step0_record_reference(
    reference: dict[str, Any],
    *,
    expected_tasks: Sequence[str] | None = None,
    expected_task_ids: Sequence[int] | None = None,
    expected_protocol: str | None = None,
    expected_renderer_backend: str | None = None,
) -> dict[str, Any]:
    """Validate a score-free schema anchor for a fresh exact-50 recording."""
    if set(reference) != _RECORD_REFERENCE_KEYS:
        raise ValueError("step-0 record reference schema mismatch")

    task_ids = reference["canonical_eval_task_ids"]
    tasks = reference["canonical_eval_tasks"]
    if (
        type(reference["schema_version"]) is not int
        or reference["schema_version"] != 1
        or reference["mode"] != "record"
        or reference["renderer_backend"] not in {"egl", "osmesa"}
        or not isinstance(reference["protocol"], str)
        or not reference["protocol"]
        or not isinstance(task_ids, list)
        or not task_ids
        or any(
            type(task_id) is not int or task_id not in range(10)
            for task_id in task_ids
        )
        or len(set(task_ids)) != len(task_ids)
        or not isinstance(tasks, list)
        or len(tasks) != len(task_ids)
        or any(
            type(task) is not str or task not in LIBERO_SPATIAL_TASKS
            for task in tasks
        )
        or len(set(tasks)) != len(tasks)
        or type(reference["episodes"]) is not int
        or reference["episodes"] != 50 * len(tasks)
    ):
        raise ValueError("step-0 record reference metadata is invalid")

    if expected_tasks is not None and tuple(tasks) != tuple(expected_tasks):
        raise ValueError("step-0 record reference task set mismatch")
    if (
        expected_task_ids is not None
        and tuple(task_ids) != tuple(expected_task_ids)
    ):
        raise ValueError("step-0 record reference task ID set mismatch")
    if expected_protocol is not None and reference["protocol"] != expected_protocol:
        raise ValueError("step-0 record reference protocol mismatch")
    if (
        expected_renderer_backend is not None
        and reference["renderer_backend"] != expected_renderer_backend
    ):
        raise ValueError("step-0 record reference renderer backend mismatch")
    return reference


def _read_observed_results(
    results_root: Path, expected_tasks: Sequence[str]
) -> dict[str, Any]:
    expected_paths = {
        results_root / task / "raw_result.json" for task in expected_tasks
    }
    observed_paths = set(results_root.rglob("raw_result.json"))
    if observed_paths != expected_paths:
        raise ValueError("step-0 canonical result file set mismatch")

    task_successes = {}
    for task in expected_tasks:
        task_name = task.removeprefix("libero_sim/")
        payload = _load_json(results_root / task / "raw_result.json")
        if set(payload) != _RESULT_KEYS:
            raise ValueError(f"step-0 result schema mismatch: {task_name}")
        scores = payload["scores"]
        init_state_ids = payload["libero_init_state_id"]
        crashes = payload["libero_env_crash"]
        success_steps = payload["first_success_step"]
        if not all(
            isinstance(value, list)
            for value in (
                scores,
                init_state_ids,
                crashes,
                success_steps,
            )
        ) or not all(
            len(value) == 50
            for value in (scores, init_state_ids, crashes, success_steps)
        ):
            raise ValueError(f"step-0 result cell count mismatch: {task_name}")
        if init_state_ids != list(range(50)):
            raise ValueError(f"step-0 init-state order mismatch: {task_name}")
        if any(type(score) is not bool for score in scores):
            raise ValueError(f"step-0 score is not a strict bool: {task_name}")
        if any(type(crash) is not bool for crash in crashes):
            raise ValueError(f"step-0 crash flag is not a strict bool: {task_name}")
        if any(crashes):
            raise ValueError(
                f"step-0 canonical result contains a crashed episode: {task_name}"
            )
        for score, success_step in zip(scores, success_steps, strict=True):
            if score and (
                type(success_step) is not int or not 1 <= success_step <= 240
            ):
                raise ValueError(f"step-0 success step is invalid: {task_name}")
            if not score and success_step is not None:
                raise ValueError(
                    f"step-0 failed episode has a success step: {task_name}"
                )
        task_successes[task_name] = sum(scores)

    return {
        "episodes": 50 * len(expected_tasks),
        "successes": sum(task_successes.values()),
        "task_successes": task_successes,
    }


def enforce_ppo_step0_reference(
    *,
    results_root: str | Path,
    reference_path: str | Path,
    reference_sha256: str,
    output_path: str | Path,
    expected_tasks: Sequence[str] | None = None,
    success_tolerance_per_task: int = 0,
) -> dict[str, Any]:
    """Validate exact step-0 cells and bound success drift before training."""
    results = Path(results_root).resolve()
    reference_file = Path(reference_path).resolve()
    output = Path(output_path).resolve()
    expected = None
    observed = None
    task_success_deltas = None
    error_message = None

    try:
        if (
            type(success_tolerance_per_task) is not int
            or not 0 <= success_tolerance_per_task <= 50
        ):
            raise ValueError("step-0 success tolerance must be an integer in [0, 50]")
        if len(reference_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in reference_sha256
        ):
            raise ValueError("PPO step-0 reference SHA-256 is invalid")
        if _sha256_file(reference_file) != reference_sha256:
            raise ValueError("PPO step-0 reference SHA-256 mismatch")
        reference = _load_reference(reference_file)
        tasks = tuple(
            LIBERO_SPATIAL_TASKS if expected_tasks is None else expected_tasks
        )
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("step-0 expected tasks must be nonempty and unique")
        if any(task not in LIBERO_SPATIAL_TASKS for task in tasks):
            raise ValueError("step-0 expected task is not a LIBERO Spatial task")
        task_names = tuple(task.removeprefix("libero_sim/") for task in tasks)
        expected_task_successes = {
            task_name: reference["task_successes"][task_name]
            for task_name in task_names
        }
        expected = {
            "episodes": 50 * len(tasks),
            "successes": sum(expected_task_successes.values()),
            "task_successes": expected_task_successes,
        }
        observed = _read_observed_results(results, tasks)
        task_success_deltas = {
            task_name: observed["task_successes"][task_name]
            - expected["task_successes"][task_name]
            for task_name in task_names
        }
        if any(
            abs(delta) > success_tolerance_per_task
            for delta in task_success_deltas.values()
        ):
            raise ValueError("step-0 eval differs from PPO reference")
    except Exception as error:
        error_message = str(error)

    artifact = {
        "accepted": error_message is None,
        "error": error_message,
        "expected": expected,
        "observed": observed,
        "success_tolerance_per_task": success_tolerance_per_task,
        "task_success_deltas": task_success_deltas,
        "reference_path": str(reference_file),
        "reference_sha256": reference_sha256,
        "results_root": str(results),
    }
    _atomic_write_json(output, artifact)
    if error_message is not None:
        raise RuntimeError(error_message)
    return artifact


def enforce_ppo_eval_success_count(
    *,
    results_root: str | Path,
    output_path: str | Path,
    expected_tasks: Sequence[str] | None = None,
    expected_successes: int,
    success_tolerance: int = 0,
) -> dict[str, Any]:
    """Require a bounded success count from a canonical 50-state evaluation."""
    results = Path(results_root).resolve()
    output = Path(output_path).resolve()
    observed = None
    error_message = None
    success_delta = None

    try:
        tasks = tuple(
            LIBERO_SPATIAL_TASKS if expected_tasks is None else expected_tasks
        )
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("resume eval tasks must be nonempty and unique")
        if any(task not in LIBERO_SPATIAL_TASKS for task in tasks):
            raise ValueError("resume eval task is not a LIBERO Spatial task")
        max_successes = 50 * len(tasks)
        if (
            type(expected_successes) is not int
            or not 0 <= expected_successes <= max_successes
        ):
            raise ValueError("resume eval expected successes are invalid")
        if (
            type(success_tolerance) is not int
            or not 0 <= success_tolerance <= max_successes
        ):
            raise ValueError("resume eval success tolerance is invalid")
        observed = _read_observed_results(results, tasks)
        success_delta = observed["successes"] - expected_successes
        if abs(success_delta) > success_tolerance:
            raise ValueError(
                "resume eval success count mismatch: "
                f"expected {expected_successes}, observed {observed['successes']}, "
                f"tolerance {success_tolerance}"
            )

    except Exception as error:
        error_message = str(error)

    artifact = {
        "accepted": error_message is None,
        "error": error_message,
        "expected_successes": expected_successes,
        "success_tolerance": success_tolerance,
        "success_delta": success_delta,
        "observed": observed,
        "results_root": str(results),
    }
    _atomic_write_json(output, artifact)
    if error_message is not None:
        raise RuntimeError(error_message)
    return artifact


def enforce_ppo_eval_early_stop(
    *,
    results_root: str | Path,
    output_path: str | Path,
    step: int,
    expected_task: str,
    min_successes: int,
    expected_episodes: int,
) -> dict[str, Any]:
    """Validate one canonical exact-50 result and return its stop decision."""
    results = Path(results_root).resolve()
    output = Path(output_path).resolve()

    try:
        if type(step) is not int or step < 0:
            raise ValueError("eval early-stop step must be a non-negative integer")
        if expected_task not in LIBERO_SPATIAL_TASKS:
            raise ValueError(
                "eval early-stop task must be one explicit LIBERO Spatial task"
            )
        if type(expected_episodes) is not int or expected_episodes != 50:
            raise ValueError("eval early-stop requires exactly 50 episodes")
        if (
            type(min_successes) is not int
            or not 0 <= min_successes <= expected_episodes
        ):
            raise ValueError("eval early-stop minimum successes are invalid")

        observed = _read_observed_results(results, (expected_task,))
        if observed["episodes"] != expected_episodes:
            raise ValueError("eval early-stop observed episode count mismatch")

        successes = observed["successes"]
        artifact = {
            "schema_version": 1,
            "step": step,
            "episodes": expected_episodes,
            "successes": successes,
            "success_rate": successes / expected_episodes,
            "task": expected_task,
            "threshold_successes": min_successes,
            "status": "triggered" if successes >= min_successes else "continue",
        }
    except Exception as error:
        failure = {
            "schema_version": 1,
            "step": step,
            "status": "invalid",
            "error": str(error),
        }
        _atomic_write_json(output, failure)
        raise RuntimeError(str(error)) from error

    _atomic_write_json(output, artifact)
    return artifact


def record_step0_baseline(
    *,
    results_root: str | Path,
    reference_path: str | Path,
    reference_sha256: str,
    output_path: str | Path,
    expected_tasks: Sequence[str] | None = None,
    expected_task_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Record one complete step-0 result without asserting EGL equivalence."""
    results = Path(results_root).resolve()
    reference_file = Path(reference_path).resolve()
    output = Path(output_path).resolve()
    observed = None
    error_message = None
    try:
        if len(reference_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in reference_sha256
        ):
            raise ValueError("PPO step-0 reference SHA-256 is invalid")
        if _sha256_file(reference_file) != reference_sha256:
            raise ValueError("PPO step-0 reference SHA-256 mismatch")
        tasks = tuple(
            LIBERO_SPATIAL_TASKS if expected_tasks is None else expected_tasks
        )
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("step-0 expected tasks must be nonempty and unique")
        if any(task not in LIBERO_SPATIAL_TASKS for task in tasks):
            raise ValueError("step-0 expected task is not a LIBERO Spatial task")
        reference = _load_json(reference_file)
        if reference.get("mode") == "record":
            validate_step0_record_reference(
                reference,
                expected_tasks=tasks,
                expected_task_ids=expected_task_ids,
            )
        else:
            _load_reference(reference_file)
        observed = _read_observed_results(results, tasks)
    except Exception as error:
        error_message = str(error)

    artifact = {
        "accepted": error_message is None,
        "error": error_message,
        "expected": None,
        "mode": "record",
        "observed": observed,
        "reference_path": str(reference_file),
        "reference_sha256": reference_sha256,
        "results_root": str(results),
    }
    _atomic_write_json(output, artifact)
    if error_message is not None:
        raise RuntimeError(error_message)
    return artifact
