"""Qualify the pinned train-image runtime against frozen Panda RM scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from wm_reward_model.crossfit import _load_jsonl, _sha256, _write_json, _write_jsonl
from wm_reward_model.data import EpisodeRecord, evaluation_window_ends
from wm_reward_model.metrics import metrics_with_tasks, running_top_k_mean_rows
from wm_reward_model.score_deployment_generated import (
    EXPECTED_EPISODES,
    _download_manifest_file,
    _load_json,
    _validate_deployment_contract,
    _validate_exact_split,
    _verified_output_manifest,
)
from wm_reward_model.score_generated import (
    _publish_output_to_s3,
    _torchrun,
    _validate_episode_rows,
    _validate_s3_output_uri,
)
from wm_reward_model.service import _download_file, materialize_deployment_checkpoint

FROZEN_DEPLOYMENT_S3_URI = (
    "s3://GearCheckpoints/DreamDojo4RL/reward_models/"
    "panda-train2000-val500-dense-top2-deployment-d6ad-20260717T145016Z"
)
FROZEN_CHECKPOINT_SHA256 = (
    "9a0037b0f6a9f521f3e1c4b232575b37cd3c968c52c1d0bc1b79c2f19f684873"
)
REFERENCE_RUNTIME = {
    "python": "3.10.12",
    "torch": "2.6.0+cu124",
    "transformers": "4.51.0",
    "av": "15.0.0",
}
TRAIN_IMAGE_RUNTIME = {
    "python": "3.12.3",
    "torch": "2.7.0a0+79aa17489c.nv25.04",
    "cuda": "12.9",
    "transformers": "4.51.3",
    "av": "15.0.0",
}
EXPECTED_WINDOWS = 22_500
MAX_WINDOW_SCORE_ABS_DELTA = 1e-4
MAX_EPISODE_SCORE_ABS_DELTA = 1e-4
PROTOCOL = "panda_rm_train_image_runtime_differential_exact500_top2_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rescore the frozen 500-episode real-val set in the train-image "
            "system runtime and compare it with the deployment-runtime scores."
        )
    )
    parser.add_argument(
        "--deployment-s3-output-uri",
        default=FROZEN_DEPLOYMENT_S3_URI,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--s3-output-uri")
    parser.add_argument(
        "--nproc-per-node",
        "--nproc",
        dest="nproc_per_node",
        type=int,
        default=8,
    )
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def _require_node_local(path: Path, *, name: str) -> None:
    if Path("/tmp") not in path.parents:
        raise ValueError(f"{name} must be node-local under /tmp")


def _actual_runtime() -> dict[str, Any]:
    import av
    import transformers

    return {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "transformers": str(transformers.__version__),
        "av": str(av.__version__),
        "python_prefix": str(Path(sys.prefix).resolve()),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
    }


def _require_runtime(
    actual: dict[str, Any],
    expected: dict[str, str],
    *,
    name: str,
) -> None:
    for package, expected_version in expected.items():
        if actual.get(package) != expected_version:
            raise RuntimeError(
                f"{name} {package} {actual.get(package)!r} does not match "
                f"required {expected_version!r}"
            )


def _require_frozen_checkpoint(provenance: dict[str, Any]) -> None:
    if provenance.get("checkpoint_sha256") != FROZEN_CHECKPOINT_SHA256:
        raise ValueError("deployment checkpoint is not the frozen qualification input")


def _materialize_reference_inputs(
    source_s3_output_uri: str,
    cache_dir: Path,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    """Download marker-bound source identity files and reference window scores."""

    source_s3_output_uri = _validate_s3_output_uri(source_s3_output_uri.rstrip("/"))
    cache_dir.mkdir(parents=True, exist_ok=False)
    for name in ("S3_COMPLETE.json", "OUTPUT_MANIFEST.json"):
        _download_file(
            f"{source_s3_output_uri}/{name}",
            cache_dir / name,
        )
    manifest = _verified_output_manifest(cache_dir, source_s3_output_uri)
    complete_path = _download_manifest_file(
        source_s3_output_uri,
        cache_dir,
        manifest,
        "complete.json",
    )
    complete = _load_json(complete_path)
    if complete.get("status") != "complete":
        raise ValueError("source RM trial is not complete")
    split_manifest = _download_manifest_file(
        source_s3_output_uri,
        cache_dir,
        manifest,
        "split_manifest.json",
    )
    tuned_ids = _download_manifest_file(
        source_s3_output_uri,
        cache_dir,
        manifest,
        "tuned_val_episode_indices.json",
    )
    reference_windows = _download_manifest_file(
        source_s3_output_uri,
        cache_dir,
        manifest,
        "tuned_val_eval/windows.jsonl",
    )
    return split_manifest, tuned_ids, reference_windows, complete


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _validated_window_map(
    records: Sequence[EpisodeRecord],
    rows: Sequence[dict[str, Any]],
    *,
    name: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    if len(records) != EXPECTED_EPISODES or any(record.length != 240 for record in records):
        raise ValueError(f"{name} records are not the exact 500 length-240 real-val episodes")
    expected: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for record in records:
        first_success = record.finish_frame_exclusive if record.is_success else -1
        for end in evaluation_window_ends(record.length):
            expected[(record.episode_index, end)] = (
                record.task_id,
                int(record.is_success),
                int(record.is_success and end >= first_success),
                first_success,
            )
    if len(expected) != EXPECTED_WINDOWS:
        raise AssertionError(f"expected {EXPECTED_WINDOWS} windows, got {len(expected)}")

    by_identity: dict[tuple[int, int], dict[str, Any]] = {}
    for row in rows:
        identity = (int(row["episode_index"]), int(row["end_exclusive"]))
        if identity in by_identity:
            raise ValueError(f"{name} has duplicate window identity {identity}")
        metadata = (
            int(row["task_id"]),
            int(row["label"]),
            int(row["window_label"]),
            int(row["first_success_exclusive"]),
        )
        if identity not in expected or metadata != expected[identity]:
            raise ValueError(f"{name} metadata changed for window {identity}")
        score = float(row["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"{name} has an invalid score for window {identity}")
        by_identity[identity] = dict(row)
    if set(by_identity) != set(expected):
        raise ValueError(f"{name} does not contain the exact 22,500 window identities")
    return by_identity


def _delta_summary(
    identities: Sequence[Any],
    deltas: Sequence[float],
) -> dict[str, Any]:
    if not deltas or len(identities) != len(deltas):
        raise ValueError("delta inputs must be non-empty and aligned")
    absolute = [abs(value) for value in deltas]
    ordered = sorted(absolute)

    def percentile(fraction: float) -> float:
        return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]

    worst_index = max(
        range(len(deltas)),
        key=lambda index: (absolute[index], str(identities[index])),
    )
    return {
        "count": len(deltas),
        "min_signed": min(deltas),
        "max_signed": max(deltas),
        "max_abs": absolute[worst_index],
        "mean_abs": sum(absolute) / len(absolute),
        "rmse": math.sqrt(sum(value * value for value in deltas) / len(deltas)),
        "p50_abs": percentile(0.50),
        "p95_abs": percentile(0.95),
        "p99_abs": percentile(0.99),
        "worst_identity": identities[worst_index],
    }


def compare_runtime_outputs(
    records: Sequence[EpisodeRecord],
    reference_rows: Sequence[dict[str, Any]],
    candidate_rows: Sequence[dict[str, Any]],
    *,
    top_k: int,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Compare exact window identities, scores, online top-k scores, and F1."""

    reference = _validated_window_map(records, reference_rows, name="reference windows")
    candidate = _validated_window_map(records, candidate_rows, name="candidate windows")
    identities = sorted(reference)
    if identities != sorted(candidate):
        raise ValueError("reference and candidate window identities differ")

    identity_rows = [
        {"episode_index": episode_index, "end_exclusive": end_exclusive}
        for episode_index, end_exclusive in identities
    ]
    window_comparisons = []
    window_deltas = []
    for episode_index, end_exclusive in identities:
        reference_score = float(reference[(episode_index, end_exclusive)]["score"])
        candidate_score = float(candidate[(episode_index, end_exclusive)]["score"])
        delta = candidate_score - reference_score
        window_deltas.append(delta)
        window_comparisons.append(
            {
                "episode_index": episode_index,
                "end_exclusive": end_exclusive,
                "reference_score": reference_score,
                "candidate_score": candidate_score,
                "signed_delta": delta,
                "abs_delta": abs(delta),
            }
        )

    reference_episodes, _ = running_top_k_mean_rows(
        list(reference.values()),
        top_k=top_k,
    )
    candidate_episodes, _ = running_top_k_mean_rows(
        list(candidate.values()),
        top_k=top_k,
    )
    _validate_episode_rows(records, reference_episodes, name="reference top-k episodes")
    _validate_episode_rows(records, candidate_episodes, name="candidate top-k episodes")
    reference_by_id = {int(row["episode_index"]): row for row in reference_episodes}
    candidate_by_id = {int(row["episode_index"]): row for row in candidate_episodes}

    episode_comparisons = []
    episode_deltas = []
    prediction_flip_ids = []
    for episode_index in sorted(reference_by_id):
        reference_row = reference_by_id[episode_index]
        candidate_row = candidate_by_id[episode_index]
        reference_score = float(reference_row["score"])
        candidate_score = float(candidate_row["score"])
        delta = candidate_score - reference_score
        reference_prediction = int(reference_score >= threshold)
        candidate_prediction = int(candidate_score >= threshold)
        if reference_prediction != candidate_prediction:
            prediction_flip_ids.append(episode_index)
        episode_deltas.append(delta)
        episode_comparisons.append(
            {
                "episode_index": episode_index,
                "task_id": int(reference_row["task_id"]),
                "label": int(reference_row["label"]),
                "reference_top2_score": reference_score,
                "candidate_top2_score": candidate_score,
                "signed_delta": delta,
                "abs_delta": abs(delta),
                "reference_prediction": reference_prediction,
                "candidate_prediction": candidate_prediction,
            }
        )

    reference_metrics = metrics_with_tasks(reference_episodes, threshold=threshold)
    candidate_metrics = metrics_with_tasks(candidate_episodes, threshold=threshold)
    f1_delta = {
        name: float(candidate_metrics["overall"][name])
        - float(reference_metrics["overall"][name])
        for name in ("macro_f1", "success_f1", "failure_f1")
    }
    window_summary = _delta_summary(identity_rows, window_deltas)
    episode_summary = _delta_summary(sorted(reference_by_id), episode_deltas)
    checks = {
        "window_max_abs_delta_within_limit": (
            window_summary["max_abs"] <= MAX_WINDOW_SCORE_ABS_DELTA
        ),
        "top2_episode_max_abs_delta_within_limit": (
            episode_summary["max_abs"] <= MAX_EPISODE_SCORE_ABS_DELTA
        ),
        "fixed_threshold_prediction_flips_zero": not prediction_flip_ids,
        "fixed_threshold_metrics_exact": candidate_metrics == reference_metrics,
    }
    return (
        {
            "qualified": all(checks.values()),
            "checks": checks,
            "row_identity": {
                "windows": len(identities),
                "sha256": _canonical_sha256(identity_rows),
            },
            "window_score_delta": window_summary,
            "running_top2_episode_score_delta": episode_summary,
            "fixed_threshold": {
                "threshold": threshold,
                "prediction_flip_count": len(prediction_flip_ids),
                "prediction_flip_episode_indices": prediction_flip_ids,
                "f1_delta": f1_delta,
                "reference_metrics": reference_metrics,
                "candidate_metrics": candidate_metrics,
            },
        },
        window_comparisons,
        episode_comparisons,
    )


def main() -> None:
    args = parse_args()
    if args.deployment_s3_output_uri.rstrip("/") != FROZEN_DEPLOYMENT_S3_URI:
        raise ValueError("runtime qualification is locked to the frozen deployment URI")
    if args.nproc_per_node <= 0:
        raise ValueError("nproc must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")
    output_dir = Path(args.output_dir).resolve()
    _require_node_local(output_dir, name="output-dir")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    s3_output_uri = (
        _validate_s3_output_uri(args.s3_output_uri)
        if args.s3_output_uri is not None
        else None
    )

    candidate_runtime = _actual_runtime()
    _require_runtime(candidate_runtime, TRAIN_IMAGE_RUNTIME, name="train-image runtime")
    if not candidate_runtime["cuda_available"]:
        raise RuntimeError("train-image runtime qualification requires CUDA inference")
    if int(candidate_runtime["cuda_device_count"]) < args.nproc_per_node:
        raise RuntimeError("visible CUDA device count is smaller than nproc")

    with tempfile.TemporaryDirectory(prefix="panda-rm-runtime-qualification-", dir="/tmp") as temp:
        cache_root = Path(temp)
        deployment_cache = cache_root / "deployment"
        checkpoint, provenance = materialize_deployment_checkpoint(
            FROZEN_DEPLOYMENT_S3_URI,
            deployment_cache,
        )
        _verified_output_manifest(deployment_cache, FROZEN_DEPLOYMENT_S3_URI)
        _require_frozen_checkpoint(provenance)
        deployment_complete = _load_json(deployment_cache / "complete.json")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata, top_k, threshold, _ = _validate_deployment_contract(
            payload,
            deployment_complete,
            provenance,
        )
        if top_k != 2:
            raise ValueError("runtime qualification requires the frozen top-2 contract")
        reference_runtime = provenance.get("runtime_provenance")
        if not isinstance(reference_runtime, dict):
            raise ValueError("deployment artifact has no reference runtime provenance")
        _require_runtime(reference_runtime, REFERENCE_RUNTIME, name="reference runtime")

        source_uri = str(deployment_complete.get("source_s3_output_uri", "")).rstrip("/")
        if not source_uri.startswith("s3://"):
            raise ValueError("deployment artifact has no valid source RM trial URI")
        split_manifest, tuned_ids, reference_windows_path, source_complete = (
            _materialize_reference_inputs(source_uri, cache_root / "source")
        )
        source_runtime = source_complete.get("runtime_provenance")
        if not isinstance(source_runtime, dict):
            raise ValueError("source RM trial has no runtime provenance")
        _require_runtime(source_runtime, REFERENCE_RUNTIME, name="source reference runtime")
        _, records = _validate_exact_split(split_manifest, tuned_ids, metadata)
        reference_windows = _load_jsonl(reference_windows_path)
        _validated_window_map(records, reference_windows, name="reference windows")

        raw_eval_dir = cache_root / "candidate_eval"
        _torchrun(
            args.nproc_per_node,
            "wm_reward_model.evaluate",
            [
                "--split-manifest",
                str(split_manifest),
                "--episode-indices-file",
                str(tuned_ids),
                "--checkpoint",
                str(checkpoint),
                "--output-dir",
                str(raw_eval_dir),
                "--batch-size",
                "8",
                "--num-workers",
                str(args.num_workers),
            ],
        )
        candidate_windows_path = raw_eval_dir / "windows.jsonl"
        candidate_windows = _load_jsonl(candidate_windows_path)
        candidate_summary = _load_json(raw_eval_dir / "metrics.json")
        if (
            candidate_summary.get("selection") != "deployment_calibration"
            or candidate_summary.get("split_manifest", {}).get("sha256") != _sha256(split_manifest)
            or candidate_summary.get("checkpoint", {}).get("sha256") != FROZEN_CHECKPOINT_SHA256
            or candidate_summary.get("video_manifest") is not None
            or float(candidate_summary.get("threshold", math.nan)) != threshold
            or candidate_summary.get("checkpoint_contract") != payload["contract"]
        ):
            raise ValueError("candidate evaluation changed a frozen input contract")

        comparison, window_rows, episode_rows = compare_runtime_outputs(
            records,
            reference_windows,
            candidate_windows,
            top_k=top_k,
            threshold=threshold,
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        window_output = output_dir / "window_comparison.jsonl"
        episode_output = output_dir / "episode_comparison.jsonl"
        _write_jsonl(window_output, window_rows)
        _write_jsonl(episode_output, episode_rows)
        qualification = {
            "schema_version": 1,
            "protocol": PROTOCOL,
            "qualification_status": "pass" if comparison["qualified"] else "fail",
            "pass_criteria": {
                "max_window_score_abs_delta": MAX_WINDOW_SCORE_ABS_DELTA,
                "max_running_top2_episode_score_abs_delta": MAX_EPISODE_SCORE_ABS_DELTA,
                "fixed_threshold_prediction_flips": 0,
                "fixed_threshold_metrics": "exact",
            },
            "inputs": {
                "deployment_s3_output_uri": FROZEN_DEPLOYMENT_S3_URI,
                "deployment_checkpoint_sha256": FROZEN_CHECKPOINT_SHA256,
                "source_trial_s3_output_uri": source_uri,
                "split_manifest_sha256": _sha256(split_manifest),
                "tuned_val_episode_indices_sha256": _sha256(tuned_ids),
                "reference_windows_sha256": _sha256(reference_windows_path),
                "candidate_windows_sha256": _sha256(candidate_windows_path),
            },
            "runtime": {
                "reference": {key: reference_runtime[key] for key in REFERENCE_RUNTIME},
                "candidate": candidate_runtime,
            },
            "execution": {
                "episodes": EXPECTED_EPISODES,
                "windows": EXPECTED_WINDOWS,
                "nproc_per_node": args.nproc_per_node,
                "batch_size": 8,
                "num_workers": args.num_workers,
            },
            "comparison": comparison,
            "evidence": {
                "window_comparison_sha256": _sha256(window_output),
                "episode_comparison_sha256": _sha256(episode_output),
            },
            "scorer_runtime_gate_changed": False,
        }
        qualification_path = output_dir / "qualification.json"
        _write_json(qualification_path, qualification)
        _write_json(
            output_dir / "complete.json",
            {
                "status": "complete",
                "protocol": PROTOCOL,
                "qualification_status": qualification["qualification_status"],
                "qualification_sha256": _sha256(qualification_path),
                "deployment_checkpoint_sha256": FROZEN_CHECKPOINT_SHA256,
                "s3_output_uri": s3_output_uri,
            },
        )

    if s3_output_uri is not None:
        _publish_output_to_s3(
            output_dir,
            s3_output_uri,
            protocol=PROTOCOL,
            episode_count=EXPECTED_EPISODES,
        )
    print(json.dumps(qualification, sort_keys=True), flush=True)
    if not comparison["qualified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
