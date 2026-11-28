"""Score exact Panda tuned-val WM videos with the deployment-final RM."""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from wm_reward_model.crossfit import (
    _load_jsonl,
    _require_empty_s3_prefix,
    _s3_download_directory,
    _sha256,
    _validate_evaluation_rows,
    _write_json,
    _write_jsonl,
)
from wm_reward_model.data import EpisodeRecord, read_split_manifest, replace_video_paths
from wm_reward_model.metrics import (
    metrics_with_tasks,
    running_top_k_mean_rows,
    sparse_reward_metrics_with_tasks,
)
from wm_reward_model.model import RUNNING_TOP_K_MEAN_EVENT
from wm_reward_model.score_generated import (
    _confusion_counts,
    _publish_output_to_s3,
    _torchrun,
    _validate_episode_rows,
    _validate_s3_output_uri,
    _validate_window_scores,
)
from wm_reward_model.service import _download_file, materialize_deployment_checkpoint

EXPECTED_EPISODE_IDS = list(range(2000, 2500))
EXPECTED_EPISODES = len(EXPECTED_EPISODE_IDS)
PROTOCOL = (
    "deployment_checkpoint_generated_video_exact500_current_label_manifest_fixed_online_running_top_k_mean_threshold"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score one strict 500-episode WM video manifest using the published "
            "deployment-final RM contract without threshold retuning."
        )
    )
    parser.add_argument("--deployment-s3-output-uri", required=True)
    parser.add_argument("--generated-s3-output-uri", required=True)
    parser.add_argument(
        "--label-manifest",
        required=True,
        help=(
            "DreamDojo JSONL manifest that supplies the evaluation labels for "
            "episodes 2000..2499. The deployment training split is used only "
            "to verify checkpoint identity."
        ),
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--s3-output-uri", required=True)
    parser.add_argument(
        "--nproc-per-node",
        "--nproc",
        dest="nproc_per_node",
        type=int,
        default=8,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def _require_node_local(path: Path, *, name: str) -> None:
    if Path("/tmp") not in path.parents:
        raise ValueError(f"{name} must be node-local under /tmp")


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _load_label_records(
    label_manifest: str | Path,
    reference_records: Sequence[EpisodeRecord],
) -> tuple[list[EpisodeRecord], dict[str, Any]]:
    """Load exact current-dataset labels while retaining reference video paths."""

    path = Path(label_manifest).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = _load_jsonl(path)
    by_episode: dict[int, dict[str, Any]] = {}
    for row in rows:
        episode_index = row.get("episode_index")
        if not isinstance(episode_index, int) or isinstance(episode_index, bool) or episode_index in by_episode:
            raise ValueError("label manifest episode indices must be unique integers")
        by_episode[episode_index] = row

    reference_by_id = {record.episode_index: record for record in reference_records}
    if sorted(reference_by_id) != EXPECTED_EPISODE_IDS:
        raise ValueError("reference records are not exact episodes 2000..2499")
    missing = sorted(set(EXPECTED_EPISODE_IDS) - set(by_episode))
    if missing:
        raise ValueError(f"label manifest is missing exact validation episodes: {missing}")

    records: list[EpisodeRecord] = []
    for episode_index in EXPECTED_EPISODE_IDS:
        row = by_episode[episode_index]
        task_id = row.get("task_id")
        init_state_id = row.get("init_state_id")
        is_success = row.get("is_success")
        length = row.get("length")
        first_success = row.get("first_success_frame")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in (task_id, init_state_id, length)):
            raise ValueError(f"label manifest episode {episode_index} has non-integer metadata")
        if not isinstance(is_success, bool):
            raise ValueError(f"label manifest episode {episode_index} is_success must be boolean")
        if length <= 0:
            raise ValueError(f"label manifest episode {episode_index} has invalid length")
        if is_success:
            if not isinstance(first_success, int) or isinstance(first_success, bool) or not 0 <= first_success < length:
                raise ValueError(f"successful label manifest episode {episode_index} has invalid first_success_frame")
        elif first_success is not None:
            raise ValueError(f"failed label manifest episode {episode_index} has first_success_frame")
        reference = reference_by_id[episode_index]
        records.append(
            EpisodeRecord(
                episode_index=episode_index,
                task_id=task_id,
                init_state_id=init_state_id,
                is_success=is_success,
                first_success_frame=first_success,
                length=length,
                front_path=reference.front_path,
                wrist_path=reference.wrist_path,
            )
        )

    task_init_ids = {(record.task_id, record.init_state_id) for record in records}
    if len(task_init_ids) != EXPECTED_EPISODES:
        raise ValueError("label manifest task/init identities are not unique")
    return records, {
        "path": str(path),
        "sha256": _sha256(path),
        "episode_start": EXPECTED_EPISODE_IDS[0],
        "episode_end_exclusive": EXPECTED_EPISODE_IDS[-1] + 1,
        "episodes": EXPECTED_EPISODES,
        "successes": sum(record.is_success for record in records),
        "failures": sum(not record.is_success for record in records),
    }


def _relabel_window_rows(
    rows: Sequence[dict[str, Any]],
    records: Sequence[EpisodeRecord],
) -> list[dict[str, Any]]:
    """Replace evaluator split metadata with the explicit label-manifest truth."""

    by_episode = {record.episode_index: record for record in records}
    seen: set[int] = set()
    relabeled: list[dict[str, Any]] = []
    for row in rows:
        episode_index = int(row["episode_index"])
        record = by_episode.get(episode_index)
        if record is None:
            raise ValueError(f"unknown label-manifest episode {episode_index}")
        end_exclusive = int(row["end_exclusive"])
        if not 0 < end_exclusive <= record.length:
            raise ValueError(f"window end is outside label-manifest episode {episode_index}")
        first_success_exclusive = record.finish_frame_exclusive if record.is_success else -1
        updated = dict(row)
        updated.update({
            "task_id": record.task_id,
            "label": int(record.is_success),
            "window_label": int(record.is_success and end_exclusive >= first_success_exclusive),
            "first_success_exclusive": first_success_exclusive,
        })
        relabeled.append(updated)
        seen.add(episode_index)
    if seen != set(by_episode):
        raise ValueError("window rows do not cover every label-manifest episode")
    return relabeled


def _verified_output_manifest(root: Path, s3_output_uri: str) -> dict[str, Any]:
    marker_path = root / "S3_COMPLETE.json"
    manifest_path = root / "OUTPUT_MANIFEST.json"
    marker = _load_json(marker_path)
    if (
        marker.get("status") != "complete"
        or marker.get("s3_output_uri") != s3_output_uri.rstrip("/")
        or marker.get("output_manifest_sha256") != _sha256(manifest_path)
    ):
        raise ValueError("S3 output marker does not bind the requested manifest")
    manifest = _load_json(manifest_path)
    if manifest.get("format_version") != 1 or not isinstance(manifest.get("files"), dict):
        raise ValueError("S3 output manifest has an unsupported format")
    return manifest


def _download_manifest_file(
    s3_output_uri: str,
    root: Path,
    manifest: dict[str, Any],
    relative_path: str,
) -> Path:
    relative = Path(relative_path)
    if (
        relative.is_absolute()
        or relative.as_posix() != relative_path
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        raise ValueError(f"unsafe output path: {relative_path}")
    record = manifest["files"].get(relative_path)
    if not isinstance(record, dict):
        raise ValueError(f"output manifest does not declare {relative_path}")
    destination = root / relative
    if not destination.is_file():
        _download_file(
            f"{s3_output_uri.rstrip('/')}/{relative_path}",
            destination,
        )
    if destination.stat().st_size != record.get("size_bytes") or _sha256(destination) != record.get("sha256"):
        raise ValueError(f"downloaded output identity mismatch for {relative_path}")
    return destination


def _materialize_source_protocol(
    source_s3_output_uri: str,
    cache_dir: Path,
) -> tuple[Path, Path, dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=False)
    for name in ("S3_COMPLETE.json", "OUTPUT_MANIFEST.json"):
        _download_file(
            f"{source_s3_output_uri.rstrip('/')}/{name}",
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
    return split_manifest, tuned_ids, complete


def _materialize_generated_s3_output(
    s3_output_uri: str,
    cache_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    """Download and verify one complete WM exact-500 output, then rewrite paths."""

    s3_output_uri = _validate_s3_output_uri(s3_output_uri)
    cache_dir.mkdir(parents=True, exist_ok=False)
    _s3_download_directory(s3_output_uri, str(cache_dir))
    complete_path = cache_dir / "COMPLETE"
    manifest_path = cache_dir / "OUTPUT_MANIFEST"
    complete = _load_json(complete_path)
    manifest = _load_json(manifest_path)
    if (
        complete.get("schema_version") != 1
        or complete.get("s3_output_uri") != s3_output_uri
        or complete.get("episode_count") != EXPECTED_EPISODES
        or complete.get("output_manifest_uri") != f"{s3_output_uri}/OUTPUT_MANIFEST"
        or complete.get("output_manifest_sha256") != _sha256(manifest_path)
    ):
        raise ValueError("WM COMPLETE marker does not bind the requested exact500 output")
    objects = manifest.get("objects")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("s3_output_uri") != s3_output_uri
        or manifest.get("episode_count") != EXPECTED_EPISODES
        or not isinstance(objects, list)
    ):
        raise ValueError("WM OUTPUT_MANIFEST has an incompatible exact500 contract")
    run_identity = manifest.get("run_identity_sha256")
    if (
        not isinstance(run_identity, str)
        or len(run_identity) != 64
        or any(character not in "0123456789abcdef" for character in run_identity)
        or complete.get("run_identity_sha256") != run_identity
    ):
        raise ValueError("WM COMPLETE and OUTPUT_MANIFEST run identities differ")

    declared: dict[str, dict[str, Any]] = {}
    for record in objects:
        if not isinstance(record, dict) or set(record) != {
            "relative_path",
            "s3_uri",
            "sha256",
            "size_bytes",
        }:
            raise ValueError("WM OUTPUT_MANIFEST contains an invalid object record")
        relative_path = record["relative_path"]
        relative = Path(str(relative_path))
        if (
            not isinstance(relative_path, str)
            or relative.is_absolute()
            or relative.as_posix() != relative_path
            or any(part in {"", ".", ".."} for part in relative.parts)
            or relative_path in declared
            or record["s3_uri"] != f"{s3_output_uri}/{relative_path}"
        ):
            raise ValueError("WM OUTPUT_MANIFEST contains an unsafe object identity")
        path = cache_dir / relative
        if not path.is_file() or path.stat().st_size != record["size_bytes"] or _sha256(path) != record["sha256"]:
            raise ValueError(f"WM S3 object identity mismatch for {relative_path}")
        declared[relative_path] = record
    actual_files = {path.relative_to(cache_dir).as_posix() for path in cache_dir.rglob("*") if path.is_file()}
    expected_files = {*declared, "OUTPUT_MANIFEST", "COMPLETE"}
    if actual_files != expected_files:
        raise ValueError("WM downloaded output inventory differs from OUTPUT_MANIFEST")

    source_manifest = cache_dir / "video_manifest.jsonl"
    if "video_manifest.jsonl" not in declared or _sha256(source_manifest) != manifest.get("video_manifest_sha256"):
        raise ValueError("WM video manifest identity mismatch")
    rows = _load_jsonl(source_manifest)
    if len(rows) != EXPECTED_EPISODES or [int(row.get("episode_index", -1)) for row in rows] != EXPECTED_EPISODE_IDS:
        raise ValueError("WM video manifest is not exact episodes 2000..2499")
    materialized_rows: list[dict[str, Any]] = []
    for row in rows:
        episode_index = int(row["episode_index"])
        updated = dict(row)
        for view in ("front", "wrist"):
            relative_path = f"episodes/episode_{episode_index:06d}/{view}.mp4"
            record = declared.get(relative_path)
            path = (cache_dir / relative_path).resolve()
            if record is None or row.get(f"{view}_sha256") != record.get("sha256") or not path.is_file():
                raise ValueError(f"WM manifest and object identity differ for episode {episode_index} {view}")
            updated[f"{view}_path"] = str(path)
        materialized_rows.append(updated)
    materialized_manifest = cache_dir / "materialized_video_manifest.jsonl"
    _write_jsonl(materialized_manifest, materialized_rows)
    return materialized_manifest, {
        "kind": "verified_s3_wm_output",
        "s3_output_uri": s3_output_uri,
        "complete_sha256": _sha256(complete_path),
        "output_manifest_sha256": _sha256(manifest_path),
        "source_video_manifest_sha256": _sha256(source_manifest),
        "scoring_video_manifest_sha256": _sha256(materialized_manifest),
        "episodes": EXPECTED_EPISODES,
        "run_identity_sha256": run_identity,
    }


def _actual_runtime_provenance() -> dict[str, str]:
    import av
    import transformers

    return {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "av": av.__version__,
        "python_prefix": str(Path(sys.prefix).resolve()),
    }


def _validate_runtime_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    expected = provenance.get("runtime_provenance")
    packages = ("python", "torch", "transformers", "av")
    if not isinstance(expected, dict) or any(
        not isinstance(expected.get(package), str) or not expected[package] for package in packages
    ):
        raise ValueError("deployment artifact has incomplete runtime provenance")
    actual = _actual_runtime_provenance()
    for package in packages:
        if actual[package] != expected[package]:
            raise RuntimeError(f"RM scoring {package} {actual[package]} does not match deployment {expected[package]}")
    return {
        "expected_deployment_runtime": {package: expected[package] for package in packages},
        "actual_scoring_runtime": actual,
    }


def _validate_deployment_contract(
    payload: dict[str, Any],
    deployment_complete: dict[str, Any],
    provenance: dict[str, Any],
) -> tuple[dict[str, Any], int, float, int]:
    if payload.get("format_version") != 1:
        raise ValueError("deployment checkpoint format is unsupported")
    metadata = payload.get("metadata", {})
    contract = payload.get("contract", {})
    if (
        metadata.get("checkpoint_role") != "deployment_final"
        or metadata.get("deployment_approved") is not True
        or metadata.get("train_episode_indices") != list(range(2000))
        or metadata.get("excluded_episode_indices") != EXPECTED_EPISODE_IDS
    ):
        raise ValueError("deployment checkpoint has the wrong training identity")
    top_k = contract.get("online_episode_aggregator_k")
    threshold = float(contract.get("threshold", math.nan))
    delivery_stride = contract.get("reward_delivery_stride")
    if (
        contract.get("input_views") != ["front", "wrist"]
        or contract.get("fps") != 20
        or contract.get("num_frames") != 8
        or contract.get("window_stride") != 4
        or contract.get("min_end_exclusive") != 64
        or contract.get("sparse_reward_event") != RUNNING_TOP_K_MEAN_EVENT
        or contract.get("online_episode_aggregator") != "running_top_k_mean"
        or not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 2
        or contract.get("online_episode_aggregator_min_observations") != top_k
        or contract.get("online_episode_state") != ["observed_window_count", "top_k_scores", "latched"]
        or contract.get("online_future_information") is not False
        or not math.isfinite(threshold)
        or not 0.0 <= threshold <= 1.0
        or delivery_stride != 16
    ):
        raise ValueError("deployment checkpoint online reward contract is incompatible")
    if (
        float(deployment_complete.get("deployment_threshold", math.nan)) != threshold
        or deployment_complete.get("reward_delivery_stride") != delivery_stride
        or float(provenance.get("deployment_threshold", math.nan)) != threshold
        or provenance.get("reward_delivery_stride") != delivery_stride
    ):
        raise ValueError("deployment artifact and checkpoint contracts disagree")
    return metadata, top_k, threshold, delivery_stride


def _validate_exact_split(
    split_manifest: Path,
    tuned_ids_path: Path,
    metadata: dict[str, Any],
) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
    records, _ = read_split_manifest(split_manifest)
    if [record.episode_index for record in records] != list(range(2500)):
        raise ValueError("source split is not exact Panda episodes 0..2499")
    tuned_ids = _load_json(tuned_ids_path)
    if tuned_ids != EXPECTED_EPISODE_IDS:
        raise ValueError("source tuned-val identities are not exact episodes 2000..2499")
    if metadata.get("split_manifest_sha256") != _sha256(split_manifest):
        raise ValueError("deployment checkpoint does not match the source split manifest")
    if metadata.get("excluded_episode_indices_sha256") != _sha256(tuned_ids_path):
        raise ValueError("deployment checkpoint does not match tuned-val identity bytes")
    return records, records[2000:2500]


def _prediction_flips(
    generated_rows: Sequence[dict[str, Any]],
    real_rows: Sequence[dict[str, Any]],
    *,
    threshold: float,
) -> dict[str, Any]:
    generated = {int(row["episode_index"]): row for row in generated_rows}
    real = {int(row["episode_index"]): row for row in real_rows}
    if set(generated) != set(real):
        raise ValueError("generated and real episode identities differ")

    def count(ids: Sequence[int]) -> dict[str, int]:
        values: defaultdict[str, int] = defaultdict(int)
        for episode_id in ids:
            label = int(generated[episode_id]["label"])
            generated_prediction = int(float(generated[episode_id]["score"]) >= threshold)
            real_prediction = int(float(real[episode_id]["score"]) >= threshold)
            if generated_prediction == real_prediction:
                values[f"unchanged_prediction_{real_prediction}"] += 1
            else:
                values[f"real_prediction_{real_prediction}_to_generated_{generated_prediction}"] += 1
                values["total_prediction_flips"] += 1
            real_correct = real_prediction == label
            generated_correct = generated_prediction == label
            if real_correct and generated_correct:
                values["both_correct"] += 1
            elif real_correct:
                values["real_correct_generated_incorrect"] += 1
            elif generated_correct:
                values["real_incorrect_generated_correct"] += 1
            else:
                values["both_incorrect"] += 1
        return {
            "count": len(ids),
            "total_prediction_flips": values["total_prediction_flips"],
            "real_prediction_0_to_generated_1": values["real_prediction_0_to_generated_1"],
            "real_prediction_1_to_generated_0": values["real_prediction_1_to_generated_0"],
            "unchanged_prediction_0": values["unchanged_prediction_0"],
            "unchanged_prediction_1": values["unchanged_prediction_1"],
            "both_correct": values["both_correct"],
            "real_correct_generated_incorrect": values["real_correct_generated_incorrect"],
            "real_incorrect_generated_correct": values["real_incorrect_generated_correct"],
            "both_incorrect": values["both_incorrect"],
        }

    all_ids = sorted(generated)
    by_task: dict[int, list[int]] = defaultdict(list)
    for episode_id in all_ids:
        by_task[int(generated[episode_id]["task_id"])].append(episode_id)
    return {
        "overall": count(all_ids),
        "per_task": {str(task_id): count(ids) for task_id, ids in sorted(by_task.items())},
    }


def main() -> None:
    args = parse_args()
    if args.nproc_per_node <= 0:
        raise ValueError("nproc must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")

    output_dir = Path(args.output_dir).resolve()
    _require_node_local(output_dir, name="output-dir")
    if output_dir.exists():
        raise FileExistsError(output_dir)
    deployment_uri = args.deployment_s3_output_uri.rstrip("/")
    if not deployment_uri.startswith("s3://"):
        raise ValueError("deployment-s3-output-uri must use s3://")
    s3_output_uri = _validate_s3_output_uri(args.s3_output_uri)
    _require_empty_s3_prefix(s3_output_uri)

    with tempfile.TemporaryDirectory(prefix="panda-rm-deployment-score-", dir="/tmp") as temp:
        cache_root = Path(temp)
        video_manifest, generated_input = _materialize_generated_s3_output(
            args.generated_s3_output_uri,
            cache_root / "generated",
        )
        deployment_cache = cache_root / "deployment"
        checkpoint, provenance = materialize_deployment_checkpoint(
            deployment_uri,
            deployment_cache,
        )
        _verified_output_manifest(
            deployment_cache,
            deployment_uri,
        )
        deployment_complete = _load_json(deployment_cache / "complete.json")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata, top_k, threshold, delivery_stride = _validate_deployment_contract(
            payload,
            deployment_complete,
            provenance,
        )
        runtime_provenance = _validate_runtime_provenance(provenance)
        source_uri = str(deployment_complete.get("source_s3_output_uri", ""))
        if not source_uri.startswith("s3://"):
            raise ValueError("deployment artifact has no valid source RM trial URI")
        split_manifest, tuned_ids_path, source_complete = _materialize_source_protocol(
            source_uri,
            cache_root / "source",
        )
        records, source_tuned_records = _validate_exact_split(
            split_manifest,
            tuned_ids_path,
            metadata,
        )
        label_records, label_input = _load_label_records(
            args.label_manifest,
            source_tuned_records,
        )

        # Preflight exact identity and media declarations. Rank zero in evaluate
        # performs the full content-hash check before any model inference.
        replace_video_paths(
            label_records,
            video_manifest,
            verify_file_hashes=False,
        )
        raw_eval_dir = cache_root / "raw_window_eval"
        _torchrun(
            args.nproc_per_node,
            "wm_reward_model.evaluate",
            [
                "--split-manifest",
                str(split_manifest),
                "--episode-indices-file",
                str(tuned_ids_path),
                "--checkpoint",
                str(checkpoint),
                "--video-manifest",
                str(video_manifest),
                "--output-dir",
                str(raw_eval_dir),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
            ],
        )

        raw_episodes = _load_jsonl(raw_eval_dir / "episodes.jsonl")
        raw_windows = _load_jsonl(raw_eval_dir / "windows.jsonl")
        _validate_evaluation_rows(
            source_tuned_records,
            raw_episodes,
            raw_windows,
        )
        _validate_window_scores(raw_windows, name="generated-video raw windows")
        raw_summary = _load_json(raw_eval_dir / "metrics.json")
        if (
            raw_summary.get("selection") != "deployment_calibration_generated_video"
            or raw_summary.get("split_manifest", {}).get("sha256") != _sha256(split_manifest)
            or raw_summary.get("checkpoint", {}).get("sha256") != provenance["checkpoint_sha256"]
            or raw_summary.get("video_manifest", {}).get("sha256") != _sha256(video_manifest)
            or float(raw_summary.get("threshold", math.nan)) != threshold
            or raw_summary.get("checkpoint_contract") != payload["contract"]
        ):
            raise ValueError("raw generated-video evaluation changed an input identity")

        current_label_windows = _relabel_window_rows(raw_windows, label_records)
        generated_episodes, online_trace = running_top_k_mean_rows(
            current_label_windows,
            top_k=top_k,
        )
        for row in generated_episodes:
            row["selection"] = "deployment_exact500_generated_video_fixed_online_contract"
        _validate_episode_rows(
            label_records,
            generated_episodes,
            name="deployment generated-video episodes",
        )
        generated_metrics = metrics_with_tasks(
            generated_episodes,
            threshold=threshold,
        )
        generated_temporal = sparse_reward_metrics_with_tasks(
            online_trace,
            threshold=threshold,
            reward_delivery_stride=delivery_stride,
        )
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_jsonl(output_dir / "episodes.jsonl", generated_episodes)
        _write_jsonl(output_dir / "windows.jsonl", current_label_windows)
        _write_jsonl(output_dir / "online_trace.jsonl", online_trace)

        summary = {
            "protocol": PROTOCOL,
            "episodes": EXPECTED_EPISODES,
            "threshold": threshold,
            "threshold_selection": ("read_only_from_deployment_checkpoint_no_generated_video_tuning"),
            "online_contract": payload["contract"],
            "runtime_provenance": runtime_provenance,
            "interpretation": {
                "primary_metric_scope": (
                    "composite_wm_fidelity_x_deployment_rm_discrimination_against_current_label_manifest"
                ),
                "independent_rm_accuracy": False,
                "generated_video_threshold_tuned": False,
                "reporting_warning": (
                    "Generated-video F1 is a composite WM x RM metric and must not "
                    "be reported as an independent reward-model test estimate."
                ),
                "rm_tuning_disclosure": (
                    "The deployment RM aggregator and threshold were selected by "
                    "an older dataset. This run fixes those deployment values and "
                    "does not retune them on the current label manifest."
                ),
                "temporal_metric_scope": ("generated_video_scores_aligned_to_current_label_manifest_first_success"),
                "source_split_label_usage": ("checkpoint_identity_validation_only_not_metric_ground_truth"),
            },
            "inputs": {
                "deployment_s3_output_uri": deployment_uri,
                "deployment_checkpoint": {
                    "relative_path": provenance["checkpoint_relative_path"],
                    "sha256": provenance["checkpoint_sha256"],
                },
                "source_trial_s3_output_uri": source_uri,
                "source_trial_protocol": source_complete.get("protocol"),
                "split_manifest": {
                    "sha256": _sha256(split_manifest),
                    "episodes": len(records),
                },
                "tuned_val_episode_indices": {
                    "sha256": _sha256(tuned_ids_path),
                    "episode_start": EXPECTED_EPISODE_IDS[0],
                    "episode_end_exclusive": EXPECTED_EPISODE_IDS[-1] + 1,
                },
                "label_manifest": label_input,
                "generated_video_manifest": {
                    **generated_input,
                },
            },
            "generated_video_episode_metrics": generated_metrics,
            "generated_video_confusion_counts": _confusion_counts(generated_metrics),
            "generated_video_reference_timing_sparse_reward_metrics": (generated_temporal),
        }
        metrics_path = output_dir / "metrics.json"
        _write_json(metrics_path, summary)
        _write_json(
            output_dir / "complete.json",
            {
                "status": "complete",
                "protocol": PROTOCOL,
                "episodes": EXPECTED_EPISODES,
                "threshold": threshold,
                "deployment_checkpoint_sha256": provenance["checkpoint_sha256"],
                "label_manifest_sha256": label_input["sha256"],
                "generated_video_source_manifest_sha256": generated_input["source_video_manifest_sha256"],
                "generated_video_scoring_manifest_sha256": _sha256(video_manifest),
                "metrics_sha256": _sha256(metrics_path),
                "s3_output_uri": s3_output_uri,
            },
        )

    _publish_output_to_s3(
        output_dir,
        s3_output_uri,
        protocol=PROTOCOL,
        episode_count=EXPECTED_EPISODES,
    )
    print(
        json.dumps(generated_metrics["overall"], sort_keys=True),
        flush=True,
    )


if __name__ == "__main__":
    main()
