"""Score a full generated-video manifest with leakage-safe OOF RM checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import torch

from wm_reward_model.crossfit import (
    S3_VERIFY_ATTEMPTS,
    S3_VERIFY_DELAY_SECONDS,
    _require_empty_s3_prefix,
    _s3_copy_file,
    _s3_download_directory,
    _s3_upload_directory,
    _validate_evaluation_rows,
    _verify_s3_directory,
)
from wm_reward_model.data import EpisodeRecord, read_split_manifest, replace_video_paths
from wm_reward_model.metrics import metrics_with_tasks, sparse_reward_metrics

NUM_FOLDS = 3
EXPECTED_EPISODES = 500
FIXED_THRESHOLD = 0.5
OUTPUT_MANIFEST_NAME = "OUTPUT_MANIFEST"
COMPLETE_MARKER_NAME = "COMPLETE"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Score one strict 500-episode generated-video manifest with the "
            "corresponding three OOF reward-model checkpoints."
        )
    )
    parser.add_argument("--crossfit-output-dir", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--video-manifest", required=True)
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


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def _write_json(path: str | Path, payload: object) -> None:
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_jsonl(path: str | Path, rows: Sequence[dict[str, Any]]) -> None:
    with Path(path).open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _validate_s3_output_uri(uri: str) -> str:
    if uri != uri.strip() or uri.endswith("/"):
        raise ValueError(
            "s3_output_uri must be an exact prefix without a trailing slash"
        )
    parsed = urlsplit(uri)
    prefix = parsed.path.lstrip("/")
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not prefix
        or parsed.query
        or parsed.fragment
        or "@" in parsed.netloc
        or ":" in parsed.netloc
        or "\\" in uri
        or "//" in prefix
        or any(part in {"", ".", ".."} for part in prefix.split("/"))
    ):
        raise ValueError(
            "s3_output_uri must be an exact non-root s3://bucket/prefix URI"
        )
    return uri


def _build_output_manifest(
    output_dir: Path,
    *,
    s3_output_uri: str,
    protocol: str,
    episode_count: int,
) -> dict[str, Any]:
    objects = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        relative_path = path.relative_to(output_dir).as_posix()
        if relative_path in {OUTPUT_MANIFEST_NAME, COMPLETE_MARKER_NAME}:
            continue
        objects.append(
            {
                "relative_path": relative_path,
                "s3_uri": f"{s3_output_uri}/{relative_path}",
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    if not objects:
        raise ValueError("cannot publish an empty generated-video scoring output")
    return {
        "schema_version": 1,
        "s3_output_uri": s3_output_uri,
        "protocol": protocol,
        "episode_count": episode_count,
        "objects": objects,
    }


def _validate_output_copy(
    root: Path,
    *,
    expected_manifest_bytes: bytes,
    expected_complete_bytes: bytes | None,
) -> None:
    manifest_path = root / OUTPUT_MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.read_bytes() != expected_manifest_bytes:
        raise ValueError("OUTPUT_MANIFEST identity mismatch")
    manifest = json.loads(expected_manifest_bytes)
    if manifest.get("schema_version") != 1 or not isinstance(
        manifest.get("objects"), list
    ):
        raise ValueError("OUTPUT_MANIFEST has an unsupported format")

    expected_files = {OUTPUT_MANIFEST_NAME}
    declared_paths: set[str] = set()
    prefix = str(manifest.get("s3_output_uri"))
    for row in manifest["objects"]:
        if not isinstance(row, dict) or set(row) != {
            "relative_path",
            "s3_uri",
            "sha256",
            "size_bytes",
        }:
            raise ValueError("OUTPUT_MANIFEST contains an invalid object record")
        relative_path = row["relative_path"]
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or Path(relative_path).is_absolute()
            or Path(relative_path).as_posix() != relative_path
            or any(part in {"", ".", ".."} for part in relative_path.split("/"))
            or relative_path in {OUTPUT_MANIFEST_NAME, COMPLETE_MARKER_NAME}
        ):
            raise ValueError("OUTPUT_MANIFEST contains an unsafe relative path")
        if relative_path in declared_paths:
            raise ValueError(f"duplicate OUTPUT_MANIFEST path: {relative_path}")
        declared_paths.add(relative_path)
        if row["s3_uri"] != f"{prefix}/{relative_path}":
            raise ValueError(f"incorrect S3 object URI for {relative_path}")
        expected_sha256 = row["sha256"]
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise ValueError(f"invalid SHA-256 for {relative_path}")
        path = root / relative_path
        if not path.is_file():
            raise ValueError(f"output inventory is missing {relative_path}")
        if path.stat().st_size != row["size_bytes"]:
            raise ValueError(f"output size mismatch for {relative_path}")
        if _sha256(path) != expected_sha256:
            raise ValueError(f"output SHA-256 mismatch for {relative_path}")
        expected_files.add(relative_path)

    complete_path = root / COMPLETE_MARKER_NAME
    if expected_complete_bytes is None:
        if complete_path.exists():
            raise ValueError("COMPLETE must not exist before payload verification")
    else:
        if not complete_path.is_file() or complete_path.read_bytes() != expected_complete_bytes:
            raise ValueError("COMPLETE identity mismatch")
        expected_files.add(COMPLETE_MARKER_NAME)

    actual_files = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
    }
    if actual_files != expected_files:
        raise ValueError(
            "output inventory mismatch: "
            f"missing={sorted(expected_files - actual_files)}, "
            f"extra={sorted(actual_files - expected_files)}"
        )


def _verify_s3_hash_inventory(
    s3_output_uri: str,
    *,
    expected_manifest_bytes: bytes,
    expected_complete_bytes: bytes | None,
) -> None:
    attempts = S3_VERIFY_ATTEMPTS if expected_complete_bytes is not None else 1
    for attempt in range(attempts):
        with tempfile.TemporaryDirectory(
            prefix="panda-rm-generated-s3-audit-"
        ) as temp:
            audit_dir = Path(temp)
            _s3_download_directory(s3_output_uri, str(audit_dir))
            complete_is_delayed = (
                expected_complete_bytes is not None
                and not (audit_dir / COMPLETE_MARKER_NAME).exists()
                and attempt + 1 < attempts
            )
            if not complete_is_delayed:
                _validate_output_copy(
                    audit_dir,
                    expected_manifest_bytes=expected_manifest_bytes,
                    expected_complete_bytes=expected_complete_bytes,
                )
                return
        if complete_is_delayed:
            time.sleep(S3_VERIFY_DELAY_SECONDS)


def _publish_output_to_s3(
    output_dir: Path,
    s3_output_uri: str,
    *,
    protocol: str,
    episode_count: int,
) -> dict[str, Any]:
    """Publish a fully verified output to an empty exact prefix, marker last."""

    s3_output_uri = _validate_s3_output_uri(s3_output_uri)
    _require_empty_s3_prefix(s3_output_uri)
    for name in (OUTPUT_MANIFEST_NAME, COMPLETE_MARKER_NAME):
        if (output_dir / name).exists():
            raise FileExistsError(output_dir / name)

    manifest = _build_output_manifest(
        output_dir,
        s3_output_uri=s3_output_uri,
        protocol=protocol,
        episode_count=episode_count,
    )
    manifest_path = output_dir / OUTPUT_MANIFEST_NAME
    _write_json(manifest_path, manifest)
    manifest_bytes = manifest_path.read_bytes()
    _validate_output_copy(
        output_dir,
        expected_manifest_bytes=manifest_bytes,
        expected_complete_bytes=None,
    )

    _s3_upload_directory(str(output_dir), s3_output_uri)
    _verify_s3_directory(output_dir, s3_output_uri)
    _verify_s3_hash_inventory(
        s3_output_uri,
        expected_manifest_bytes=manifest_bytes,
        expected_complete_bytes=None,
    )

    marker = {
        "schema_version": 1,
        "status": "complete",
        "protocol": protocol,
        "episode_count": episode_count,
        "s3_output_uri": s3_output_uri,
        "output_manifest_uri": f"{s3_output_uri}/{OUTPUT_MANIFEST_NAME}",
        "output_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    marker_path = output_dir / COMPLETE_MARKER_NAME
    marker_bytes = (json.dumps(marker, indent=2, sort_keys=True) + "\n").encode()
    with tempfile.TemporaryDirectory(prefix="panda-rm-generated-marker-") as temp:
        upload_marker_path = Path(temp) / COMPLETE_MARKER_NAME
        upload_marker_path.write_bytes(marker_bytes)
        _s3_copy_file(
            upload_marker_path.as_posix(),
            f"{s3_output_uri}/{COMPLETE_MARKER_NAME}",
        )
    _verify_s3_hash_inventory(
        s3_output_uri,
        expected_manifest_bytes=manifest_bytes,
        expected_complete_bytes=marker_bytes,
    )
    marker_path.write_bytes(marker_bytes)
    _validate_output_copy(
        output_dir,
        expected_manifest_bytes=manifest_bytes,
        expected_complete_bytes=marker_bytes,
    )
    _verify_s3_directory(output_dir, s3_output_uri)
    return marker


def _torchrun(nproc: int, module: str, arguments: list[str]) -> None:
    if nproc <= 0:
        raise ValueError("nproc must be positive")
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={nproc}",
        "-m",
        module,
        *arguments,
    ]
    print(json.dumps({"command": command}), flush=True)
    subprocess.run(command, check=True)


def _validate_split(
    records: Sequence[EpisodeRecord], assignments: dict[int, int]
) -> None:
    episode_ids = [record.episode_index for record in records]
    if len(records) != EXPECTED_EPISODES:
        raise ValueError(
            f"expected exactly {EXPECTED_EPISODES} split episodes, got {len(records)}"
        )
    if len(set(episode_ids)) != EXPECTED_EPISODES:
        raise ValueError("split manifest episode identities are not unique")
    if set(assignments) != set(episode_ids):
        raise ValueError("split assignments do not exactly match episode identities")
    folds = {int(assignments[episode_id]) for episode_id in episode_ids}
    if folds != set(range(NUM_FOLDS)):
        raise ValueError(f"split folds must be exactly {list(range(NUM_FOLDS))}")
    for fold in range(NUM_FOLDS):
        if not any(assignments[episode_id] == fold for episode_id in episode_ids):
            raise ValueError(f"fold {fold} is empty")


def _load_and_validate_master_manifest(
    records: Sequence[EpisodeRecord], manifest_path: str | Path
) -> dict[int, dict[str, Any]]:
    """Validate the complete manifest once before deriving fold manifests."""

    replace_video_paths(records, manifest_path, verify_file_hashes=True)
    rows = _load_jsonl(manifest_path)
    by_episode = {int(row["episode_index"]): row for row in rows}
    if len(rows) != len(records) or len(by_episode) != len(records):
        raise ValueError("master video manifest must have one row per split episode")
    return by_episode


def _validate_crossfit_output(
    crossfit_output_dir: Path,
    split_manifest: Path,
) -> tuple[list[dict[str, Any]], str]:
    complete_path = crossfit_output_dir / "complete.json"
    complete = _load_json(complete_path)
    if complete.get("status") != "complete":
        raise ValueError("RM crossfit output is not complete")
    if int(complete.get("folds", -1)) != NUM_FOLDS:
        raise ValueError(f"RM crossfit output must contain {NUM_FOLDS} folds")
    if complete.get("formal_rm_test") != "3_fold_oof_fixed_threshold_0.5":
        raise ValueError("RM crossfit output does not declare the fixed-0.5 OOF protocol")

    canonical_split = crossfit_output_dir / "split_manifest.json"
    split_sha = _sha256(split_manifest)
    if _sha256(canonical_split) != split_sha:
        raise ValueError("provided split manifest does not match the crossfit output")

    oof_metrics = _load_json(crossfit_output_dir / "oof_metrics.json")
    if float(oof_metrics.get("primary_threshold", math.nan)) != FIXED_THRESHOLD:
        raise ValueError("real-video OOF metrics were not produced at fixed threshold 0.5")
    real_oof_path = crossfit_output_dir / "oof_episodes.jsonl"
    return _load_jsonl(real_oof_path), _sha256(real_oof_path)


def _validate_checkpoint(
    checkpoint_path: Path,
    *,
    fold: int,
    split_sha256: str,
) -> str:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported checkpoint format for fold {fold}")
    contract = payload.get("contract")
    if not isinstance(contract, dict) or float(
        contract.get("threshold", math.nan)
    ) != FIXED_THRESHOLD:
        raise ValueError(f"fold {fold} checkpoint contract threshold must be exactly 0.5")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"fold {fold} checkpoint has no metadata")
    if metadata.get("held_out_fold") != fold:
        raise ValueError(f"fold {fold} checkpoint identity does not match its directory")
    if metadata.get("split_manifest_sha256") != split_sha256:
        raise ValueError(f"fold {fold} checkpoint does not match the split manifest")
    return _sha256(checkpoint_path)


def _validate_episode_rows(
    records: Sequence[EpisodeRecord], rows: Sequence[dict[str, Any]], *, name: str
) -> None:
    expected = {record.episode_index: record for record in records}
    ids = [int(row["episode_index"]) for row in rows]
    if len(rows) != len(expected) or len(set(ids)) != len(ids) or set(ids) != set(expected):
        raise ValueError(f"{name} does not contain each split episode exactly once")
    for row in rows:
        record = expected[int(row["episode_index"])]
        score = float(row["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"{name} contains an invalid probability score")
        if int(row["task_id"]) != record.task_id or int(row["label"]) != int(
            record.is_success
        ):
            raise ValueError(f"{name} metadata changed for episode {record.episode_index}")


def _validate_real_oof_fold_selections(
    rows: Sequence[dict[str, Any]], assignments: dict[int, int]
) -> None:
    for row in rows:
        episode_index = int(row["episode_index"])
        expected = f"fold_{assignments[episode_index]}"
        if row.get("selection") != expected:
            raise ValueError(
                f"real-video OOF episode {episode_index} has selection "
                f"{row.get('selection')!r}, expected {expected!r}"
            )


def _validate_window_scores(rows: Sequence[dict[str, Any]], *, name: str) -> None:
    for row in rows:
        score = float(row["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"{name} contains an invalid probability score")


def _validate_fold_evaluation_summary(
    summary: dict[str, Any],
    *,
    split_sha256: str,
    checkpoint_sha256: str,
    video_manifest_sha256: str,
) -> None:
    if float(summary.get("threshold", math.nan)) != FIXED_THRESHOLD:
        raise ValueError("generated-video fold evaluation did not use threshold 0.5")
    contract = summary.get("checkpoint_contract", {})
    if float(contract.get("threshold", math.nan)) != FIXED_THRESHOLD:
        raise ValueError("generated-video fold checkpoint contract is not fixed at 0.5")
    if summary.get("split_manifest", {}).get("sha256") != split_sha256:
        raise ValueError("generated-video fold output changed split identity")
    if summary.get("checkpoint", {}).get("sha256") != checkpoint_sha256:
        raise ValueError("generated-video fold output changed checkpoint identity")
    if summary.get("video_manifest", {}).get("sha256") != video_manifest_sha256:
        raise ValueError("generated-video fold output changed video-manifest identity")


def _confusion_counts(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("tp", "tn", "fp", "fn")
    return {
        "overall": {key: int(metrics["overall"][key]) for key in keys},
        "per_task": {
            task_id: {key: int(task_metrics[key]) for key in keys}
            for task_id, task_metrics in metrics["per_task"].items()
        },
    }


def _flip_counts(
    generated_rows: Sequence[dict[str, Any]],
    real_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    generated = {int(row["episode_index"]): row for row in generated_rows}
    real = {int(row["episode_index"]): row for row in real_rows}

    def count_for(ids: Sequence[int]) -> dict[str, int]:
        counts: defaultdict[str, int] = defaultdict(int)
        for episode_id in ids:
            generated_row = generated[episode_id]
            real_row = real[episode_id]
            label = int(generated_row["label"])
            generated_prediction = int(
                float(generated_row["score"]) >= FIXED_THRESHOLD
            )
            real_prediction = int(float(real_row["score"]) >= FIXED_THRESHOLD)
            if real_prediction == generated_prediction:
                counts[f"unchanged_prediction_{real_prediction}"] += 1
            else:
                counts[
                    f"real_prediction_{real_prediction}_to_generated_{generated_prediction}"
                ] += 1
                counts["total_prediction_flips"] += 1
            real_correct = real_prediction == label
            generated_correct = generated_prediction == label
            if real_correct and generated_correct:
                counts["both_correct"] += 1
            elif real_correct:
                counts["real_correct_generated_incorrect"] += 1
            elif generated_correct:
                counts["real_incorrect_generated_correct"] += 1
            else:
                counts["both_incorrect"] += 1
        result = {
            "count": len(ids),
            "total_prediction_flips": counts["total_prediction_flips"],
            "real_prediction_0_to_generated_1": counts[
                "real_prediction_0_to_generated_1"
            ],
            "real_prediction_1_to_generated_0": counts[
                "real_prediction_1_to_generated_0"
            ],
            "unchanged_prediction_0": counts["unchanged_prediction_0"],
            "unchanged_prediction_1": counts["unchanged_prediction_1"],
            "both_correct": counts["both_correct"],
            "real_correct_generated_incorrect": counts[
                "real_correct_generated_incorrect"
            ],
            "real_incorrect_generated_correct": counts[
                "real_incorrect_generated_correct"
            ],
            "both_incorrect": counts["both_incorrect"],
        }
        return result

    all_ids = sorted(generated)
    by_task: dict[int, list[int]] = defaultdict(list)
    for episode_id in all_ids:
        by_task[int(generated[episode_id]["task_id"])].append(episode_id)
    return {
        "overall": count_for(all_ids),
        "per_task": {
            str(task_id): count_for(ids) for task_id, ids in sorted(by_task.items())
        },
    }


def main() -> None:
    args = parse_args()
    if args.nproc_per_node <= 0:
        raise ValueError("nproc must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("num-workers must be non-negative")

    crossfit_output_dir = Path(args.crossfit_output_dir).resolve()
    split_manifest = Path(args.split_manifest).resolve()
    master_manifest = Path(args.video_manifest).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    s3_output_uri = _validate_s3_output_uri(args.s3_output_uri)
    _require_empty_s3_prefix(s3_output_uri)

    records, assignments = read_split_manifest(split_manifest)
    _validate_split(records, assignments)
    split_sha256 = _sha256(split_manifest)
    real_oof_rows, real_oof_sha256 = _validate_crossfit_output(
        crossfit_output_dir, split_manifest
    )
    _validate_episode_rows(records, real_oof_rows, name="real-video OOF episodes")
    _validate_real_oof_fold_selections(real_oof_rows, assignments)

    checkpoint_inputs: dict[int, dict[str, str]] = {}
    for fold in range(NUM_FOLDS):
        checkpoint_path = crossfit_output_dir / f"fold_{fold}" / "train" / "checkpoint.pt"
        checkpoint_inputs[fold] = {
            "path": str(checkpoint_path),
            "sha256": _validate_checkpoint(
                checkpoint_path, fold=fold, split_sha256=split_sha256
            ),
        }

    master_rows = _load_and_validate_master_manifest(records, master_manifest)
    master_sha256 = _sha256(master_manifest)

    output_dir.mkdir(parents=True, exist_ok=False)
    generated_episodes: list[dict[str, Any]] = []
    generated_windows: list[dict[str, Any]] = []
    fold_inputs: dict[str, Any] = {}
    for fold in range(NUM_FOLDS):
        fold_records = [
            record
            for record in records
            if int(assignments[record.episode_index]) == fold
        ]
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir()
        fold_manifest = fold_dir / "video_manifest.jsonl"
        _write_jsonl(
            fold_manifest,
            [master_rows[record.episode_index] for record in fold_records],
        )
        fold_manifest_sha256 = _sha256(fold_manifest)
        eval_dir = fold_dir / "eval"
        checkpoint_path = checkpoint_inputs[fold]["path"]
        _torchrun(
            args.nproc_per_node,
            "wm_reward_model.evaluate",
            [
                "--split-manifest",
                str(split_manifest),
                "--held-out-fold",
                str(fold),
                "--checkpoint",
                checkpoint_path,
                "--video-manifest",
                str(fold_manifest),
                "--output-dir",
                str(eval_dir),
                "--batch-size",
                str(args.batch_size),
                "--num-workers",
                str(args.num_workers),
            ],
        )

        fold_episodes = _load_jsonl(eval_dir / "episodes.jsonl")
        fold_windows = _load_jsonl(eval_dir / "windows.jsonl")
        _validate_evaluation_rows(fold_records, fold_episodes, fold_windows)
        _validate_episode_rows(
            fold_records, fold_episodes, name=f"fold {fold} generated-video episodes"
        )
        _validate_window_scores(
            fold_windows, name=f"fold {fold} generated-video windows"
        )
        expected_selection = f"fold_{fold}_generated_video"
        if {row.get("selection") for row in fold_episodes} != {expected_selection}:
            raise ValueError(f"fold {fold} output has the wrong generated-video selection")
        fold_summary = _load_json(eval_dir / "metrics.json")
        _validate_fold_evaluation_summary(
            fold_summary,
            split_sha256=split_sha256,
            checkpoint_sha256=checkpoint_inputs[fold]["sha256"],
            video_manifest_sha256=fold_manifest_sha256,
        )
        generated_episodes.extend(fold_episodes)
        generated_windows.extend(fold_windows)
        fold_inputs[str(fold)] = {
            "episodes": len(fold_records),
            "checkpoint": checkpoint_inputs[fold],
            "video_manifest": {
                "path": str(fold_manifest),
                "sha256": fold_manifest_sha256,
            },
        }

    generated_episodes.sort(key=lambda row: int(row["episode_index"]))
    generated_windows.sort(
        key=lambda row: (int(row["episode_index"]), int(row["end_exclusive"]))
    )
    _validate_evaluation_rows(records, generated_episodes, generated_windows)
    _validate_episode_rows(
        records, generated_episodes, name="aggregated generated-video episodes"
    )
    _validate_window_scores(
        generated_windows, name="aggregated generated-video windows"
    )
    _write_jsonl(output_dir / "episodes.jsonl", generated_episodes)
    _write_jsonl(output_dir / "windows.jsonl", generated_windows)

    episode_metrics = metrics_with_tasks(
        generated_episodes, threshold=FIXED_THRESHOLD
    )
    temporal_metrics = sparse_reward_metrics(
        generated_windows, threshold=FIXED_THRESHOLD
    )
    summary = {
        "protocol": "3_fold_oof_generated_video_fixed_threshold_0.5",
        "episodes": EXPECTED_EPISODES,
        "threshold": FIXED_THRESHOLD,
        "interpretation": {
            "primary_metric_scope": (
                "composite_wm_fidelity_x_rm_discrimination_against_reference_labels"
            ),
            "independent_rm_accuracy": False,
            "reporting_warning": (
                "Generated-video F1 must not be reported as independent RM accuracy."
            ),
            "temporal_metric_scope": (
                "reference_timing_aligned_to_real_trajectory_first_success"
            ),
        },
        "inputs": {
            "crossfit_output_dir": str(crossfit_output_dir),
            "split_manifest": {
                "path": str(split_manifest),
                "sha256": split_sha256,
            },
            "master_video_manifest": {
                "path": str(master_manifest),
                "sha256": master_sha256,
                "episodes": EXPECTED_EPISODES,
            },
            "real_oof_episodes": {
                "path": str(crossfit_output_dir / "oof_episodes.jsonl"),
                "sha256": real_oof_sha256,
            },
            "folds": fold_inputs,
        },
        "episode_metrics": episode_metrics,
        "confusion_counts": _confusion_counts(episode_metrics),
        "prediction_flip_counts_vs_real_video_oof": _flip_counts(
            generated_episodes, real_oof_rows
        ),
        "reference_timing_aligned_sparse_reward_metrics": temporal_metrics,
    }
    metrics_path = output_dir / "metrics.json"
    _write_json(metrics_path, summary)
    _write_json(
        output_dir / "complete.json",
        {
            "status": "complete",
            "protocol": summary["protocol"],
            "episodes": EXPECTED_EPISODES,
            "master_video_manifest_sha256": master_sha256,
            "metrics_sha256": _sha256(metrics_path),
            "s3_output_uri": s3_output_uri,
        },
    )
    _publish_output_to_s3(
        output_dir,
        s3_output_uri,
        protocol=summary["protocol"],
        episode_count=EXPECTED_EPISODES,
    )
    print(json.dumps(episode_metrics["overall"], sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
