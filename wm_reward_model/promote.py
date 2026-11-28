"""Promote a gate-passing tuned-val trial into a service deployment artifact."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from wm_reward_model.crossfit import (
    DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    _publish_deployment_checkpoint,
    _runtime_provenance,
    _s3_download_directory,
    _sha256,
    _write_json,
)
from wm_reward_model.data import read_split_manifest
from wm_reward_model.fast_s3_publish import WORKER_CANDIDATES, prepare_candidate_prefix
from wm_reward_model.train_val import (
    GATE_MACRO_F1,
    PROTOCOL,
    TRAIN_EPISODES,
    TUNED_VAL_EPISODES,
    _publish_complete_output,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-s3-output-uri", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--s3-output-uri", required=True)
    parser.add_argument(
        "--s3-workers", type=int, choices=WORKER_CANDIDATES, required=True
    )
    parser.add_argument("--s3-require-sha256-readback", action="store_true")
    parser.add_argument("--expected-torch-version")
    parser.add_argument("--expected-transformers-version")
    parser.add_argument("--expected-av-version")
    parser.add_argument("--require-attempt-runtime", action="store_true")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _verify_downloaded_trial(
    root: Path,
    source_uri: str,
    *,
    require_source_gate: bool = True,
) -> dict[str, Any]:
    marker_path = root / "S3_COMPLETE.json"
    manifest_path = root / "OUTPUT_MANIFEST.json"
    complete_path = root / "complete.json"
    metrics_path = root / "tuned_val_metrics.json"
    tuned_val_path = root / "tuned_val_episode_indices.json"
    candidate_path = root / "train" / "checkpoint.pt"
    split_manifest_path = root / "split_manifest.json"
    episodes_path = root / "tuned_val_eval" / "episodes.jsonl"
    windows_path = root / "tuned_val_eval" / "windows.jsonl"
    for path in (
        marker_path,
        manifest_path,
        complete_path,
        metrics_path,
        tuned_val_path,
        candidate_path,
        split_manifest_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    marker = _load_json(marker_path)
    if (
        marker.get("status") != "complete"
        or marker.get("s3_output_uri") != source_uri.rstrip("/")
        or marker.get("output_manifest_sha256") != _sha256(manifest_path)
    ):
        raise ValueError("source trial completion marker is invalid")
    manifest = _load_json(manifest_path)
    files = manifest.get("files")
    if manifest.get("format_version") != 1 or not isinstance(files, dict):
        raise ValueError("source trial output manifest is invalid")
    actual_names = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in {"OUTPUT_MANIFEST.json", "S3_COMPLETE.json"}
    }
    if set(files) != actual_names:
        raise ValueError("source trial output inventory does not match its manifest")
    for name, record in files.items():
        path = root / name
        if (
            not isinstance(record, dict)
            or record.get("sha256") != _sha256(path)
            or record.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"source trial file identity mismatch: {name}")

    complete = _load_json(complete_path)
    metrics = _load_json(metrics_path)
    overall = metrics.get("episode_metrics", {}).get("overall", {})
    if (
        complete.get("status") != "complete"
        or complete.get("protocol") != PROTOCOL
    ):
        raise ValueError("source trial does not use the exact 2000/500 protocol")
    if require_source_gate and (
        complete.get("gate_passed") is not True
        or metrics.get("gate", {}).get("passed") is not True
        or float(overall.get("macro_f1", -1.0)) <= GATE_MACRO_F1
    ):
        raise ValueError(
            "source trial did not pass the strict tuned-val macro-F1 gate"
        )
    if complete.get("deployment_checkpoint") is not None:
        raise ValueError("source trial is already a deployment artifact")
    deployment_selection = metrics.get("deployment_sparse_threshold_selection")
    if require_source_gate and not isinstance(deployment_selection, dict):
        raise ValueError("source trial has no calibrated sparse deployment threshold")
    tuned_val_ids = json.loads(tuned_val_path.read_text())
    records, assignments = read_split_manifest(split_manifest_path)
    expected_tuned_val_ids = sorted(
        record.episode_index
        for record in records
        if assignments[record.episode_index] == 1
    )
    expected_train_ids = sorted(
        record.episode_index
        for record in records
        if assignments[record.episode_index] == 0
    )
    if (
        len(expected_train_ids) != TRAIN_EPISODES
        or len(expected_tuned_val_ids) != TUNED_VAL_EPISODES
        or tuned_val_ids != expected_tuned_val_ids
    ):
        raise ValueError("source trial tuned-val identities are not the exact replica split")
    return {
        "complete": complete,
        "metrics": metrics,
        "candidate_path": candidate_path,
        "tuned_val_path": tuned_val_path,
        "split_manifest_path": split_manifest_path,
        "episodes_path": episodes_path,
        "windows_path": windows_path,
        "deployment_selection": deployment_selection,
        "output_manifest_sha256": _sha256(manifest_path),
    }


def main() -> None:
    args = parse_args()
    runtime = _runtime_provenance(args)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(
        output_dir / "RUNNING.json",
        {
            "status": "running",
            "s3_output_uri": args.s3_output_uri.rstrip("/"),
            "s3_workers": args.s3_workers,
            "s3_require_sha256_readback": args.s3_require_sha256_readback,
        },
    )
    prepare_candidate_prefix(
        output_dir / "RUNNING.json",
        args.s3_output_uri,
    )

    with tempfile.TemporaryDirectory(prefix="panda-rm-gate-trial-") as source_dir:
        source_root = Path(source_dir)
        _s3_download_directory(args.source_s3_output_uri, str(source_root))
        source = _verify_downloaded_trial(source_root, args.source_s3_output_uri)
        metrics = source["metrics"]
        deployment_selection = source["deployment_selection"]
        deployment_threshold = float(deployment_selection["threshold"])
        tuned_val_output = output_dir / "tuned_val_episode_indices.json"
        shutil.copy2(source["tuned_val_path"], tuned_val_output)
        shutil.copy2(
            source_root / "tuned_val_metrics.json",
            output_dir / "tuned_val_metrics.json",
        )
        _write_json(
            output_dir / "source_trial.json",
            {
                "source_s3_output_uri": args.source_s3_output_uri.rstrip("/"),
                "source_output_manifest_sha256": source["output_manifest_sha256"],
                "source_candidate_checkpoint_sha256": _sha256(
                    source["candidate_path"]
                ),
            },
        )
        checkpoint_path = output_dir / "deployment" / "final" / "checkpoint.pt"
        publication = _publish_deployment_checkpoint(
            source["candidate_path"],
            checkpoint_path,
            threshold=deployment_threshold,
            calibration_path=tuned_val_output,
            selection_metrics={
                "protocol": "tuned_val_not_unbiased",
                "episode_gate": metrics["gate"],
                "episode_threshold_selection": metrics[
                    "episode_threshold_selection"
                ],
                "sparse_threshold_selection": deployment_selection,
            },
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        )
    _write_json(
        output_dir / "deployment" / "checkpoint_publication.json", publication
    )
    relative_checkpoint = str(checkpoint_path.relative_to(output_dir))
    complete = {
        "status": "complete",
        "protocol": "promoted_strict_tuned_val_gate_not_unbiased",
        "gate_passed": True,
        "gate_macro_f1": float(metrics["episode_metrics"]["overall"]["macro_f1"]),
        "episode_threshold": float(
            metrics["episode_threshold_selection"]["metrics"]["threshold"]
        ),
        "deployment_checkpoint": relative_checkpoint,
        "deployment_checkpoint_sha256": _sha256(checkpoint_path),
        "deployment_threshold": deployment_threshold,
        "reward_delivery_stride": DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        "checkpoint_publication": publication,
        "runtime_provenance": runtime,
        "source_s3_output_uri": args.source_s3_output_uri.rstrip("/"),
    }
    _write_json(output_dir / "complete.json", complete)
    _publish_complete_output(
        output_dir,
        args.s3_output_uri,
        s3_workers=args.s3_workers,
        require_sha256_readback=args.s3_require_sha256_readback,
    )


if __name__ == "__main__":
    main()
