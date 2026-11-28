"""Train on four replicas per Panda state and tune on the fifth replica."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from wm_reward_model.crossfit import (
    DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    _build_output_manifest,
    _load_jsonl,
    _materialize_model,
    _publish_deployment_checkpoint,
    _runtime_provenance,
    _sha256,
    _torchrun,
    _validate_evaluation_rows,
    _write_json,
)
from wm_reward_model.data import (
    build_replica_heldout_train_val_split,
    build_standard_lerobot_v21_episode_records,
    write_replica_heldout_split_manifest,
)
from wm_reward_model.fast_s3_publish import (
    WORKER_CANDIDATES,
    prepare_candidate_prefix,
    publish_complete_marker,
    publish_directory,
)
from wm_reward_model.metrics import (
    best_episode_macro_f1_threshold,
    conservative_sparse_threshold,
    metrics_with_tasks,
    sparse_reward_metrics_with_tasks,
)

TRAIN_EPISODES = 2000
TUNED_VAL_EPISODES = 500
VALIDATION_REPEAT = 4
PROTOCOL = "same_init_state_replica_heldout_4_train_1_val_not_unbiased"
GATE_MACRO_F1 = 0.96


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--negative-variants", type=int, default=16)
    parser.add_argument(
        "--sampling-mode",
        choices=(
            "wmpo_pair",
            "dense_stride4",
            "dense_stride4_same_state_hard_temporal",
        ),
        default="wmpo_pair",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--expected-policy-version",
        type=int,
        choices=(40, 200),
        default=40,
    )
    parser.add_argument("--minimum-deployment-precision", type=float, default=0.95)
    parser.add_argument("--minimum-deployment-correct-events", type=int, default=20)
    parser.add_argument("--gate-macro-f1", type=float, default=GATE_MACRO_F1)
    parser.add_argument("--publish-deployment-on-gate", action="store_true")
    parser.add_argument("--expected-torch-version")
    parser.add_argument("--expected-transformers-version")
    parser.add_argument("--expected-av-version")
    parser.add_argument("--require-attempt-runtime", action="store_true")
    parser.add_argument("--s3-output-uri")
    parser.add_argument("--s3-workers", type=int, choices=WORKER_CANDIDATES)
    parser.add_argument("--s3-require-sha256-readback", action="store_true")
    return parser.parse_args()


def _require_exact_protocol(records, assignments: dict[int, int]) -> None:
    indices = [record.episode_index for record in records]
    if indices != list(range(TRAIN_EPISODES + TUNED_VAL_EPISODES)):
        raise ValueError("dataset does not contain exact Panda episodes 0..2499")
    expected = build_replica_heldout_train_val_split(
        records, validation_repeat=VALIDATION_REPEAT
    )
    if assignments != expected:
        raise ValueError("split is not the exact replica-held-out assignment")
    train = [record for record in records if assignments[record.episode_index] == 0]
    tuned_val = [
        record for record in records if assignments[record.episode_index] == 1
    ]
    if len(train) != TRAIN_EPISODES or len(tuned_val) != TUNED_VAL_EPISODES:
        raise ValueError("expected exact 2000-train/500-tuned-val split")


def _publish_complete_output(
    output_dir: Path,
    s3_output_uri: str | None,
    *,
    s3_workers: int | None,
    require_sha256_readback: bool,
) -> None:
    marker = output_dir / "S3_COMPLETE.json"
    if marker.exists() and not marker.is_file():
        raise ValueError(f"S3 COMPLETE staging path is not a file: {marker}")
    _write_json(output_dir / "OUTPUT_MANIFEST.json", _build_output_manifest(output_dir))
    if not s3_output_uri:
        return
    if s3_workers not in WORKER_CANDIDATES:
        raise ValueError("S3 publication requires a run-benchmarked worker count")
    publication = publish_directory(
        output_dir,
        s3_output_uri,
        workers=s3_workers,
        require_sha256_readback=require_sha256_readback,
        allow_staged_complete=marker.is_file(),
    )
    _write_json(
        marker,
        {
            "status": "complete",
            "source_complete": "complete.json",
            "output_manifest_sha256": _sha256(output_dir / "OUTPUT_MANIFEST.json"),
            "s3_output_uri": s3_output_uri.rstrip("/"),
            "publication": publication,
        },
    )
    publish_complete_marker(output_dir, s3_output_uri)


def _resume_existing_publication(
    output_dir: Path,
    s3_output_uri: str | None,
    *,
    s3_workers: int | None,
    require_sha256_readback: bool,
) -> bool:
    if not output_dir.exists():
        return False
    complete_path = output_dir / "complete.json"
    running_path = output_dir / "RUNNING.json"
    if (
        not output_dir.is_dir()
        or not complete_path.is_file()
        or not running_path.is_file()
    ):
        raise FileExistsError(f"output directory is not resumable: {output_dir}")
    if not s3_output_uri:
        raise FileExistsError(
            "an existing completed output requires --s3-output-uri to resume "
            "publication"
        )
    complete = json.loads(complete_path.read_text())
    running = json.loads(running_path.read_text())
    if (
        not isinstance(complete, dict)
        or complete.get("status") != "complete"
        or complete.get("protocol") != PROTOCOL
    ):
        raise ValueError("existing complete.json does not match the train-val protocol")
    if (
        not isinstance(running, dict)
        or running.get("status") != "running"
        or running.get("s3_output_uri") != s3_output_uri.rstrip("/")
        or running.get("s3_workers") != s3_workers
        or running.get("s3_require_sha256_readback")
        is not require_sha256_readback
    ):
        raise ValueError("existing RUNNING.json does not match the S3 candidate prefix")
    _publish_complete_output(
        output_dir,
        s3_output_uri,
        s3_workers=s3_workers,
        require_sha256_readback=require_sha256_readback,
    )
    return True


def main() -> None:
    args = parse_args()
    if not 0.0 < args.gate_macro_f1 <= 1.0:
        raise ValueError("gate-macro-f1 must be in (0, 1]")
    if args.s3_output_uri and args.s3_workers not in WORKER_CANDIDATES:
        raise ValueError("--s3-output-uri requires --s3-workers=16 or 32")
    if not args.s3_output_uri and (
        args.s3_workers is not None or args.s3_require_sha256_readback
    ):
        raise ValueError("S3 validation options require --s3-output-uri")
    runtime = _runtime_provenance(args)
    output_dir = Path(args.output_dir).resolve()
    if _resume_existing_publication(
        output_dir,
        args.s3_output_uri,
        s3_workers=args.s3_workers,
        require_sha256_readback=args.s3_require_sha256_readback,
    ):
        return
    output_dir.mkdir(parents=True, exist_ok=False)
    if args.s3_output_uri:
        _write_json(
            output_dir / "RUNNING.json",
            {
                "status": "running",
                "s3_output_uri": args.s3_output_uri.rstrip("/"),
                "s3_workers": args.s3_workers,
                "s3_require_sha256_readback": args.s3_require_sha256_readback,
            },
        )
        prepare_candidate_prefix(output_dir / "RUNNING.json", args.s3_output_uri)

    records = build_standard_lerobot_v21_episode_records(
        args.dataset_root,
        expected_policy_version=args.expected_policy_version,
    )
    split_manifest = output_dir / "split_manifest.json"
    assignments = write_replica_heldout_split_manifest(
        split_manifest,
        records,
        validation_repeat=VALIDATION_REPEAT,
    )
    _require_exact_protocol(records, assignments)
    tuned_val_ids = sorted(
        episode_index
        for episode_index, fold in assignments.items()
        if fold == 1
    )
    tuned_val_path = output_dir / "tuned_val_episode_indices.json"
    _write_json(tuned_val_path, tuned_val_ids)

    model_path, model_source_uri, model_provenance = _materialize_model(
        args.model_name_or_path
    )
    train_dir = output_dir / "train"
    eval_dir = output_dir / "tuned_val_eval"
    train_args = [
        "--split-manifest",
        str(split_manifest),
        "--held-out-fold",
        "all",
        "--exclude-episode-indices",
        str(tuned_val_path),
        "--output-dir",
        str(train_dir),
        "--model-name-or-path",
        model_path,
        "--max-steps",
        str(args.max_steps),
        "--batch-size",
        str(args.train_batch_size),
        "--num-workers",
        str(args.num_workers),
        "--negative-variants",
        str(args.negative_variants),
        "--sampling-mode",
        args.sampling_mode,
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--focal-gamma",
        str(args.focal_gamma),
        "--seed",
        str(args.seed),
    ]
    if model_source_uri:
        train_args.extend(["--model-source-uri", model_source_uri])
    _torchrun(args.nproc_per_node, "wm_reward_model.train", train_args)
    _torchrun(
        args.nproc_per_node,
        "wm_reward_model.evaluate",
        [
            "--split-manifest",
            str(split_manifest),
            "--episode-indices-file",
            str(tuned_val_path),
            "--checkpoint",
            str(train_dir / "checkpoint.pt"),
            "--output-dir",
            str(eval_dir),
            "--batch-size",
            str(args.eval_batch_size),
            "--num-workers",
            str(args.num_workers),
        ],
    )

    tuned_val_id_set = set(tuned_val_ids)
    tuned_val_records = [
        record for record in records if record.episode_index in tuned_val_id_set
    ]
    episodes = _load_jsonl(eval_dir / "episodes.jsonl")
    windows = _load_jsonl(eval_dir / "windows.jsonl")
    _validate_evaluation_rows(tuned_val_records, episodes, windows)
    episode_selection = best_episode_macro_f1_threshold(episodes)
    episode_threshold = float(episode_selection["metrics"]["threshold"])
    tuned_metrics = metrics_with_tasks(episodes, threshold=episode_threshold)
    tuned_temporal = sparse_reward_metrics_with_tasks(
        windows,
        threshold=episode_threshold,
        reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    )
    deployment_selection: dict[str, Any] | None
    try:
        deployment_selection = conservative_sparse_threshold(
            windows,
            minimum_precision=args.minimum_deployment_precision,
            minimum_correct_events=args.minimum_deployment_correct_events,
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        )
    except ValueError:
        deployment_selection = None

    gate_passed = float(tuned_metrics["overall"]["macro_f1"]) > args.gate_macro_f1
    result: dict[str, Any] = {
        "protocol": PROTOCOL,
        "disclosure": (
            "Each init state intentionally appears in both splits. The fifth rollout "
            "replica is held out to measure generalization to an unseen action and "
            "trajectory on the same init-state bank. The same 500 tuned-val replicas "
            "may be reused for model and threshold selection, so these metrics are "
            "not an unbiased test estimate."
        ),
        "train_episode_count": TRAIN_EPISODES,
        "tuned_val_episode_count": TUNED_VAL_EPISODES,
        "split": {
            "strategy": "replica_heldout",
            "validation_episode_repeat": VALIDATION_REPEAT,
            "paired_capture_policy_version": args.expected_policy_version,
            "split_manifest_sha256": _sha256(split_manifest),
            "dataset_manifest_sha256": _sha256(split_manifest),
        },
        "gate": {
            "metric": "episode_level_macro_f1",
            "operator": ">",
            "target": args.gate_macro_f1,
            "passed": gate_passed,
        },
        "episode_threshold_selection": episode_selection,
        "episode_metrics": tuned_metrics,
        "temporal_metrics_at_episode_threshold": tuned_temporal,
        "deployment_sparse_threshold_selection": deployment_selection,
        "runtime_provenance": runtime,
        "model_source_uri": model_source_uri,
        "model_provenance": model_provenance,
        "training": {
            "max_steps": args.max_steps,
            "batch_size_per_gpu": args.train_batch_size,
            "nproc_per_node": args.nproc_per_node,
            "negative_variants": args.negative_variants,
            "sampling_mode": args.sampling_mode,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "focal_gamma": args.focal_gamma,
            "seed": args.seed,
            "expected_policy_version": args.expected_policy_version,
        },
    }
    _write_json(output_dir / "tuned_val_metrics.json", result)

    deployment_checkpoint = None
    deployment_checkpoint_sha256 = None
    deployment_threshold = None
    checkpoint_publication = None
    if args.publish_deployment_on_gate:
        if not gate_passed:
            raise RuntimeError("refusing deployment publication because the macro-F1 gate failed")
        if deployment_selection is None:
            raise RuntimeError("refusing deployment publication without a calibrated sparse threshold")
        deployment_threshold = float(deployment_selection["threshold"])
        checkpoint_path = output_dir / "deployment" / "final" / "checkpoint.pt"
        checkpoint_publication = _publish_deployment_checkpoint(
            train_dir / "checkpoint.pt",
            checkpoint_path,
            threshold=deployment_threshold,
            calibration_path=tuned_val_path,
            selection_metrics={
                "protocol": "tuned_val_not_unbiased",
                "episode_gate": result["gate"],
                "episode_threshold_selection": episode_selection,
                "sparse_threshold_selection": deployment_selection,
            },
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        )
        deployment_checkpoint = str(checkpoint_path.relative_to(output_dir))
        deployment_checkpoint_sha256 = _sha256(checkpoint_path)
        _write_json(
            output_dir / "deployment" / "checkpoint_publication.json",
            checkpoint_publication,
        )
        (train_dir / "checkpoint.pt").unlink()

    complete = {
        "status": "complete",
        "protocol": result["protocol"],
        "dataset_manifest_sha256": _sha256(split_manifest),
        "split_manifest_sha256": _sha256(split_manifest),
        "gate_passed": gate_passed,
        "gate_macro_f1": float(tuned_metrics["overall"]["macro_f1"]),
        "episode_threshold": episode_threshold,
        "deployment_checkpoint": deployment_checkpoint,
        "deployment_checkpoint_sha256": deployment_checkpoint_sha256,
        "deployment_threshold": deployment_threshold,
        "reward_delivery_stride": DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        "checkpoint_publication": checkpoint_publication,
        "runtime_provenance": runtime,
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
