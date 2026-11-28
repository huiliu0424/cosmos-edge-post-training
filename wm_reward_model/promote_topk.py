"""Promote a strict tuned-val running-top-k deployment checkpoint."""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch

from wm_reward_model.crossfit import (
    DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    _load_jsonl,
    _publish_deployment_checkpoint,
    _runtime_provenance,
    _s3_download_directory,
    _sha256,
    _validate_evaluation_rows,
    _write_json,
    _write_jsonl,
)
from wm_reward_model.data import (
    build_replica_heldout_train_val_split,
    read_split_manifest,
)
from wm_reward_model.fast_s3_publish import WORKER_CANDIDATES, prepare_candidate_prefix
from wm_reward_model.metrics import (
    best_episode_macro_f1_threshold,
    metrics_with_tasks,
    running_top_k_mean_rows,
    sparse_reward_metrics_with_tasks,
)
from wm_reward_model.model import RUNNING_TOP_K_MEAN_EVENT
from wm_reward_model.promote import _verify_downloaded_trial
from wm_reward_model.train_val import (
    GATE_MACRO_F1,
    PROTOCOL,
    TRAIN_EPISODES,
    TUNED_VAL_EPISODES,
    VALIDATION_REPEAT,
    _publish_complete_output,
)

_SUPPORTED_DENSE_SAMPLING_MODES = frozenset(
    {"dense_stride4", "dense_stride4_same_state_hard_temporal"}
)
_DEFAULT_MINIMUM_SPARSE_PRECISION = 0.95
_DEFAULT_MINIMUM_CORRECT_EVENTS = 20
_FULL_REVISION = re.compile(r"^[0-9a-f]{40}$")
_REWARD_BRANCH = "fangqi/dream-reward-base"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-s3-output-uri", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--s3-output-uri", required=True)
    parser.add_argument(
        "--s3-workers", type=int, choices=WORKER_CANDIDATES, required=True
    )
    parser.add_argument("--s3-require-sha256-readback", action="store_true")
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--gate-macro-f1", type=float, default=GATE_MACRO_F1)
    parser.add_argument(
        "--minimum-sparse-precision",
        type=float,
        default=_DEFAULT_MINIMUM_SPARSE_PRECISION,
    )
    parser.add_argument(
        "--minimum-correct-events",
        type=int,
        default=_DEFAULT_MINIMUM_CORRECT_EVENTS,
    )
    parser.add_argument("--fixed-threshold", type=float)
    parser.add_argument("--allow-gate-override", action="store_true")
    parser.add_argument("--gate-override-reason")
    parser.add_argument("--source-training-revision")
    parser.add_argument("--promotion-revision")
    parser.add_argument("--expected-torch-version")
    parser.add_argument("--expected-transformers-version")
    parser.add_argument("--expected-av-version")
    parser.add_argument("--require-attempt-runtime", action="store_true")
    return parser.parse_args()


def _verify_candidate_checkpoint(
    path: Path,
    *,
    top_k: int,
    train_episode_indices: list[int],
    validation_episode_indices: list[int],
) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata", {})
    contract = payload.get("contract", {})
    if (
        metadata.get("train_episode_indices") != train_episode_indices
        or metadata.get("excluded_episode_indices") != validation_episode_indices
        or metadata.get("checkpoint_role")
        != "deployment_calibration_candidate"
        or metadata.get("deployment_approved") is not False
        or metadata.get("sampling_mode") not in _SUPPORTED_DENSE_SAMPLING_MODES
    ):
        raise ValueError("source candidate training identity is incompatible")
    if (
        contract.get("input_views") != ["front", "wrist"]
        or contract.get("num_frames") != 8
        or contract.get("window_stride") != 4
        or contract.get("min_end_exclusive") != 64
    ):
        raise ValueError("source candidate input contract is incompatible")
    return {
        "source_sampling_mode": metadata["sampling_mode"],
        "top_k": top_k,
    }


def _aggregator_contract(top_k: int) -> dict[str, Any]:
    return {
        "episode_aggregation": "running_top_k_mean_window_probability",
        "sparse_reward_event": RUNNING_TOP_K_MEAN_EVENT,
        "online_episode_aggregator": "running_top_k_mean",
        "online_episode_aggregator_k": top_k,
        "online_episode_aggregator_min_observations": top_k,
        "online_episode_state": [
            "observed_window_count",
            "top_k_scores",
            "latched",
        ],
        "online_future_information": False,
    }


def _validate_gate_override(args: argparse.Namespace) -> dict[str, Any] | None:
    values = (
        args.fixed_threshold,
        args.allow_gate_override,
        args.gate_override_reason,
        args.source_training_revision,
        args.promotion_revision,
    )
    if all(value in (None, False) for value in values):
        return None
    if (
        args.fixed_threshold is None
        or args.allow_gate_override is not True
        or not isinstance(args.gate_override_reason, str)
        or not args.gate_override_reason.strip()
        or _FULL_REVISION.fullmatch(str(args.source_training_revision)) is None
        or _FULL_REVISION.fullmatch(str(args.promotion_revision)) is None
    ):
        raise ValueError(
            "fixed threshold requires explicit gate override, reason, and full "
            "training/promotion revisions"
        )
    threshold = float(args.fixed_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("fixed threshold must be in [0, 1]")
    if (
        args.gate_macro_f1 != GATE_MACRO_F1
        or args.minimum_sparse_precision != _DEFAULT_MINIMUM_SPARSE_PRECISION
        or args.minimum_correct_events != _DEFAULT_MINIMUM_CORRECT_EVENTS
    ):
        raise ValueError("gate override cannot weaken the recorded strict gates")
    return {
        "authorized": True,
        "authorization": "explicit_user_authorized_override",
        "reason": args.gate_override_reason.strip(),
        "fixed_threshold": threshold,
        "source_training": {
            "branch": _REWARD_BRANCH,
            "revision": str(args.source_training_revision),
        },
        "promotion_source": {
            "branch": _REWARD_BRANCH,
            "revision": str(args.promotion_revision),
            "module_sha256": _sha256(Path(__file__)),
        },
    }


def _verify_model_state_unchanged(candidate_path: Path, final_path: Path) -> int:
    candidate = torch.load(candidate_path, map_location="cpu", weights_only=False)
    final = torch.load(final_path, map_location="cpu", weights_only=False)
    candidate_state = candidate.get("model_state_dict")
    final_state = final.get("model_state_dict")
    if not isinstance(candidate_state, dict) or not isinstance(final_state, dict):
        raise ValueError("promotion checkpoints must contain model_state_dict")
    if list(candidate_state) != list(final_state):
        raise RuntimeError("promotion changed model state keys or order")
    for key, candidate_tensor in candidate_state.items():
        final_tensor = final_state[key]
        if (
            not isinstance(candidate_tensor, torch.Tensor)
            or not isinstance(final_tensor, torch.Tensor)
            or candidate_tensor.dtype != final_tensor.dtype
            or candidate_tensor.shape != final_tensor.shape
            or not torch.equal(candidate_tensor, final_tensor)
        ):
            raise RuntimeError(f"promotion changed model tensor: {key}")
    return len(candidate_state)


def main() -> None:
    args = parse_args()
    if args.top_k < 2:
        raise ValueError("top-k must be at least 2 for top-k promotion")
    if not 0.0 < args.gate_macro_f1 <= 1.0:
        raise ValueError("gate-macro-f1 must be in (0, 1]")
    if not 0.0 < args.minimum_sparse_precision <= 1.0:
        raise ValueError("minimum-sparse-precision must be in (0, 1]")
    if args.minimum_correct_events <= 0:
        raise ValueError("minimum-correct-events must be positive")
    gate_override = _validate_gate_override(args)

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

    with tempfile.TemporaryDirectory(prefix="panda-rm-topk-trial-") as source_dir:
        source_root = Path(source_dir)
        _s3_download_directory(args.source_s3_output_uri, str(source_root))
        source = _verify_downloaded_trial(
            source_root,
            args.source_s3_output_uri,
            require_source_gate=False,
        )
        for key in ("split_manifest_path", "episodes_path", "windows_path"):
            if not source[key].is_file():
                raise FileNotFoundError(source[key])

        records, assignments = read_split_manifest(source["split_manifest_path"])
        if [record.episode_index for record in records] != list(range(2500)):
            raise ValueError("source split is not exact episodes 0..2499")
        expected_assignments = build_replica_heldout_train_val_split(
            records, validation_repeat=VALIDATION_REPEAT
        )
        if assignments != expected_assignments:
            raise ValueError("source split is not the exact replica-held-out split")
        train_ids = sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 0
        )
        validation_ids = sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 1
        )
        if (
            len(train_ids) != TRAIN_EPISODES
            or len(validation_ids) != TUNED_VAL_EPISODES
        ):
            raise ValueError("source split is not exactly 2000 train / 500 val")
        tuned_records = [
            record
            for record in records
            if assignments[record.episode_index] == 1
        ]
        source_episodes = _load_jsonl(source["episodes_path"])
        source_windows = _load_jsonl(source["windows_path"])
        _validate_evaluation_rows(
            tuned_records,
            source_episodes,
            source_windows,
        )
        candidate_identity = _verify_candidate_checkpoint(
            source["candidate_path"],
            top_k=args.top_k,
            train_episode_indices=train_ids,
            validation_episode_indices=validation_ids,
        )
        episodes, trace = running_top_k_mean_rows(
            source_windows,
            top_k=args.top_k,
        )
        automatic_selection = best_episode_macro_f1_threshold(episodes)
        threshold = (
            float(automatic_selection["metrics"]["threshold"])
            if gate_override is None
            else float(gate_override["fixed_threshold"])
        )
        episode_metrics = metrics_with_tasks(episodes, threshold=threshold)
        temporal_metrics = sparse_reward_metrics_with_tasks(
            trace,
            threshold=threshold,
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        )
        overall = episode_metrics["overall"]
        sparse = temporal_metrics["overall"]
        selection = (
            automatic_selection
            if gate_override is None
            else {
                "selection": (
                    "explicit_user_authorized_fixed_threshold_"
                    "no_generated_video_tuning"
                ),
                "metrics": overall,
                "automatic_selection_reference": automatic_selection,
            }
        )
        gate_passed = float(overall["macro_f1"]) > args.gate_macro_f1
        sparse_safe = (
            float(sparse["sparse_precision"])
            >= args.minimum_sparse_precision
            and int(sparse["correct_reward_events"])
            >= args.minimum_correct_events
        )
        if not gate_passed and gate_override is None:
            raise RuntimeError("refusing promotion because the strict macro-F1 gate failed")
        if not sparse_safe and gate_override is None:
            raise RuntimeError("refusing promotion because sparse reward safety failed")

        if gate_override is not None:
            gate_override["strict_gate"] = {
                "macro_f1": {
                    "operator": ">",
                    "target": GATE_MACRO_F1,
                    "observed": float(overall["macro_f1"]),
                    "passed": gate_passed,
                },
                "sparse_precision": {
                    "operator": ">=",
                    "target": _DEFAULT_MINIMUM_SPARSE_PRECISION,
                    "observed": float(sparse["sparse_precision"]),
                    "passed": (
                        float(sparse["sparse_precision"])
                        >= _DEFAULT_MINIMUM_SPARSE_PRECISION
                    ),
                },
                "correct_reward_events": {
                    "operator": ">=",
                    "target": _DEFAULT_MINIMUM_CORRECT_EVENTS,
                    "observed": int(sparse["correct_reward_events"]),
                    "passed": (
                        int(sparse["correct_reward_events"])
                        >= _DEFAULT_MINIMUM_CORRECT_EVENTS
                    ),
                },
            }

        aggregator_contract = _aggregator_contract(args.top_k)
        metrics = {
            "protocol": (
                PROTOCOL + "_online_running_top_k_mean"
            ),
            "disclosure": (
                "Each init state intentionally appears in both splits. The held-out "
                "fifth replicas were reused for online aggregator and threshold "
                "selection, so these metrics are not an unbiased test estimate."
            ),
            "train_episode_count": TRAIN_EPISODES,
            "tuned_val_episode_count": TUNED_VAL_EPISODES,
            "split": {
                "strategy": "replica_heldout",
                "validation_episode_repeat": VALIDATION_REPEAT,
                "split_manifest_sha256": _sha256(source["split_manifest_path"]),
                "dataset_manifest_sha256": _sha256(source["split_manifest_path"]),
            },
            "gate": {
                "metric": "episode_level_macro_f1",
                "operator": ">",
                "target": args.gate_macro_f1,
                "passed": gate_passed,
            },
            "episode_threshold_selection": selection,
            "episode_metrics": episode_metrics,
            "temporal_metrics": temporal_metrics,
            "sparse_safety": {
                "minimum_precision": args.minimum_sparse_precision,
                "minimum_correct_events": args.minimum_correct_events,
                "passed": sparse_safe,
            },
            "online_contract": aggregator_contract,
            "runtime_provenance": runtime,
            "source_s3_output_uri": args.source_s3_output_uri.rstrip("/"),
            "source_candidate": candidate_identity,
        }
        if gate_override is not None:
            metrics["deployment_authorization"] = gate_override
        _write_json(output_dir / "tuned_val_topk_metrics.json", metrics)
        _write_jsonl(output_dir / "topk_episodes.jsonl", episodes)
        _write_jsonl(output_dir / "topk_trace.jsonl", trace)
        tuned_val_output = output_dir / "tuned_val_episode_indices.json"
        shutil.copy2(source["tuned_val_path"], tuned_val_output)
        _write_json(
            output_dir / "source_trial.json",
            {
                "source_s3_output_uri": args.source_s3_output_uri.rstrip("/"),
                "source_output_manifest_sha256": source[
                    "output_manifest_sha256"
                ],
                "source_candidate_checkpoint_sha256": _sha256(
                    source["candidate_path"]
                ),
            },
        )
        checkpoint_path = output_dir / "deployment" / "final" / "checkpoint.pt"
        publication = _publish_deployment_checkpoint(
            source["candidate_path"],
            checkpoint_path,
            threshold=threshold,
            calibration_path=tuned_val_output,
            selection_metrics={
                "protocol": PROTOCOL + "_online_running_top_k_mean",
                "episode_gate": metrics["gate"],
                "episode_threshold_selection": selection,
                "temporal_metrics": temporal_metrics,
                "sparse_safety": metrics["sparse_safety"],
            },
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
            contract_updates=aggregator_contract,
            metadata_updates=(
                None
                if gate_override is None
                else {
                    "deployment_approved_via": gate_override["authorization"],
                    "deployment_gate_override": gate_override,
                }
            ),
            threshold_source=(
                "replica_heldout_tuned_val_online_running_top_k_mean_"
                "max_macro_f1_not_unbiased"
                if gate_override is None
                else "explicit_user_authorized_fixed_candidate_diagnostic"
            ),
        )
        model_tensor_count = _verify_model_state_unchanged(
            source["candidate_path"], checkpoint_path
        )

    _write_json(
        output_dir / "deployment" / "checkpoint_publication.json",
        publication,
    )
    complete = {
        "status": "complete",
        "protocol": metrics["protocol"],
        "dataset_manifest_sha256": metrics["split"]["dataset_manifest_sha256"],
        "split_manifest_sha256": metrics["split"]["split_manifest_sha256"],
        "gate_passed": gate_passed,
        "deployment_approved": True,
        "deployment_approved_via": (
            "strict_gates"
            if gate_override is None
            else gate_override["authorization"]
        ),
        "gate_macro_f1": float(overall["macro_f1"]),
        "episode_threshold": threshold,
        "deployment_checkpoint": str(checkpoint_path.relative_to(output_dir)),
        "deployment_checkpoint_sha256": _sha256(checkpoint_path),
        "deployment_threshold": threshold,
        "reward_delivery_stride": DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        "online_contract": aggregator_contract,
        "checkpoint_publication": publication,
        "model_state_unchanged": True,
        "model_tensor_count": model_tensor_count,
        "runtime_provenance": runtime,
        "source_s3_output_uri": args.source_s3_output_uri.rstrip("/"),
    }
    if gate_override is not None:
        complete["deployment_authorization"] = gate_override
    _write_json(output_dir / "complete.json", complete)
    _publish_complete_output(
        output_dir,
        args.s3_output_uri,
        s3_workers=args.s3_workers,
        require_sha256_readback=args.s3_require_sha256_readback,
    )


if __name__ == "__main__":
    main()
