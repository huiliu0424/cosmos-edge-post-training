"""Train four Panda RM trials on exact 8-GPU Ray nodes."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from wm_reward_model import ray_qualify_train_image_runtime as _shared
from wm_reward_model.crossfit import (
    DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    _build_output_manifest,
    _load_jsonl,
    _sha256,
    _validate_evaluation_rows,
    _write_json,
)
from wm_reward_model.data import build_standard_lerobot_v21_episode_records
from wm_reward_model.fast_s3_publish import (
    WORKER_CANDIDATES,
    benchmark_s3_workers,
    prepare_candidate_prefix,
    publish_complete_marker,
    publish_directory,
)
from wm_reward_model.metrics import (
    best_episode_macro_f1_threshold,
    metrics_with_tasks,
    running_top_k_mean_rows,
    sparse_reward_metrics_with_tasks,
)
from wm_reward_model.score_generated import _validate_s3_output_uri

GPU_COUNT = 8
DEFAULT_NUM_CPUS = 32
DATASET_DIRECTORY = "lerobot_dataset"
SWEEP_SEEDS = (42, 43, 44, 45)
_ATTEMPT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_TRIAL_FIELDS = frozenset({
    "seed",
    "node_id",
    "candidate_s3_output_uri",
    "deployment_s3_output_uri",
})


@dataclass(frozen=True)
class TrainPromoteRequest:
    head_node_id: str
    num_cpus: int
    attempt_id: str
    dataset_tar: Path
    model_name_or_path: str
    candidate_s3_output_uri: str
    deployment_s3_output_uri: str
    max_steps: int
    train_batch_size: int
    eval_batch_size: int
    num_workers: int
    negative_variants: int
    sampling_mode: str
    learning_rate: float
    weight_decay: float
    focal_gamma: float
    seed: int
    expected_policy_version: int
    gate_macro_f1: float
    top_k: int
    minimum_sparse_precision: float
    minimum_correct_events: int
    s3_workers: int | None
    s3_require_sha256_readback: bool


@dataclass(frozen=True)
class TrainPromoteSweepRequest:
    attempt_id: str
    trials: tuple[TrainPromoteRequest, ...]
    serial_single_node: bool
    driver_result_output: Path | None
    blind_test_dataset_tar: Path
    blind_test_collection_complete: Path
    blind_test_s3_output_uri: str
    blind_test_dataset_sha256: str
    blind_test_validation_report_sha256: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reserve four explicit Ray nodes, extract one Panda LeRobot tar into "
            "node-local /tmp, train one RM seed per node, and promote each "
            "running-top-k candidate only after its gate passes."
        )
    )
    parser.add_argument(
        "--trial",
        action="append",
        required=True,
        help=(
            "Compact JSON with exact keys seed, node_id, "
            "candidate_s3_output_uri, and deployment_s3_output_uri. Repeat four "
            "times for seeds 42..45."
        ),
    )
    parser.add_argument("--num-cpus", type=int, default=DEFAULT_NUM_CPUS)
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--dataset-tar", required=True)
    parser.add_argument("--blind-test-dataset-tar", required=True)
    parser.add_argument("--blind-test-collection-complete", required=True)
    parser.add_argument("--blind-test-s3-output-uri", required=True)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--negative-variants", type=int, default=16)
    parser.add_argument(
        "--sampling-mode",
        choices=("dense_stride4", "dense_stride4_same_state_hard_temporal"),
        default="dense_stride4",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument(
        "--expected-policy-version",
        type=int,
        choices=(40, 200),
        default=40,
    )
    parser.add_argument(
        "--serial-single-node",
        action="store_true",
        help="Run seeds 42..45 sequentially on the sole 8-H100 Ray node.",
    )
    parser.add_argument("--gate-macro-f1", type=float, default=0.96)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--minimum-sparse-precision", type=float, default=0.95)
    parser.add_argument("--minimum-correct-events", type=int, default=20)
    parser.add_argument("--s3-require-sha256-readback", action="store_true")
    parser.add_argument("--driver-result-output")
    return parser


def _is_beneath(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _validate_request(args: argparse.Namespace) -> TrainPromoteRequest:
    head_node_id = str(args.head_node_id)
    if not head_node_id or head_node_id != head_node_id.strip():
        raise ValueError("head-node-id must be a non-empty exact Ray NodeID")
    if not 1 <= int(args.num_cpus) <= _shared.DEFAULT_NUM_CPUS:
        raise ValueError("num-cpus must be in [1, 88]")

    attempt_id = str(args.attempt_id)
    if _ATTEMPT_ID_RE.fullmatch(attempt_id) is None:
        raise ValueError("attempt-id contains unsupported characters")

    raw_dataset_tar = str(args.dataset_tar)
    if raw_dataset_tar != raw_dataset_tar.strip() or "\\" in raw_dataset_tar:
        raise ValueError("dataset-tar must be an exact absolute AMLFS-01 path")
    dataset_tar = Path(raw_dataset_tar)
    if not dataset_tar.is_absolute():
        raise ValueError("dataset-tar must be an exact absolute AMLFS-01 path")
    dataset_tar = dataset_tar.resolve()
    if not _is_beneath(dataset_tar, Path("/mnt/amlfs-01")):
        raise ValueError("dataset-tar must resolve beneath /mnt/amlfs-01")
    if not dataset_tar.is_file():
        raise FileNotFoundError(dataset_tar)

    model_name_or_path = _validate_s3_output_uri(str(args.model_name_or_path))
    candidate_uri = _validate_s3_output_uri(str(args.candidate_s3_output_uri))
    deployment_uri = _validate_s3_output_uri(str(args.deployment_s3_output_uri))
    if (
        candidate_uri == deployment_uri
        or candidate_uri.startswith(deployment_uri + "/")
        or deployment_uri.startswith(candidate_uri + "/")
    ):
        raise ValueError("candidate and deployment S3 prefixes must be disjoint")

    positive_ints = {
        "max-steps": args.max_steps,
        "train-batch-size": args.train_batch_size,
        "eval-batch-size": args.eval_batch_size,
        "negative-variants": args.negative_variants,
        "top-k": args.top_k,
        "minimum-correct-events": args.minimum_correct_events,
    }
    for name, value in positive_ints.items():
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if int(args.top_k) < 2:
        raise ValueError("top-k must be at least 2")
    if int(args.num_workers) < 0:
        raise ValueError("num-workers must be non-negative")
    if float(args.learning_rate) <= 0.0:
        raise ValueError("learning-rate must be positive")
    if float(args.weight_decay) < 0.0 or float(args.focal_gamma) < 0.0:
        raise ValueError("weight-decay and focal-gamma must be non-negative")
    if not 0.0 < float(args.gate_macro_f1) <= 1.0:
        raise ValueError("gate-macro-f1 must be in (0, 1]")
    if not 0.0 < float(args.minimum_sparse_precision) <= 1.0:
        raise ValueError("minimum-sparse-precision must be in (0, 1]")

    return TrainPromoteRequest(
        head_node_id=head_node_id,
        num_cpus=int(args.num_cpus),
        attempt_id=attempt_id,
        dataset_tar=dataset_tar,
        model_name_or_path=model_name_or_path,
        candidate_s3_output_uri=candidate_uri,
        deployment_s3_output_uri=deployment_uri,
        max_steps=int(args.max_steps),
        train_batch_size=int(args.train_batch_size),
        eval_batch_size=int(args.eval_batch_size),
        num_workers=int(args.num_workers),
        negative_variants=int(args.negative_variants),
        sampling_mode=str(args.sampling_mode),
        learning_rate=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
        focal_gamma=float(args.focal_gamma),
        seed=int(args.seed),
        expected_policy_version=int(args.expected_policy_version),
        gate_macro_f1=float(args.gate_macro_f1),
        top_k=int(args.top_k),
        minimum_sparse_precision=float(args.minimum_sparse_precision),
        minimum_correct_events=int(args.minimum_correct_events),
        s3_workers=None,
        s3_require_sha256_readback=bool(args.s3_require_sha256_readback),
    )


def _parse_trial(raw_trial: str) -> dict[str, object]:
    if raw_trial != raw_trial.strip():
        raise ValueError("trial JSON must not have leading or trailing whitespace")
    try:
        payload = json.loads(raw_trial)
    except json.JSONDecodeError as error:
        raise ValueError("trial must be valid JSON") from error
    if not isinstance(payload, dict) or set(payload) != _TRIAL_FIELDS:
        raise ValueError(f"trial must contain exactly {sorted(_TRIAL_FIELDS)}")
    seed = payload["seed"]
    if type(seed) is not int:
        raise ValueError("trial seed must be an integer")
    for field in (
        "node_id",
        "candidate_s3_output_uri",
        "deployment_s3_output_uri",
    ):
        value = payload[field]
        if not isinstance(value, str):
            raise ValueError(f"trial {field} must be a string")
    return payload


def _s3_prefixes_overlap(left: str, right: str) -> bool:
    return left == right or left.startswith(right + "/") or right.startswith(left + "/")


def _validate_driver_result_output(raw: str | None) -> Path | None:
    if raw is None:
        return None
    if raw != raw.strip() or "\\" in raw:
        raise ValueError("driver-result-output must be an exact AMLFS-01 path")
    path = Path(raw)
    if not path.is_absolute() or not _is_beneath(path, Path("/mnt/amlfs-01")):
        raise ValueError("driver-result-output must resolve beneath /mnt/amlfs-01")
    path = path.resolve()
    if not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    if path.exists():
        raise FileExistsError(path)
    return path


def _validate_amlfs_file(raw: str, *, field: str) -> Path:
    if raw != raw.strip() or "\\" in raw:
        raise ValueError(f"{field} must be an exact absolute AMLFS-01 path")
    path = Path(raw)
    if not path.is_absolute():
        raise ValueError(f"{field} must be an exact absolute AMLFS-01 path")
    path = path.resolve()
    if not _is_beneath(path, Path("/mnt/amlfs-01")) or not path.is_file():
        raise ValueError(f"{field} must resolve to an existing AMLFS-01 file")
    return path


def _file_sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_blind_test_collection(
    dataset_tar: Path, complete_path: Path
) -> tuple[str, str]:
    if dataset_tar.parent != complete_path.parent:
        raise ValueError("blind-test dataset and completion marker must be siblings")
    try:
        complete = json.loads(complete_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("blind-test collection marker is invalid") from error
    report_name = complete.get("validation_report")
    if not isinstance(report_name, str) or Path(report_name).name != report_name:
        raise ValueError("blind-test collection report identity is invalid")
    report_path = complete_path.parent / report_name
    if not report_path.is_file():
        raise FileNotFoundError(report_path)
    dataset_sha256 = _file_sha256(dataset_tar)
    report_sha256 = _file_sha256(report_path)
    if (
        complete.get("status") != "complete"
        or complete.get("mode") != "fresh_test"
        or complete.get("policy_step") != 200
        or complete.get("episodes") != 500
        or complete.get("train_episodes") != 500
        or complete.get("validation_episodes") != 0
        or complete.get("policy_rng_replica_id") != 5
        or complete.get("dataset_archive") != dataset_tar.name
        or complete.get("dataset_archive_sha256") != dataset_sha256
        or complete.get("validation_report_sha256") != report_sha256
        or complete.get("action_sha256_denylist_count") != 2500
        or complete.get("action_sha256_denylist_overlap") != 0
    ):
        raise ValueError("blind-test collection completion contract differs")
    try:
        report = json.loads(report_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError("blind-test validation report is invalid") from error
    if (
        report.get("accepted") is not True
        or report.get("episodes") != 500
        or report.get("policy_version") != 200
        or report.get("policy_rng_replica_id") != 5
        or report.get("replica") != {"values": [5]}
        or report.get("action_sha256_gate")
        != {
            "basis": "full_float32_240x7_sha256",
            "denylist_count": 2500,
            "denylist_overlap": 0,
            "global_unique": True,
            "unique_count": 500,
        }
    ):
        raise ValueError("blind-test validation report gate differs")
    return dataset_sha256, report_sha256


def parse_request(argv: Sequence[str] | None = None) -> TrainPromoteSweepRequest:
    args = build_parser().parse_args(argv)
    if not args.serial_single_node:
        raise ValueError(
            "the replica5 blind-test protocol requires --serial-single-node"
        )
    raw_trials = list(args.trial)
    if len(raw_trials) != len(SWEEP_SEEDS):
        raise ValueError("exactly four --trial values are required")

    requests: list[TrainPromoteRequest] = []
    for raw_trial in raw_trials:
        trial = _parse_trial(raw_trial)
        trial_args = argparse.Namespace(**vars(args))
        trial_args.head_node_id = trial["node_id"]
        trial_args.candidate_s3_output_uri = trial["candidate_s3_output_uri"]
        trial_args.deployment_s3_output_uri = trial["deployment_s3_output_uri"]
        trial_args.seed = trial["seed"]
        requests.append(_validate_request(trial_args))

    if tuple(sorted(request.seed for request in requests)) != SWEEP_SEEDS:
        raise ValueError("trial seeds must be exactly 42, 43, 44, and 45")
    node_ids = [request.head_node_id for request in requests]
    if args.serial_single_node:
        if set(node_ids) != {"auto"}:
            raise ValueError(
                "serial-single-node trials must all use node_id='auto'"
            )
    elif len(set(node_ids)) != len(node_ids):
        raise ValueError("trial node IDs must be unique")
    blind_test_s3_output_uri = _validate_s3_output_uri(
        str(args.blind_test_s3_output_uri)
    )
    prefixes = [
        prefix
        for request in requests
        for prefix in (
            request.candidate_s3_output_uri,
            request.deployment_s3_output_uri,
        )
    ] + [blind_test_s3_output_uri]
    for index, left in enumerate(prefixes):
        for right in prefixes[index + 1 :]:
            if _s3_prefixes_overlap(left, right):
                raise ValueError("all trial S3 prefixes must be pairwise disjoint")
    blind_test_dataset_tar = _validate_amlfs_file(
        str(args.blind_test_dataset_tar), field="blind-test-dataset-tar"
    )
    blind_test_collection_complete = _validate_amlfs_file(
        str(args.blind_test_collection_complete),
        field="blind-test-collection-complete",
    )
    if blind_test_dataset_tar == requests[0].dataset_tar:
        raise ValueError("blind-test dataset must differ from the training dataset")
    blind_dataset_sha256, blind_report_sha256 = _validate_blind_test_collection(
        blind_test_dataset_tar,
        blind_test_collection_complete,
    )
    return TrainPromoteSweepRequest(
        attempt_id=requests[0].attempt_id,
        trials=tuple(requests),
        serial_single_node=bool(args.serial_single_node),
        driver_result_output=_validate_driver_result_output(
            args.driver_result_output
        ),
        blind_test_dataset_tar=blind_test_dataset_tar,
        blind_test_collection_complete=blind_test_collection_complete,
        blind_test_s3_output_uri=blind_test_s3_output_uri,
        blind_test_dataset_sha256=blind_dataset_sha256,
        blind_test_validation_report_sha256=blind_report_sha256,
    )


def _select_sole_h100_node(
    nodes: Sequence[Mapping[str, Any]], *, num_cpus: int
) -> dict[str, Any]:
    live_node_ids = [
        node.get("NodeID") for node in nodes if node.get("Alive") is True
    ]
    if len(live_node_ids) != 1 or not isinstance(live_node_ids[0], str):
        raise RuntimeError("serial RM sweep requires exactly one live Ray node")
    return _select_head_node(
        nodes,
        head_node_id=live_node_ids[0],
        num_cpus=num_cpus,
    )


def _select_head_node(
    nodes: Sequence[Mapping[str, Any]],
    *,
    head_node_id: str,
    num_cpus: int,
) -> dict[str, Any]:
    matches = [
        node
        for node in nodes
        if node.get("Alive") is True and node.get("NodeID") == head_node_id
    ]
    if len(matches) != 1:
        raise RuntimeError("head-node-id does not identify exactly one live Ray node")
    selected = dict(matches[0])
    resources = selected.get("Resources")
    if not isinstance(resources, Mapping):
        raise RuntimeError("selected head node has no resource inventory")
    if float(resources.get("GPU", -1)) != GPU_COUNT:
        raise RuntimeError("selected head node must expose exactly 8 GPUs")
    cpu_count = resources.get("CPU")
    if (
        not isinstance(cpu_count, int | float)
        or isinstance(cpu_count, bool)
        or float(cpu_count) < num_cpus
    ):
        raise RuntimeError("selected head node has insufficient CPU resources")
    if float(resources.get("accelerator_type:H100", 0.0)) <= 0.0:
        raise RuntimeError("selected head node must expose H100 accelerator resources")
    return selected


def _validate_dataset_tar(dataset_tar: Path) -> None:
    seen: dict[str, str] = {}
    required = {
        f"{DATASET_DIRECTORY}/meta/info.json",
        f"{DATASET_DIRECTORY}/meta/episodes.jsonl",
        f"{DATASET_DIRECTORY}/meta/tasks.jsonl",
    }
    with tarfile.open(dataset_tar, mode="r:*") as archive:
        for member in archive:
            name = member.name
            pure = PurePosixPath(name)
            if (
                not name
                or "\\" in name
                or pure.is_absolute()
                or any(part in {"", ".", ".."} for part in pure.parts)
                or pure.parts[0] != DATASET_DIRECTORY
            ):
                raise ValueError(f"unsafe or unexpected dataset tar member: {name!r}")
            if member.isdir():
                kind = "directory"
            elif member.isfile():
                kind = "file"
            else:
                raise ValueError(f"dataset tar contains a non-regular member: {name!r}")
            previous = seen.get(name)
            if previous is not None and (previous != "directory" or kind != "directory"):
                raise ValueError(f"dataset tar contains a duplicate member: {name!r}")
            seen[name] = kind
    missing = sorted(required - set(seen))
    if missing:
        raise ValueError(f"dataset tar is missing required metadata: {missing}")


def _extract_dataset_tar(dataset_tar: Path, extraction_root: Path) -> Path:
    _validate_dataset_tar(dataset_tar)
    tar_executable = shutil.which("tar")
    if tar_executable is None:
        raise RuntimeError("dataset extraction requires GNU tar")
    extraction_root.mkdir(parents=False, exist_ok=False)
    subprocess.run(
        [
            tar_executable,
            "--extract",
            "--file",
            str(dataset_tar),
            "--directory",
            str(extraction_root),
            "--no-same-owner",
            "--no-same-permissions",
        ],
        check=True,
    )
    dataset_root = (extraction_root / DATASET_DIRECTORY).resolve()
    if not _is_beneath(dataset_root, extraction_root):
        raise RuntimeError("extracted dataset root escaped node-local staging")
    if not (dataset_root / "meta" / "info.json").is_file():
        raise RuntimeError("extracted dataset is missing meta/info.json")
    return dataset_root


def _runner_command(
    *,
    runtime_env_dir: Path,
    target_module: str,
    target_args: Sequence[str],
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wm_reward_model.runner",
        "--runtime-env-dir",
        str(runtime_env_dir),
        "--target-module",
        target_module,
        "--",
        *target_args,
    ]


def _train_command(
    request: TrainPromoteRequest,
    *,
    attempt_root: Path,
    dataset_root: Path,
) -> list[str]:
    if request.s3_workers not in WORKER_CANDIDATES:
        raise ValueError("RM train command requires run-benchmarked S3 workers")
    expected = _shared.EXPECTED_RUNTIME
    command = _runner_command(
        runtime_env_dir=attempt_root / "runtime" / "train",
        target_module="wm_reward_model.train_val",
        target_args=[
            "--dataset-root",
            str(dataset_root),
            "--output-dir",
            str(attempt_root / "candidate"),
            "--nproc-per-node",
            str(GPU_COUNT),
            "--model-name-or-path",
            request.model_name_or_path,
            "--max-steps",
            str(request.max_steps),
            "--train-batch-size",
            str(request.train_batch_size),
            "--eval-batch-size",
            str(request.eval_batch_size),
            "--num-workers",
            str(request.num_workers),
            "--negative-variants",
            str(request.negative_variants),
            "--sampling-mode",
            request.sampling_mode,
            "--learning-rate",
            str(request.learning_rate),
            "--weight-decay",
            str(request.weight_decay),
            "--focal-gamma",
            str(request.focal_gamma),
            "--seed",
            str(request.seed),
            "--expected-policy-version",
            str(request.expected_policy_version),
            "--gate-macro-f1",
            str(request.gate_macro_f1),
            "--expected-torch-version",
            expected["torch"],
            "--expected-transformers-version",
            expected["transformers"],
            "--expected-av-version",
            expected["av"],
            "--require-attempt-runtime",
            "--s3-output-uri",
            request.candidate_s3_output_uri,
            "--s3-workers",
            str(request.s3_workers),
        ],
    )
    if request.s3_require_sha256_readback:
        command.append("--s3-require-sha256-readback")
    return command


def _promote_command(
    request: TrainPromoteRequest,
    *,
    attempt_root: Path,
) -> list[str]:
    if request.s3_workers not in WORKER_CANDIDATES:
        raise ValueError("RM promote command requires run-benchmarked S3 workers")
    expected = _shared.EXPECTED_RUNTIME
    command = _runner_command(
        runtime_env_dir=attempt_root / "runtime" / "promote",
        target_module="wm_reward_model.promote_topk",
        target_args=[
            "--source-s3-output-uri",
            request.candidate_s3_output_uri,
            "--output-dir",
            str(attempt_root / "deployment"),
            "--s3-output-uri",
            request.deployment_s3_output_uri,
            "--top-k",
            str(request.top_k),
            "--gate-macro-f1",
            str(request.gate_macro_f1),
            "--minimum-sparse-precision",
            str(request.minimum_sparse_precision),
            "--minimum-correct-events",
            str(request.minimum_correct_events),
            "--expected-torch-version",
            expected["torch"],
            "--expected-transformers-version",
            expected["transformers"],
            "--expected-av-version",
            expected["av"],
            "--require-attempt-runtime",
            "--s3-workers",
            str(request.s3_workers),
        ],
    )
    if request.s3_require_sha256_readback:
        command.append("--s3-require-sha256-readback")
    return command


def _topk_gate_evidence(
    candidate_root: Path,
    request: TrainPromoteRequest,
) -> dict[str, object]:
    windows = _load_jsonl(candidate_root / "tuned_val_eval" / "windows.jsonl")
    episodes, trace = running_top_k_mean_rows(windows, top_k=request.top_k)
    selection = best_episode_macro_f1_threshold(episodes)
    threshold = float(selection["metrics"]["threshold"])
    overall = metrics_with_tasks(episodes, threshold=threshold)["overall"]
    sparse = sparse_reward_metrics_with_tasks(
        trace,
        threshold=threshold,
        reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    )["overall"]
    macro_f1 = float(overall["macro_f1"])
    sparse_precision = float(sparse["sparse_precision"])
    correct_reward_events = int(sparse["correct_reward_events"])
    macro_gate_passed = macro_f1 > request.gate_macro_f1
    sparse_gate_passed = (
        sparse_precision >= request.minimum_sparse_precision and correct_reward_events >= request.minimum_correct_events
    )
    return {
        "passed": macro_gate_passed and sparse_gate_passed,
        "macro_gate_passed": macro_gate_passed,
        "sparse_gate_passed": sparse_gate_passed,
        "macro_f1": macro_f1,
        "threshold": threshold,
        "sparse_precision": sparse_precision,
        "correct_reward_events": correct_reward_events,
    }


def _load_complete(path: Path, *, expected_gate: bool | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"invalid RM completion document: {path}") from error
    if not isinstance(payload, dict) or payload.get("status") != "complete":
        raise RuntimeError(f"RM completion document is not complete: {path}")
    gate_passed = payload.get("gate_passed")
    if not isinstance(gate_passed, bool):
        raise RuntimeError(f"RM completion document has no boolean gate result: {path}")
    if expected_gate is not None and gate_passed is not expected_gate:
        raise RuntimeError(f"RM completion document has an unexpected gate result: {path}")
    return payload


def _attempt_environment(attempt_root: Path) -> dict[str, str]:
    cache_root = attempt_root / "cache"
    tmp_root = attempt_root / "tmp"
    for directory in (
        attempt_root / "runtime",
        tmp_root,
        cache_root / "hf" / "hub",
        cache_root / "hf" / "transformers",
        cache_root / "torch",
        cache_root / "xdg",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    environment.update(
        {
            "TMPDIR": str(tmp_root),
            "HF_HOME": str(cache_root / "hf"),
            "HF_HUB_CACHE": str(cache_root / "hf" / "hub"),
            "TRANSFORMERS_CACHE": str(cache_root / "hf" / "transformers"),
            "TORCH_HOME": str(cache_root / "torch"),
            "XDG_CACHE_HOME": str(cache_root / "xdg"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
    )
    return environment


class _TrainPromoteActor:
    def __init__(self) -> None:
        self._process: subprocess.Popen[Any] | None = None
        self._process_lock = threading.Lock()
        self._attempt_roots: dict[int, Path] = {}

    def _run_command(
        self,
        command: Sequence[str],
        *,
        reward_package_root: Path,
        environment: Mapping[str, str],
    ) -> None:
        with self._process_lock:
            if self._process is not None:
                raise RuntimeError("RM actor already owns a subprocess")
            process = subprocess.Popen(
                _shared.build_parent_death_command(
                    command,
                    python_executable=sys.executable,
                ),
                cwd=str(reward_package_root),
                env=dict(environment),
                start_new_session=True,
            )
            self._process = process
        try:
            returncode = process.wait()
        except BaseException:
            _shared._terminate_process_group(process)
            raise
        finally:
            with self._process_lock:
                if self._process is process:
                    self._process = None
        if returncode != 0:
            raise subprocess.CalledProcessError(returncode, list(command))

    def run(
        self,
        expected_node_id: str,
        expected_reward_package_id: str,
        request: TrainPromoteRequest,
    ) -> dict[str, Any]:
        ray_module = _shared._import_ray()
        identity = _shared._require_actor_identity(ray_module, expected_node_id)
        reward_package_root = _shared._materialized_reward_package_root()
        _shared._require_materialized_reward_identity(
            reward_package_root,
            expected_package_id=expected_reward_package_id,
        )
        runtime = _shared._validate_actor_runtime(reward_package_root)
        _shared._run_cuda_bf16_smoke()

        if request.seed in self._attempt_roots:
            raise FileExistsError(f"seed {request.seed} already has a retained attempt")
        attempt_root = (
            Path("/tmp") / f"panda-rm-{request.attempt_id}-seed{request.seed}"
        )
        attempt_root.mkdir(mode=0o700, parents=False, exist_ok=False)
        try:
            environment = _attempt_environment(attempt_root)
            dataset_root = _extract_dataset_tar(
                request.dataset_tar,
                attempt_root / "extracted",
            )
            self._run_command(
                _train_command(
                    request,
                    attempt_root=attempt_root,
                    dataset_root=dataset_root,
                ),
                reward_package_root=reward_package_root,
                environment=environment,
            )
            candidate = _load_complete(attempt_root / "candidate" / "complete.json")
            if not (attempt_root / "candidate" / "S3_COMPLETE.json").is_file():
                raise RuntimeError("candidate publication has no local S3_COMPLETE evidence")

            topk_gate = _topk_gate_evidence(attempt_root / "candidate", request)

            common = {
                **identity,
                "cuda_device_names": list(runtime["cuda_device_names"]),
                "attempt_id": request.attempt_id,
                "seed": request.seed,
                "s3_workers": request.s3_workers,
                "s3_validation_mode": (
                    "bounded_parallel_sha256_readback"
                    if request.s3_require_sha256_readback
                    else "s5cmd_transport_checksum_size_inventory"
                ),
                "s3_require_sha256_readback": request.s3_require_sha256_readback,
                "candidate_s3_output_uri": request.candidate_s3_output_uri,
                "candidate_complete_uri": (
                    request.candidate_s3_output_uri + "/S3_COMPLETE.json"
                ),
                "candidate_metrics_uri": (
                    request.candidate_s3_output_uri + "/tuned_val_metrics.json"
                ),
                "candidate_checkpoint_uri": (
                    request.candidate_s3_output_uri + "/train/checkpoint.pt"
                ),
                "candidate_gate_passed": candidate["gate_passed"],
                "candidate_episode_macro_f1": candidate.get("gate_macro_f1"),
                "gate_macro_f1_target": request.gate_macro_f1,
                "top2_macro_f1": topk_gate["macro_f1"],
                "top2_threshold": topk_gate["threshold"],
                "top2_gate_passed": topk_gate["macro_gate_passed"],
                "sparse_precision": topk_gate["sparse_precision"],
                "correct_reward_events": topk_gate["correct_reward_events"],
                "sparse_gate_passed": topk_gate["sparse_gate_passed"],
            }
            if topk_gate["passed"] is not True:
                blockers = []
                if topk_gate["macro_gate_passed"] is not True:
                    blockers.append("strict_macro_f1")
                if topk_gate["sparse_gate_passed"] is not True:
                    blockers.append("sparse_safety")
                result = {
                    **common,
                    "status": "not_promoted",
                    "gate_passed": False,
                    "promotion_blockers": blockers,
                    "planned_deployment_s3_output_uri": (
                        request.deployment_s3_output_uri
                    ),
                    "returncode": 0,
                }
                self._attempt_roots[request.seed] = attempt_root
                return result
            self._run_command(
                _promote_command(request, attempt_root=attempt_root),
                reward_package_root=reward_package_root,
                environment=environment,
            )
            deployment = _load_complete(
                attempt_root / "deployment" / "complete.json",
                expected_gate=True,
            )
            if not (attempt_root / "deployment" / "S3_COMPLETE.json").is_file():
                raise RuntimeError(
                    "deployment publication has no local S3_COMPLETE evidence"
                )
            result = {
                **common,
                "status": "promoted",
                "gate_passed": True,
                "deployment_top2_macro_f1": deployment.get("gate_macro_f1"),
                "deployment_s3_output_uri": request.deployment_s3_output_uri,
                "deployment_complete_uri": (
                    request.deployment_s3_output_uri + "/S3_COMPLETE.json"
                ),
                "deployment_metrics_uri": (
                    request.deployment_s3_output_uri
                    + "/tuned_val_topk_metrics.json"
                ),
                "deployment_checkpoint_uri": (
                    request.deployment_s3_output_uri
                    + "/deployment/final/checkpoint.pt"
                ),
                "deployment_checkpoint_sha256": deployment.get(
                    "deployment_checkpoint_sha256"
                ),
                "deployment_threshold": deployment.get("deployment_threshold"),
                "returncode": 0,
            }
            self._attempt_roots[request.seed] = attempt_root
            return result
        finally:
            if self._attempt_roots.get(request.seed) != attempt_root:
                shutil.rmtree(attempt_root, ignore_errors=True)

    def run_blind_test(
        self,
        expected_node_id: str,
        expected_reward_package_id: str,
        request: TrainPromoteRequest,
        *,
        fixed_top2_threshold: float,
        top_k: int,
        dataset_tar: Path,
        collection_complete: Path,
        dataset_sha256: str,
        validation_report_sha256: str,
        s3_output_uri: str,
    ) -> dict[str, Any]:
        ray_module = _shared._import_ray()
        identity = _shared._require_actor_identity(ray_module, expected_node_id)
        reward_package_root = _shared._materialized_reward_package_root()
        _shared._require_materialized_reward_identity(
            reward_package_root,
            expected_package_id=expected_reward_package_id,
        )
        runtime = _shared._validate_actor_runtime(reward_package_root)
        if not 0.0 <= fixed_top2_threshold <= 1.0:
            raise ValueError("fixed blind-test threshold must be in [0, 1]")
        if top_k != request.top_k:
            raise ValueError("blind-test top-k differs from calibration")
        if request.s3_workers not in WORKER_CANDIDATES:
            raise ValueError("blind test requires run-benchmarked S3 workers")
        if _file_sha256(dataset_tar) != dataset_sha256:
            raise ValueError("blind-test dataset SHA-256 changed after admission")
        admitted_dataset_sha, admitted_report_sha = _validate_blind_test_collection(
            dataset_tar,
            collection_complete,
        )
        if (
            admitted_dataset_sha != dataset_sha256
            or admitted_report_sha != validation_report_sha256
        ):
            raise ValueError("blind-test collection evidence changed after admission")

        attempt_root = self._attempt_roots.get(request.seed)
        if attempt_root is None or not attempt_root.is_dir():
            raise RuntimeError("selected calibration attempt is not retained")
        try:
            environment = _attempt_environment(attempt_root)
            dataset_root = _extract_dataset_tar(
                dataset_tar,
                attempt_root / "blind_test_extracted",
            )
            records = build_standard_lerobot_v21_episode_records(
                dataset_root,
                expected_policy_version=request.expected_policy_version,
                expected_episode_repeats=(0,),
                expected_policy_rng_replica_id=5,
            )
            blind_root = attempt_root / "blind_test"
            blind_root.mkdir(mode=0o700)
            manifest_path = blind_root / "external_test_manifest.json"
            _write_json(
                manifest_path,
                {
                    "format_version": 1,
                    "num_folds": 1,
                    "strategy": "external_policy_rng_replica_test",
                    "purpose": "blind_test_only",
                    "policy_rng_replica_id": 5,
                    "dataset_archive_sha256": dataset_sha256,
                    "collection_complete_sha256": _file_sha256(
                        collection_complete
                    ),
                    "validation_report_sha256": validation_report_sha256,
                    "episodes": [
                        {**record.to_dict(), "fold": 0}
                        for record in records
                    ],
                },
            )
            running_path = blind_root / "RUNNING.json"
            _write_json(
                running_path,
                {
                    "status": "running",
                    "selected_seed": request.seed,
                    "selection_data": "replica4_calibration_only",
                    "s3_output_uri": s3_output_uri,
                },
            )
            prepare_candidate_prefix(running_path, s3_output_uri)
            eval_dir = blind_root / "eval"
            self._run_command(
                _runner_command(
                    runtime_env_dir=attempt_root / "runtime" / "blind_test",
                    target_module="wm_reward_model.evaluate",
                    target_args=[
                        "--split-manifest",
                        str(attempt_root / "candidate" / "split_manifest.json"),
                        "--external-test-manifest",
                        str(manifest_path),
                        "--calibration-episode-indices-file",
                        str(
                            attempt_root
                            / "candidate"
                            / "tuned_val_episode_indices.json"
                        ),
                        "--expected-external-policy-rng-replica-id",
                        "5",
                        "--checkpoint",
                        str(attempt_root / "candidate" / "train" / "checkpoint.pt"),
                        "--output-dir",
                        str(eval_dir),
                        "--batch-size",
                        str(request.eval_batch_size),
                        "--num-workers",
                        str(request.num_workers),
                        "--threshold",
                        str(fixed_top2_threshold),
                        "--allow-threshold-override",
                    ],
                ),
                reward_package_root=reward_package_root,
                environment=environment,
            )
            evaluated_episodes = _load_jsonl(eval_dir / "episodes.jsonl")
            windows = _load_jsonl(eval_dir / "windows.jsonl")
            _validate_evaluation_rows(records, evaluated_episodes, windows)
            top2_episodes, trace = running_top_k_mean_rows(
                windows,
                top_k=top_k,
            )
            episode_metrics = metrics_with_tasks(
                top2_episodes,
                threshold=fixed_top2_threshold,
            )
            sparse_metrics = sparse_reward_metrics_with_tasks(
                trace,
                threshold=fixed_top2_threshold,
                reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
            )
            evidence = {
                "status": "complete",
                "protocol": "policy_init_replica5_blind_test_v1",
                "selected_seed": request.seed,
                "selection_rule": (
                    "highest replica4 calibration running-top2 macro-F1; "
                    "then sparse precision; then lowest seed"
                ),
                "test_used_for_selection": False,
                "policy_rng_replica_id": 5,
                "episodes": 500,
                "dataset_archive_sha256": dataset_sha256,
                "validation_report_sha256": validation_report_sha256,
                "top_k": top_k,
                "fixed_calibration_threshold": fixed_top2_threshold,
                "episode_metrics": episode_metrics,
                "sparse_metrics": sparse_metrics,
                "manifest_sha256": _sha256(manifest_path),
            }
            _write_json(blind_root / "blind_test_metrics.json", evidence)
            _write_json(
                blind_root / "complete.json",
                {
                    "status": "complete",
                    "protocol": evidence["protocol"],
                    "selected_seed": request.seed,
                    "test_used_for_selection": False,
                    "episode_macro_f1": episode_metrics["overall"]["macro_f1"],
                    "sparse_precision": sparse_metrics["overall"][
                        "sparse_precision"
                    ],
                },
            )
            _write_json(
                blind_root / "OUTPUT_MANIFEST.json",
                _build_output_manifest(blind_root),
            )
            publication = publish_directory(
                blind_root,
                s3_output_uri,
                workers=request.s3_workers,
                require_sha256_readback=request.s3_require_sha256_readback,
                allow_staged_complete=False,
            )
            _write_json(
                blind_root / "S3_COMPLETE.json",
                {
                    "status": "complete",
                    "source_complete": "complete.json",
                    "output_manifest_sha256": _sha256(
                        blind_root / "OUTPUT_MANIFEST.json"
                    ),
                    "s3_output_uri": s3_output_uri,
                    "publication": publication,
                },
            )
            publish_complete_marker(blind_root, s3_output_uri)
            return {
                **identity,
                "cuda_device_names": list(runtime["cuda_device_names"]),
                "status": "complete",
                "selected_seed": request.seed,
                "test_used_for_selection": False,
                "policy_rng_replica_id": 5,
                "fixed_top2_threshold": fixed_top2_threshold,
                "top_k": top_k,
                "episode_metrics": episode_metrics,
                "sparse_metrics": sparse_metrics,
                "dataset_archive_sha256": dataset_sha256,
                "validation_report_sha256": validation_report_sha256,
                "s3_output_uri": s3_output_uri,
                "s3_complete_uri": s3_output_uri + "/S3_COMPLETE.json",
                "returncode": 0,
            }
        finally:
            for retained_root in self._attempt_roots.values():
                shutil.rmtree(retained_root, ignore_errors=True)
            self._attempt_roots.clear()

    def stop(self) -> bool:
        with self._process_lock:
            process = self._process
        stopped = process is not None
        if process is not None:
            _shared._terminate_process_group(process)
        for retained_root in self._attempt_roots.values():
            shutil.rmtree(retained_root, ignore_errors=True)
        self._attempt_roots.clear()
        return stopped


def _require_actor_result(
    result: object,
    *,
    request: TrainPromoteRequest,
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise RuntimeError("RM actor returned an invalid result")
    if result.get("node_id") != request.head_node_id:
        raise RuntimeError("RM actor returned the wrong node identity")
    if result.get("returncode") != 0:
        raise RuntimeError("RM actor did not report successful completion")
    gpu_ids = result.get("gpu_ids")
    if not isinstance(gpu_ids, list) or len(gpu_ids) != GPU_COUNT:
        raise RuntimeError("RM actor result does not own all 8 GPUs")
    if result.get("candidate_s3_output_uri") != request.candidate_s3_output_uri:
        raise RuntimeError("RM actor returned the wrong candidate S3 prefix")
    if result.get("candidate_complete_uri") != (
        request.candidate_s3_output_uri + "/S3_COMPLETE.json"
    ):
        raise RuntimeError("RM actor returned incomplete candidate publication evidence")
    if result.get("seed") != request.seed:
        raise RuntimeError("RM actor returned the wrong seed")
    if (
        result.get("s3_workers") != request.s3_workers
        or result.get("s3_require_sha256_readback")
        is not request.s3_require_sha256_readback
        or result.get("s3_validation_mode")
        != (
            "bounded_parallel_sha256_readback"
            if request.s3_require_sha256_readback
            else "s5cmd_transport_checksum_size_inventory"
        )
    ):
        raise RuntimeError("RM actor returned the wrong S3 publication policy")
    if type(result.get("candidate_gate_passed")) is not bool:
        raise RuntimeError("RM actor returned an invalid candidate gate result")
    try:
        top2_macro_f1 = float(result["top2_macro_f1"])
        top2_threshold = float(result["top2_threshold"])
        sparse_precision = float(result["sparse_precision"])
        correct_reward_events = result["correct_reward_events"]
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("RM actor returned invalid top-2 metrics") from error
    if (
        not math.isfinite(top2_macro_f1)
        or not math.isfinite(top2_threshold)
        or not math.isfinite(sparse_precision)
        or not 0.0 <= top2_macro_f1 <= 1.0
        or not 0.0 <= top2_threshold <= 1.0
        or not 0.0 <= sparse_precision <= 1.0
        or type(correct_reward_events) is not int
        or correct_reward_events < 0
        or type(result.get("top2_gate_passed")) is not bool
        or type(result.get("sparse_gate_passed")) is not bool
    ):
        raise RuntimeError("RM actor returned invalid top-2 metrics")
    status = result.get("status")
    if status == "not_promoted":
        if (
            result.get("gate_passed") is not False
            or (
                result.get("top2_gate_passed") is True
                and result.get("sparse_gate_passed") is True
            )
            or result.get("planned_deployment_s3_output_uri")
            != request.deployment_s3_output_uri
        ):
            raise RuntimeError("RM actor returned an invalid gate-failed result")
        blockers = result.get("promotion_blockers")
        expected_blockers = []
        if result["top2_gate_passed"] is False:
            expected_blockers.append("strict_macro_f1")
        if result["sparse_gate_passed"] is False:
            expected_blockers.append("sparse_safety")
        if blockers != expected_blockers:
            raise RuntimeError("RM actor returned no promotion blocker")
        return dict(result)
    if status != "promoted":
        raise RuntimeError("RM actor returned an unsupported terminal status")
    if result.get("deployment_s3_output_uri") != request.deployment_s3_output_uri:
        raise RuntimeError("RM actor returned the wrong deployment S3 prefix")
    try:
        deployment_macro_f1 = float(result["deployment_top2_macro_f1"])
        deployment_threshold = float(result["deployment_threshold"])
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("RM actor returned invalid deployment metrics") from error
    checkpoint_sha256 = result.get("deployment_checkpoint_sha256")
    if (
        result.get("gate_passed") is not True
        or result.get("top2_gate_passed") is not True
        or result.get("sparse_gate_passed") is not True
        or not math.isfinite(deployment_macro_f1)
        or deployment_macro_f1 <= request.gate_macro_f1
        or deployment_macro_f1 != top2_macro_f1
        or deployment_threshold != top2_threshold
        or result.get("deployment_complete_uri")
        != request.deployment_s3_output_uri + "/S3_COMPLETE.json"
        or result.get("deployment_checkpoint_uri")
        != request.deployment_s3_output_uri + "/deployment/final/checkpoint.pt"
        or not isinstance(checkpoint_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256) is None
    ):
        raise RuntimeError("RM actor returned incomplete promotion evidence")
    return dict(result)


def _select_best_result(results: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    promoted = [result for result in results if result.get("status") == "promoted"]
    if not promoted:
        return None
    best = max(
        promoted,
        key=lambda result: (
            float(result["deployment_top2_macro_f1"]),
            -int(result["seed"]),
        ),
    )
    return dict(best)


def _select_calibration_winner(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not results:
        raise ValueError("calibration winner selection requires completed trials")
    winner = max(
        results,
        key=lambda result: (
            float(result["top2_macro_f1"]),
            float(result["sparse_precision"]),
            -int(result["seed"]),
        ),
    )
    return dict(winner)


def _require_blind_test_result(
    result: object,
    *,
    selected: Mapping[str, Any],
    request: TrainPromoteSweepRequest,
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise RuntimeError("blind-test actor returned an invalid result")
    try:
        macro_f1 = float(result["episode_metrics"]["overall"]["macro_f1"])
        sparse_precision = float(
            result["sparse_metrics"]["overall"]["sparse_precision"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("blind-test actor returned invalid metrics") from error
    if (
        result.get("status") != "complete"
        or result.get("returncode") != 0
        or result.get("selected_seed") != selected.get("seed")
        or result.get("test_used_for_selection") is not False
        or result.get("policy_rng_replica_id") != 5
        or result.get("fixed_top2_threshold") != selected.get("top2_threshold")
        or result.get("top_k") != request.trials[0].top_k
        or result.get("dataset_archive_sha256")
        != request.blind_test_dataset_sha256
        or result.get("validation_report_sha256")
        != request.blind_test_validation_report_sha256
        or result.get("s3_output_uri") != request.blind_test_s3_output_uri
        or result.get("s3_complete_uri")
        != request.blind_test_s3_output_uri + "/S3_COMPLETE.json"
        or not isinstance(result.get("gpu_ids"), list)
        or len(result["gpu_ids"]) != GPU_COUNT
        or not math.isfinite(macro_f1)
        or not 0.0 <= macro_f1 <= 1.0
        or not math.isfinite(sparse_precision)
        or not 0.0 <= sparse_precision <= 1.0
    ):
        raise RuntimeError("blind-test actor result violates the sealed protocol")
    return dict(result)


def _run_driver(request: TrainPromoteSweepRequest) -> dict[str, Any]:
    ray_module = _shared._import_ray()
    affinity_class = _shared._import_node_affinity_strategy()
    with _shared._termination_signal_guard():
        actors: list[Any] = []
        ray_initialized = False
        cleanup_errors: list[BaseException] = []
        try:
            ray_module.init(address="auto")
            ray_initialized = True
            reward_package_root = _shared._materialized_reward_package_root()
            package_identity = _shared._materialized_reward_identity(
                reward_package_root
            )
            nodes = ray_module.nodes()
            if request.serial_single_node:
                selected = _select_sole_h100_node(
                    nodes,
                    num_cpus=request.trials[0].num_cpus,
                )
                node_id = str(selected["NodeID"])
                selected_trials = [
                    (replace(trial, head_node_id=node_id), node_id)
                    for trial in request.trials
                ]
            else:
                selected_trials = [
                    (
                        trial,
                        str(
                            _select_head_node(
                                nodes,
                                head_node_id=trial.head_node_id,
                                num_cpus=trial.num_cpus,
                            )["NodeID"]
                        ),
                    )
                    for trial in request.trials
                ]
            s3_workers = benchmark_s3_workers(
                request.trials[0].dataset_tar,
                request.trials[0].candidate_s3_output_uri,
            )
            selected_trials = [
                (replace(trial, s3_workers=s3_workers), node_id)
                for trial, node_id in selected_trials
            ]
            results: list[dict[str, Any]] = []
            trial_errors: list[dict[str, object]] = []
            actor_class = ray_module.remote(_TrainPromoteActor)
            if request.serial_single_node:
                trial, node_id = selected_trials[0]
                actor = actor_class.options(
                    num_gpus=GPU_COUNT,
                    num_cpus=trial.num_cpus,
                    runtime_env={"py_executable": _shared.SYSTEM_PYTHON_EXECUTABLE},
                    scheduling_strategy=affinity_class(node_id=node_id, soft=False),
                    max_restarts=0,
                    max_task_retries=0,
                    max_concurrency=2,
                ).remote()
                actors.append(actor)
                for trial, node_id in selected_trials:
                    try:
                        result = ray_module.get(
                            actor.run.remote(
                                node_id,
                                package_identity.package_id,
                                trial,
                            )
                        )
                        results.append(_require_actor_result(result, request=trial))
                    except Exception as error:
                        trial_errors.append(
                            {
                                "seed": trial.seed,
                                "node_id": trial.head_node_id,
                                "error_type": type(error).__name__,
                                "error": str(error),
                            }
                        )
                        break
            else:
                pending: dict[Any, tuple[TrainPromoteRequest, Any]] = {}
                for trial, node_id in selected_trials:
                    actor = actor_class.options(
                        num_gpus=GPU_COUNT,
                        num_cpus=trial.num_cpus,
                        runtime_env={"py_executable": _shared.SYSTEM_PYTHON_EXECUTABLE},
                        scheduling_strategy=affinity_class(node_id=node_id, soft=False),
                        max_restarts=0,
                        max_task_retries=0,
                        max_concurrency=2,
                    ).remote()
                    actors.append(actor)
                    result_ref = actor.run.remote(
                        node_id,
                        package_identity.package_id,
                        trial,
                    )
                    pending[result_ref] = (trial, actor)
                while pending:
                    ready, _ = ray_module.wait(list(pending), num_returns=1)
                    if not isinstance(ready, list) or len(ready) != 1:
                        raise RuntimeError("Ray returned invalid RM sweep readiness")
                    result_ref = ready[0]
                    try:
                        trial, _ = pending.pop(result_ref)
                    except KeyError as error:
                        raise RuntimeError(
                            "Ray returned an unknown RM sweep result"
                        ) from error
                    try:
                        result = ray_module.get(result_ref)
                        results.append(_require_actor_result(result, request=trial))
                    except Exception as error:
                        trial_errors.append(
                            {
                                "seed": trial.seed,
                                "node_id": trial.head_node_id,
                                "error_type": type(error).__name__,
                                "error": str(error),
                            }
                        )

            if trial_errors:
                raise RuntimeError(
                    "RM sweep had infrastructure or incomplete-result failures: "
                    + json.dumps(trial_errors, sort_keys=True)
                )
            results.sort(key=lambda result: int(result["seed"]))
            calibration_winner = _select_calibration_winner(results)
            selected_trial = next(
                trial
                for trial, _node_id in selected_trials
                if trial.seed == calibration_winner["seed"]
            )
            blind_test_raw = ray_module.get(
                actor.run_blind_test.remote(
                    selected_trial.head_node_id,
                    package_identity.package_id,
                    selected_trial,
                    fixed_top2_threshold=float(
                        calibration_winner["top2_threshold"]
                    ),
                    top_k=selected_trial.top_k,
                    dataset_tar=request.blind_test_dataset_tar,
                    collection_complete=request.blind_test_collection_complete,
                    dataset_sha256=request.blind_test_dataset_sha256,
                    validation_report_sha256=(
                        request.blind_test_validation_report_sha256
                    ),
                    s3_output_uri=request.blind_test_s3_output_uri,
                )
            )
            blind_test = _require_blind_test_result(
                blind_test_raw,
                selected=calibration_winner,
                request=request,
            )
            best = _select_best_result(results)
            return {
                "status": "complete",
                "attempt_id": request.attempt_id,
                "execution_mode": (
                    "serial_single_node"
                    if request.serial_single_node
                    else "parallel_distinct_nodes"
                ),
                "s3_workers": s3_workers,
                "s3_validation_mode": (
                    "bounded_parallel_sha256_readback"
                    if request.trials[0].s3_require_sha256_readback
                    else "s5cmd_transport_checksum_size_inventory"
                ),
                "s3_require_sha256_readback": (
                    request.trials[0].s3_require_sha256_readback
                ),
                "trial_count": len(results),
                "promoted_trial_count": sum(
                    result["status"] == "promoted" for result in results
                ),
                "trials": results,
                "best_trial": best,
                "calibration_winner": calibration_winner,
                "calibration_selection_rule": (
                    "highest replica4 calibration running-top2 macro-F1; "
                    "then sparse precision; then lowest seed"
                ),
                "test_used_for_selection": False,
                "blind_test": blind_test,
            }
        finally:
            active_exception = sys.exc_info()[0] is not None
            for actor in actors:
                try:
                    _shared._stop_and_kill_actor(ray_module, actor)
                except BaseException as error:
                    cleanup_errors.append(error)
            if ray_initialized:
                try:
                    ray_module.shutdown()
                except BaseException as error:
                    cleanup_errors.append(error)
            if cleanup_errors and not active_exception:
                raise cleanup_errors[0]


def main(argv: Sequence[str] | None = None) -> None:
    request = parse_request(argv)
    result = _run_driver(request)
    if request.driver_result_output is not None:
        with request.driver_result_output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
