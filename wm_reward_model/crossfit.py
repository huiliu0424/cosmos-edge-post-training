"""Train and evaluate leakage-safe Panda reward-model checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from wm_reward_model.data import (
    EpisodeRecord,
    build_deployment_calibration_ids,
    build_lerobot_episode_records,
    build_stratified_folds,
    evaluation_window_ends,
    read_split_manifest,
    write_split_manifest,
)
from wm_reward_model.metrics import (
    aggregate_window_scores,
    conservative_sparse_threshold,
    metrics_with_tasks,
    sparse_reward_metrics_with_tasks,
)

NUM_FOLDS = 3
DEPLOYMENT_CALIBRATION_FRACTION = 0.2
DEPLOYMENT_REWARD_DELIVERY_STRIDE = 16
S3_VERIFY_ATTEMPTS = 30
S3_VERIFY_DELAY_SECONDS = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--calibration-seed", type=int, default=314159)
    parser.add_argument("--minimum-deployment-precision", type=float, default=0.95)
    parser.add_argument("--minimum-deployment-correct-events", type=int, default=20)
    parser.add_argument("--expected-torch-version")
    parser.add_argument("--expected-transformers-version")
    parser.add_argument("--expected-av-version")
    parser.add_argument("--require-attempt-runtime", action="store_true")
    parser.add_argument("--finalize-existing-output", action="store_true")
    parser.add_argument("--s3-output-uri")
    return parser.parse_args()


def _s3_endpoint() -> str:
    return (
        os.environ.get("S3_ENDPOINT_URL")
        or os.environ.get("AWS_ENDPOINT_URL")
        or "https://pdx.s8k.io"
    )


def _s5cmd() -> str:
    executable = shutil.which("s5cmd")
    if executable is None:
        raise RuntimeError("S3 transfer requires s5cmd")
    return executable


def _s3_download_directory(source: str, destination: str) -> None:
    subprocess.run(
        [
            _s5cmd(),
            "--endpoint-url",
            _s3_endpoint(),
            "cp",
            source.rstrip("/") + "/*",
            destination.rstrip("/") + "/",
        ],
        check=True,
    )


def _s3_upload_directory(source: str, destination: str) -> None:
    subprocess.run(
        [
            _s5cmd(),
            "--endpoint-url",
            _s3_endpoint(),
            "cp",
            "--no-clobber",
            source.rstrip("/") + "/",
            destination.rstrip("/") + "/",
        ],
        check=True,
    )


def _s3_copy_file(source: str, destination: str) -> None:
    subprocess.run(
        [
            _s5cmd(),
            "--endpoint-url",
            _s3_endpoint(),
            "cp",
            "--no-clobber",
            source,
            destination,
        ],
        check=True,
    )


def _require_empty_s3_prefix(uri: str) -> None:
    result = subprocess.run(
        [
            _s5cmd(),
            "--endpoint-url",
            _s3_endpoint(),
            "ls",
            uri.rstrip("/") + "/*",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and result.stdout.strip():
        raise FileExistsError(f"S3 output prefix is not empty: {uri}")
    if result.returncode == 1 and "no object found" in result.stderr.lower():
        return
    if result.returncode != 0:
        raise RuntimeError(f"could not prove S3 output prefix is empty: {uri}")


def _verify_s3_directory(source: Path, destination: str) -> None:
    local = {
        str(path.relative_to(source)): path.stat().st_size
        for path in source.rglob("*")
        if path.is_file()
    }
    mismatch = "S3 listing was not attempted"
    for attempt in range(S3_VERIFY_ATTEMPTS):
        result = subprocess.run(
            [
                _s5cmd(),
                "--endpoint-url",
                _s3_endpoint(),
                "ls",
                destination.rstrip("/") + "/*",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            mismatch = (
                f"S3 listing failed with exit code {result.returncode}: "
                f"{result.stderr.strip()}"
            )
        else:
            remote: dict[str, int] = {}
            for line in result.stdout.splitlines():
                parts = line.split(maxsplit=3)
                if len(parts) != 4:
                    raise RuntimeError(
                        f"could not parse s5cmd listing line: {line}"
                    )
                _, _, size, relative_path = parts
                if relative_path in remote:
                    raise RuntimeError(
                        f"duplicate S3 object listing: {relative_path}"
                    )
                remote[relative_path] = int(size)
            if remote == local:
                return
            missing = sorted(set(local) - set(remote))
            extra = sorted(set(remote) - set(local))
            wrong_size = sorted(
                path
                for path in set(local) & set(remote)
                if local[path] != remote[path]
            )
            mismatch = (
                f"missing={missing}, extra={extra}, wrong_size={wrong_size}"
            )
        if attempt + 1 < S3_VERIFY_ATTEMPTS:
            time.sleep(S3_VERIFY_DELAY_SECONDS)
    raise RuntimeError(f"S3 output inventory mismatch: {mismatch}")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_model_input(model_dir: Path) -> dict[str, object]:
    provenance_path = model_dir / "MODEL_INPUT.json"
    provenance = json.loads(provenance_path.read_text())
    files = provenance.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("MODEL_INPUT.json must contain non-empty files hashes")
    declared_names = set(files)
    if any(
        not isinstance(name, str)
        or Path(name).name != name
        or name in {"", ".", "..", "MODEL_INPUT.json"}
        for name in declared_names
    ):
        raise ValueError("MODEL_INPUT.json file names must be safe root-level names")
    actual_names = {
        path.name
        for path in model_dir.iterdir()
        if path.is_file() and path.name != "MODEL_INPUT.json"
    }
    if declared_names != actual_names:
        raise ValueError(
            "MODEL_INPUT.json inventory mismatch: "
            f"declared={sorted(declared_names)}, actual={sorted(actual_names)}"
        )
    for name, expected in files.items():
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(character not in "0123456789abcdef" for character in expected)
        ):
            raise ValueError(f"invalid SHA256 declaration for {name}")
        path = model_dir / str(name)
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f"model input hash mismatch for {name}: {actual} != {expected}"
            )
    return provenance


def _materialize_model(
    model_name_or_path: str,
) -> tuple[str, str | None, dict[str, object] | None]:
    if not model_name_or_path.startswith("s3://"):
        return model_name_or_path, None, None
    model_dir = Path(tempfile.mkdtemp(prefix="panda-rm-videomae-"))
    _s3_download_directory(model_name_or_path, str(model_dir))
    provenance = _verify_model_input(model_dir)
    return str(model_dir), model_name_or_path, provenance


def _runtime_provenance(args: argparse.Namespace) -> dict[str, str]:
    import av
    import transformers

    versions = {
        "python": ".".join(str(value) for value in sys.version_info[:3]),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "av": av.__version__,
        "python_prefix": str(Path(sys.prefix).resolve()),
    }
    attempt_runtime = os.environ.get("WM_RM_ATTEMPT_RUNTIME")
    if args.require_attempt_runtime:
        if attempt_runtime is None:
            raise RuntimeError("attempt-local runtime environment is required")
        if Path(attempt_runtime).resolve() != Path(sys.prefix).resolve():
            raise RuntimeError("Python prefix does not match attempt-local runtime")
    expected = {
        "torch": args.expected_torch_version,
        "transformers": args.expected_transformers_version,
        "av": args.expected_av_version,
    }
    for package, expected_version in expected.items():
        if expected_version is not None and versions[package] != expected_version:
            raise RuntimeError(
                f"{package} version {versions[package]} does not match "
                f"required {expected_version}"
            )
    return versions


def _torchrun(nproc: int, module: str, arguments: list[str]) -> None:
    if nproc <= 0:
        raise ValueError("nproc-per-node must be positive")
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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _validate_evaluation_rows(
    records: list[EpisodeRecord],
    episodes: list[dict[str, Any]],
    windows: list[dict[str, Any]],
) -> None:
    expected_by_id = {record.episode_index: record for record in records}
    episode_ids = [int(row["episode_index"]) for row in episodes]
    if sorted(episode_ids) != sorted(expected_by_id) or len(set(episode_ids)) != len(
        episode_ids
    ):
        raise ValueError("episode output identities do not exactly match the held-out set")
    windows_by_id: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in windows:
        episode_index = int(row["episode_index"])
        if episode_index not in expected_by_id:
            raise ValueError(f"unknown window episode {episode_index}")
        windows_by_id[episode_index].append(row)
    if set(windows_by_id) != set(expected_by_id):
        raise ValueError("window output identities do not exactly match the held-out set")
    for episode in episodes:
        record = expected_by_id[int(episode["episode_index"])]
        if (
            int(episode["task_id"]) != record.task_id
            or int(episode["label"]) != int(record.is_success)
        ):
            raise ValueError(f"episode metadata changed for {record.episode_index}")
    for episode_index, episode_windows in windows_by_id.items():
        record = expected_by_id[episode_index]
        actual_ends = sorted(int(row["end_exclusive"]) for row in episode_windows)
        expected_ends = evaluation_window_ends(record.length)
        if actual_ends != expected_ends:
            raise ValueError(f"window identity changed for episode {episode_index}")
        for row in episode_windows:
            if (
                int(row["task_id"]) != record.task_id
                or int(row["label"]) != int(record.is_success)
                or int(row["first_success_exclusive"])
                != (record.finish_frame_exclusive if record.is_success else -1)
            ):
                raise ValueError(f"window metadata changed for episode {episode_index}")


def _publish_deployment_checkpoint(
    candidate_path: Path,
    final_path: Path,
    *,
    threshold: float,
    calibration_path: Path,
    selection_metrics: dict[str, object],
    reward_delivery_stride: int = 1,
    contract_updates: dict[str, object] | None = None,
    metadata_updates: dict[str, object] | None = None,
    threshold_source: str = (
        "held_out_deployment_calibration_sparse_first_fire_"
        "action_chunk_delivery"
    ),
) -> dict[str, str]:
    candidate_sha256 = _sha256(candidate_path)
    payload = torch.load(candidate_path, map_location="cpu", weights_only=False)
    payload["contract"]["threshold"] = float(threshold)
    payload["contract"]["reward_delivery_stride"] = reward_delivery_stride
    payload["contract"].update(contract_updates or {})
    reserved_metadata = {
        "calibration_candidate_checkpoint_sha256",
        "checkpoint_role",
        "deployment_approved",
        "threshold_calibration_episode_indices_sha256",
        "threshold_selection_metrics",
        "threshold_source",
    }
    overlap = reserved_metadata.intersection(metadata_updates or {})
    if overlap:
        raise ValueError(
            f"deployment metadata updates contain reserved keys: {sorted(overlap)}"
        )
    payload["metadata"].update(metadata_updates or {})
    payload["metadata"].update(
        {
            "threshold_source": threshold_source,
            "threshold_calibration_episode_indices_sha256": _sha256(calibration_path),
            "threshold_selection_metrics": selection_metrics,
            "calibration_candidate_checkpoint_sha256": candidate_sha256,
            "checkpoint_role": "deployment_final",
            "deployment_approved": True,
        }
    )
    final_path.parent.mkdir(parents=True, exist_ok=False)
    temporary = final_path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, final_path)
    return {
        "candidate_checkpoint_sha256": candidate_sha256,
        "final_checkpoint_sha256": _sha256(final_path),
    }


def _build_output_manifest(output_dir: Path) -> dict[str, object]:
    files = {}
    for path in sorted(output_dir.rglob("*")):
        if path.is_file() and path.name not in {"OUTPUT_MANIFEST.json", "S3_COMPLETE.json"}:
            files[str(path.relative_to(output_dir))] = {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
    return {"format_version": 1, "files": files}


def _validate_calibration_split(
    records: list[EpisodeRecord], calibration_ids: list[int]
) -> None:
    expected_count = round(len(records) * DEPLOYMENT_CALIBRATION_FRACTION)
    if len(calibration_ids) != expected_count or len(set(calibration_ids)) != len(
        calibration_ids
    ):
        raise ValueError(
            f"expected {expected_count} unique calibration episodes, got {len(calibration_ids)}"
        )
    by_id = {record.episode_index: record for record in records}
    strata = Counter(
        (by_id[episode_index].task_id, by_id[episode_index].is_success)
        for episode_index in calibration_ids
    )
    full_strata = Counter((record.task_id, record.is_success) for record in records)
    for key, count in full_strata.items():
        expected = round(count * DEPLOYMENT_CALIBRATION_FRACTION)
        if strata[key] != expected:
            raise ValueError(
                f"calibration stratum {key} has {strata[key]} episodes, expected {expected}"
            )


def _finalize_deployment(
    *,
    args: argparse.Namespace,
    output_dir: Path,
    records: list[EpisodeRecord],
    runtime_provenance: dict[str, str],
    calibration_ids: list[int],
) -> None:
    calibration_path = output_dir / "deployment_calibration_episode_indices.json"
    deployment_dir = output_dir / "deployment"
    deployment_train_dir = deployment_dir / "candidate_train_not_for_use"
    deployment_eval_dir = deployment_dir / "calibration_eval"
    candidate_checkpoint = deployment_train_dir / "checkpoint.pt"
    for required in (
        calibration_path,
        candidate_checkpoint,
        deployment_train_dir / "complete.json",
        deployment_eval_dir / "windows.jsonl",
        deployment_eval_dir / "episodes.jsonl",
        deployment_eval_dir / "metrics.json",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    for forbidden in (
        output_dir / "complete.json",
        output_dir / "OUTPUT_MANIFEST.json",
        output_dir / "S3_COMPLETE.json",
        deployment_dir / "final",
        deployment_dir / "checkpoint_publication.json",
        deployment_dir / "calibration_metrics_selected_threshold.json",
    ):
        if forbidden.exists():
            raise FileExistsError(forbidden)

    calibration_records = [
        record for record in records if record.episode_index in set(calibration_ids)
    ]
    calibration_windows = _load_jsonl(deployment_eval_dir / "windows.jsonl")
    calibration_episodes = _load_jsonl(deployment_eval_dir / "episodes.jsonl")
    _validate_evaluation_rows(
        calibration_records, calibration_episodes, calibration_windows
    )
    threshold_selection = conservative_sparse_threshold(
        calibration_windows,
        minimum_precision=args.minimum_deployment_precision,
        minimum_correct_events=args.minimum_deployment_correct_events,
        reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    )
    deployment_threshold = float(threshold_selection["threshold"])
    selected_calibration_metrics = {
        "protocol": "held_out_deployment_calibration_not_rm_test",
        "minimum_sparse_first_fire_precision": args.minimum_deployment_precision,
        "minimum_correct_reward_events": args.minimum_deployment_correct_events,
        "reward_delivery_stride": DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        "threshold": deployment_threshold,
        "episode_metrics": metrics_with_tasks(
            aggregate_window_scores(calibration_windows),
            threshold=deployment_threshold,
        ),
        "sparse_reward_metrics": sparse_reward_metrics_with_tasks(
            calibration_windows,
            threshold=deployment_threshold,
            reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        ),
    }
    _write_json(
        deployment_dir / "calibration_metrics_selected_threshold.json",
        selected_calibration_metrics,
    )
    deployment_checkpoint = deployment_dir / "final" / "checkpoint.pt"
    checkpoint_publication = _publish_deployment_checkpoint(
        candidate_checkpoint,
        deployment_checkpoint,
        threshold=deployment_threshold,
        calibration_path=calibration_path,
        selection_metrics=threshold_selection,
        reward_delivery_stride=DEPLOYMENT_REWARD_DELIVERY_STRIDE,
    )
    _write_json(
        deployment_dir / "checkpoint_publication.json", checkpoint_publication
    )
    candidate_checkpoint.unlink()
    if args.s3_output_uri:
        deployment_uri = args.s3_output_uri.rstrip("/") + "/deployment"
        _require_empty_s3_prefix(deployment_uri)
        _s3_upload_directory(str(deployment_dir), deployment_uri)

    complete = {
        "status": "complete",
        "episodes": len(records),
        "folds": NUM_FOLDS,
        "formal_rm_test": "3_fold_oof_fixed_threshold_0.5",
        "deployment_train_episodes": len(records) - len(calibration_ids),
        "deployment_calibration_episodes": len(calibration_ids),
        "deployment_threshold": deployment_threshold,
        "reward_delivery_stride": DEPLOYMENT_REWARD_DELIVERY_STRIDE,
        "minimum_deployment_precision": args.minimum_deployment_precision,
        "minimum_deployment_correct_events": args.minimum_deployment_correct_events,
        "runtime_provenance": runtime_provenance,
        "deployment_checkpoint": str(
            deployment_checkpoint.relative_to(output_dir)
        ),
        "deployment_checkpoint_sha256": _sha256(deployment_checkpoint),
        "checkpoint_publication": checkpoint_publication,
    }
    _write_json(output_dir / "complete.json", complete)
    output_manifest = _build_output_manifest(output_dir)
    _write_json(output_dir / "OUTPUT_MANIFEST.json", output_manifest)
    if args.s3_output_uri:
        _s3_upload_directory(str(output_dir), args.s3_output_uri)
        _verify_s3_directory(output_dir, args.s3_output_uri)
        upload_marker = output_dir / "S3_COMPLETE.json"
        _write_json(
            upload_marker,
            {
                "status": "complete",
                "source_complete": "complete.json",
                "output_manifest_sha256": _sha256(
                    output_dir / "OUTPUT_MANIFEST.json"
                ),
                "s3_output_uri": args.s3_output_uri,
            },
        )
        _s3_copy_file(
            str(upload_marker), args.s3_output_uri.rstrip("/") + "/S3_COMPLETE.json"
        )
        _verify_s3_directory(output_dir, args.s3_output_uri)


def _finalize_existing_output(
    args: argparse.Namespace,
    *,
    output_dir: Path,
    runtime_provenance: dict[str, str],
) -> None:
    if not output_dir.is_dir():
        raise FileNotFoundError(output_dir)
    split_manifest = output_dir / "split_manifest.json"
    oof_episodes_path = output_dir / "oof_episodes.jsonl"
    oof_windows_path = output_dir / "oof_windows.jsonl"
    oof_metrics_path = output_dir / "oof_metrics.json"
    calibration_path = output_dir / "deployment_calibration_episode_indices.json"
    for required in (
        output_dir / "RUNNING.json",
        split_manifest,
        oof_episodes_path,
        oof_windows_path,
        oof_metrics_path,
        calibration_path,
    ):
        if not required.is_file():
            raise FileNotFoundError(required)

    records = build_lerobot_episode_records(args.dataset_root)
    stored_records, assignments = read_split_manifest(split_manifest)
    if [record.to_dict() for record in stored_records] != [
        record.to_dict() for record in records
    ]:
        raise ValueError("existing split manifest records do not match the dataset")
    if set(assignments) != {record.episode_index for record in records}:
        raise ValueError("existing split manifest assignments are incomplete")
    _validate_evaluation_rows(
        records,
        _load_jsonl(oof_episodes_path),
        _load_jsonl(oof_windows_path),
    )
    oof_metrics = json.loads(oof_metrics_path.read_text())
    if oof_metrics.get("protocol") != (
        "3_fold_task_label_stratified_out_of_fold_fixed_threshold"
    ):
        raise ValueError("existing OOF metrics protocol mismatch")
    training_runtime_provenance = oof_metrics.get("runtime_provenance")
    if not isinstance(training_runtime_provenance, dict):
        raise ValueError("existing OOF runtime provenance is invalid")
    for field in ("python", "torch", "transformers", "av"):
        if training_runtime_provenance.get(field) != runtime_provenance.get(field):
            raise ValueError(
                f"existing OOF runtime {field} does not match finalizer runtime"
            )

    calibration_ids = json.loads(calibration_path.read_text())
    if (
        not isinstance(calibration_ids, list)
        or calibration_ids != sorted(calibration_ids)
        or len(calibration_ids) != len(set(calibration_ids))
        or any(not isinstance(value, int) for value in calibration_ids)
    ):
        raise ValueError("existing deployment calibration identities are invalid")
    _validate_calibration_split(records, calibration_ids)
    candidate = (
        output_dir
        / "deployment"
        / "candidate_train_not_for_use"
        / "checkpoint.pt"
    )
    payload = torch.load(candidate, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata", {})
    if (
        metadata.get("checkpoint_role") != "deployment_calibration_candidate"
        or metadata.get("deployment_approved") is not False
        or metadata.get("excluded_episode_indices") != calibration_ids
    ):
        raise ValueError("existing deployment candidate checkpoint metadata mismatch")
    _finalize_deployment(
        args=args,
        output_dir=output_dir,
        records=records,
        runtime_provenance=training_runtime_provenance,
        calibration_ids=calibration_ids,
    )


def main() -> None:
    args = parse_args()
    if not 0.0 < args.minimum_deployment_precision <= 1.0:
        raise ValueError("minimum-deployment-precision must be in (0, 1]")
    if args.minimum_deployment_correct_events <= 0:
        raise ValueError("minimum-deployment-correct-events must be positive")
    runtime_provenance = _runtime_provenance(args)
    output_dir = Path(args.output_dir).resolve()
    if args.finalize_existing_output:
        _finalize_existing_output(
            args,
            output_dir=output_dir,
            runtime_provenance=runtime_provenance,
        )
        return
    output_dir.mkdir(parents=True, exist_ok=False)
    if args.s3_output_uri:
        _require_empty_s3_prefix(args.s3_output_uri)
        _write_json(
            output_dir / "RUNNING.json",
            {
                "status": "running",
                "s3_output_uri": args.s3_output_uri,
            },
        )
        _s3_copy_file(
            str(output_dir / "RUNNING.json"),
            args.s3_output_uri.rstrip("/") + "/RUNNING.json",
        )
        _verify_s3_directory(output_dir, args.s3_output_uri)
    model_path, model_source_uri, model_provenance = _materialize_model(
        args.model_name_or_path
    )
    records = build_lerobot_episode_records(args.dataset_root)
    assignments = build_stratified_folds(
        records, num_folds=NUM_FOLDS, seed=args.seed
    )
    split_manifest = output_dir / "split_manifest.json"
    write_split_manifest(
        split_manifest,
        records,
        assignments,
        num_folds=NUM_FOLDS,
        seed=args.seed,
    )

    common_train = [
        "--split-manifest",
        str(split_manifest),
        "--model-name-or-path",
        model_path,
        "--max-steps",
        str(args.max_steps),
        "--batch-size",
        str(args.train_batch_size),
        "--num-workers",
        str(args.num_workers),
        "--seed",
        str(args.seed),
    ]
    if model_source_uri is not None:
        common_train.extend(["--model-source-uri", model_source_uri])
    common_eval = [
        "--split-manifest",
        str(split_manifest),
        "--batch-size",
        str(args.eval_batch_size),
        "--num-workers",
        str(args.num_workers),
    ]

    oof_episodes: list[dict[str, Any]] = []
    oof_windows: list[dict[str, Any]] = []
    for fold in range(NUM_FOLDS):
        fold_dir = output_dir / f"fold_{fold}"
        train_dir = fold_dir / "train"
        eval_dir = fold_dir / "eval"
        fold_dir.mkdir()
        _torchrun(
            args.nproc_per_node,
            "wm_reward_model.train",
            [
                *common_train,
                "--held-out-fold",
                str(fold),
                "--output-dir",
                str(train_dir),
            ],
        )
        if args.s3_output_uri:
            fold_train_uri = (
                args.s3_output_uri.rstrip("/") + f"/fold_{fold}/train"
            )
            _require_empty_s3_prefix(fold_train_uri)
            _s3_upload_directory(str(train_dir), fold_train_uri)
        _torchrun(
            args.nproc_per_node,
            "wm_reward_model.evaluate",
            [
                *common_eval,
                "--held-out-fold",
                str(fold),
                "--checkpoint",
                str(train_dir / "checkpoint.pt"),
                "--output-dir",
                str(eval_dir),
            ],
        )
        held_out = [
            record
            for record in records
            if assignments[record.episode_index] == fold
        ]
        fold_episodes = _load_jsonl(eval_dir / "episodes.jsonl")
        fold_windows = _load_jsonl(eval_dir / "windows.jsonl")
        _validate_evaluation_rows(held_out, fold_episodes, fold_windows)
        if args.s3_output_uri:
            fold_eval_uri = (
                args.s3_output_uri.rstrip("/") + f"/fold_{fold}/eval"
            )
            _require_empty_s3_prefix(fold_eval_uri)
            _s3_upload_directory(str(eval_dir), fold_eval_uri)
        oof_episodes.extend(fold_episodes)
        oof_windows.extend(fold_windows)

    oof_episodes.sort(key=lambda row: int(row["episode_index"]))
    oof_windows.sort(
        key=lambda row: (int(row["episode_index"]), int(row["end_exclusive"]))
    )
    _validate_evaluation_rows(records, oof_episodes, oof_windows)
    _write_jsonl(output_dir / "oof_episodes.jsonl", oof_episodes)
    _write_jsonl(output_dir / "oof_windows.jsonl", oof_windows)
    oof_summary = {
        "protocol": "3_fold_task_label_stratified_out_of_fold_fixed_threshold",
        "model_source_uri": model_source_uri,
        "model_provenance": model_provenance,
        "runtime_provenance": runtime_provenance,
        "primary_threshold": 0.5,
        "episode_metrics": metrics_with_tasks(oof_episodes, threshold=0.5),
        "sparse_reward_metrics": sparse_reward_metrics_with_tasks(
            oof_windows, threshold=0.5
        ),
    }
    _write_json(output_dir / "oof_metrics.json", oof_summary)

    calibration_ids = build_deployment_calibration_ids(
        records,
        fraction=DEPLOYMENT_CALIBRATION_FRACTION,
        seed=args.calibration_seed,
    )
    _validate_calibration_split(records, calibration_ids)
    calibration_path = output_dir / "deployment_calibration_episode_indices.json"
    _write_json(calibration_path, calibration_ids)
    deployment_dir = output_dir / "deployment"
    deployment_dir.mkdir()
    deployment_train_dir = deployment_dir / "candidate_train_not_for_use"
    deployment_eval_dir = deployment_dir / "calibration_eval"
    _torchrun(
        args.nproc_per_node,
        "wm_reward_model.train",
        [
            *common_train,
            "--held-out-fold",
            "all",
            "--exclude-episode-indices",
            str(calibration_path),
            "--output-dir",
            str(deployment_train_dir),
        ],
    )
    _torchrun(
        args.nproc_per_node,
        "wm_reward_model.evaluate",
        [
            *common_eval,
            "--episode-indices-file",
            str(calibration_path),
            "--checkpoint",
            str(deployment_train_dir / "checkpoint.pt"),
            "--output-dir",
            str(deployment_eval_dir),
        ],
    )
    _finalize_deployment(
        args=args,
        output_dir=output_dir,
        records=records,
        runtime_provenance=runtime_provenance,
        calibration_ids=calibration_ids,
    )


if __name__ == "__main__":
    main()
