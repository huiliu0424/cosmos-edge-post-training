"""Distributed episode-level evaluation for Panda reward-model checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Subset

from wm_reward_model.data import (
    PandaEvaluationEpisodeDataset,
    evaluation_window_ends,
    read_split_manifest,
    replace_video_paths,
    split_records,
)
from wm_reward_model.metrics import (
    aggregate_window_scores,
    metrics_with_tasks,
    sparse_reward_metrics_with_tasks,
)
from wm_reward_model.model import (
    load_checkpoint,
    preprocess_video_batch,
    success_probabilities,
)


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    device = (
        torch.device("cuda", local_rank)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    return world_size, rank, local_rank, device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--held-out-fold", type=int)
    selection.add_argument("--episode-indices-file")
    selection.add_argument("--external-test-manifest")
    parser.add_argument("--calibration-episode-indices-file")
    parser.add_argument("--expected-external-policy-rng-replica-id", type=int)
    parser.add_argument("--video-manifest")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--allow-threshold-override", action="store_true")
    parser.add_argument("--window-stride", type=int, default=4)
    parser.add_argument("--min-end-exclusive", type=int, default=64)
    return parser.parse_args()


def _select_and_validate_records(
    args, records, assignments, payload, *, verify_video_hashes: bool = True
):
    metadata = payload["metadata"]
    manifest_sha = hashlib.sha256(Path(args.split_manifest).read_bytes()).hexdigest()
    if metadata.get("split_manifest_sha256") != manifest_sha:
        raise ValueError("checkpoint and split manifest SHA256 do not match")
    train_ids = {int(value) for value in metadata["train_episode_indices"]}
    if args.external_test_manifest is not None:
        if (
            args.calibration_episode_indices_file is None
            or args.expected_external_policy_rng_replica_id is None
        ):
            raise ValueError(
                "external test evaluation requires calibration identities and "
                "the expected policy-RNG replica ID"
            )
        calibration_bytes = Path(
            args.calibration_episode_indices_file
        ).read_bytes()
        if metadata.get("excluded_episode_indices_sha256") != hashlib.sha256(
            calibration_bytes
        ).hexdigest():
            raise ValueError(
                "checkpoint calibration exclusion set does not match"
            )
        calibration_ids = {
            int(value) for value in json.loads(calibration_bytes)
        }
        all_ids = {record.episode_index for record in records}
        if train_ids != all_ids - calibration_ids or train_ids != {
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 0
        }:
            raise ValueError(
                "checkpoint training identities are not the exact replica-0..3 panel"
            )
        external_path = Path(args.external_test_manifest)
        external_payload = json.loads(external_path.read_text())
        if (
            external_payload.get("strategy")
            != "external_policy_rng_replica_test"
            or external_payload.get("policy_rng_replica_id")
            != args.expected_external_policy_rng_replica_id
            or external_payload.get("purpose") != "blind_test_only"
        ):
            raise ValueError("external test manifest identity contract is invalid")
        selected, external_assignments = read_split_manifest(external_path)
        if (
            len(selected) != 500
            or sorted(record.episode_index for record in selected)
            != list(range(500))
            or set(external_assignments.values()) != {0}
            or len({(record.task_id, record.init_state_id) for record in selected})
            != 500
            or {record.episode_repeat for record in selected} != {0}
        ):
            raise ValueError("external test manifest is not an exact 500-state panel")
        selection_name = (
            "external_policy_rng_replica_"
            f"{args.expected_external_policy_rng_replica_id}_blind_test"
        )
        return selected, selection_name
    if (
        args.calibration_episode_indices_file is not None
        or args.expected_external_policy_rng_replica_id is not None
    ):
        raise ValueError("external-test identity flags require an external test")
    if args.held_out_fold is not None:
        if metadata.get("held_out_fold") != args.held_out_fold:
            raise ValueError("checkpoint held-out fold does not match evaluation fold")
        _, selected = split_records(
            records, assignments, held_out_fold=args.held_out_fold
        )
        selection_name = f"fold_{args.held_out_fold}"
    else:
        index_bytes = Path(args.episode_indices_file).read_bytes()
        index_sha = hashlib.sha256(index_bytes).hexdigest()
        if metadata.get("excluded_episode_indices_sha256") != index_sha:
            raise ValueError("checkpoint exclusion set does not match evaluation set")
        selected_ids = [int(value) for value in json.loads(index_bytes)]
        if selected_ids != sorted(set(selected_ids)):
            raise ValueError("episode index file must be sorted and unique")
        by_id = {record.episode_index: record for record in records}
        if not set(selected_ids) <= set(by_id):
            raise ValueError("episode index file contains unknown identities")
        selected = [by_id[index] for index in selected_ids]
        selection_name = "deployment_calibration"
    selected_ids = {record.episode_index for record in selected}
    all_ids = {record.episode_index for record in records}
    if train_ids != all_ids - selected_ids:
        raise ValueError("checkpoint training identities are not the exact split complement")
    if args.video_manifest:
        selected = replace_video_paths(
            selected,
            args.video_manifest,
            verify_file_hashes=verify_video_hashes,
        )
        selection_name += "_generated_video"
    return selected, selection_name


def _window_clips(frames: torch.Tensor, ends: list[int], window: int = 8) -> torch.Tensor:
    indices = torch.tensor(
        [list(range(end - window, end)) for end in ends], dtype=torch.long
    )
    return frames[indices]


@torch.no_grad()
def main() -> None:
    args = parse_args()
    world_size, rank, _, device = _distributed()
    records, assignments = read_split_manifest(args.split_manifest)
    model, payload = load_checkpoint(args.checkpoint, map_location="cpu")
    selected, selection_name = _select_and_validate_records(
        args,
        records,
        assignments,
        payload,
        verify_video_hashes=rank == 0,
    )
    if world_size > 1:
        dist.barrier()
    contract_threshold = float(payload["contract"]["threshold"])
    if args.window_stride != int(payload["contract"]["window_stride"]):
        raise ValueError("window stride does not match checkpoint contract")
    if args.min_end_exclusive != int(payload["contract"]["min_end_exclusive"]):
        raise ValueError("minimum window end does not match checkpoint contract")
    if args.threshold is None:
        threshold = contract_threshold
    else:
        if not args.allow_threshold_override and args.threshold != contract_threshold:
            raise ValueError("threshold override requires --allow-threshold-override")
        threshold = args.threshold

    dataset = PandaEvaluationEpisodeDataset(selected)
    rank_dataset = Subset(dataset, range(rank, len(dataset), world_size))
    loader = DataLoader(
        rank_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    model = model.to(device).eval()
    local_rows: list[dict[str, int | float]] = []
    for batch in loader:
        front_frames = batch["front"][0]
        wrist_frames = batch["wrist"][0]
        length = int(batch["length"][0])
        ends = evaluation_window_ends(
            length,
            stride=args.window_stride,
            min_end_exclusive=args.min_end_exclusive,
        )
        first_success = int(batch["first_success_exclusive"][0])
        episode_index = int(batch["episode_index"][0])
        task_id = int(batch["task_id"][0])
        label = int(batch["label"][0])
        episode_rows: list[dict[str, int | float]] = []
        for offset in range(0, len(ends), args.batch_size):
            batch_ends = ends[offset : offset + args.batch_size]
            front = preprocess_video_batch(
                _window_clips(front_frames, batch_ends).to(
                    device, non_blocking=True
                )
            )
            wrist = preprocess_video_batch(
                _window_clips(wrist_frames, batch_ends).to(
                    device, non_blocking=True
                )
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                scores = success_probabilities(model(front, wrist)).cpu().tolist()
            for end, score in zip(batch_ends, scores, strict=True):
                episode_rows.append(
                    {
                        "episode_index": episode_index,
                        "task_id": task_id,
                        "label": label,
                        "window_label": int(
                            label == 1 and end >= first_success
                        ),
                        "first_success_exclusive": first_success,
                        "end_exclusive": end,
                        "score": float(score),
                    }
                )
        if [int(row["end_exclusive"]) for row in episode_rows] != ends:
            raise AssertionError(f"episode {episode_index} window identity changed")
        local_rows.extend(episode_rows)

    if world_size > 1:
        gathered: list[list[dict[str, int | float]] | None] = [None] * world_size
        dist.all_gather_object(gathered, local_rows)
        rows = [row for rank_rows in gathered if rank_rows for row in rank_rows]
    else:
        rows = local_rows
    if rank == 0:
        episodes = aggregate_window_scores(rows)
        expected_ids = sorted(record.episode_index for record in selected)
        if [int(row["episode_index"]) for row in episodes] != expected_ids:
            raise ValueError("evaluation did not produce the exact selected identities")
        metrics = metrics_with_tasks(episodes, threshold=threshold)
        temporal = sparse_reward_metrics_with_tasks(rows, threshold=threshold)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=False)
        with (output_dir / "windows.jsonl").open("w") as handle:
            for row in sorted(
                rows,
                key=lambda item: (item["episode_index"], item["end_exclusive"]),
            ):
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        with (output_dir / "episodes.jsonl").open("w") as handle:
            for row in episodes:
                row["selection"] = selection_name
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        summary = {
            "selection": selection_name,
            "split_manifest": {
                "path": str(Path(args.split_manifest).resolve()),
                "sha256": _file_sha256(args.split_manifest),
            },
            "external_test_manifest": (
                {
                    "path": str(Path(args.external_test_manifest).resolve()),
                    "sha256": _file_sha256(args.external_test_manifest),
                    "policy_rng_replica_id": (
                        args.expected_external_policy_rng_replica_id
                    ),
                }
                if args.external_test_manifest
                else None
            ),
            "checkpoint": {
                "path": str(Path(args.checkpoint).resolve()),
                "sha256": _file_sha256(args.checkpoint),
            },
            "video_manifest": (
                {
                    "path": str(Path(args.video_manifest).resolve()),
                    "sha256": _file_sha256(args.video_manifest),
                }
                if args.video_manifest
                else None
            ),
            "checkpoint_contract": payload["contract"],
            "threshold": threshold,
            "metrics": metrics,
            "sparse_reward_metrics": temporal,
        }
        (output_dir / "metrics.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(summary["metrics"]["overall"], sort_keys=True), flush=True)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
