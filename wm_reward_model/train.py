"""Distributed training entrypoint for the dual-view Panda VideoMAE."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from wm_reward_model.data import (
    PandaDenseSameStateHardTemporalPairDataset,
    PandaDenseTrainingWindowDataset,
    PandaTrainingWindowDataset,
    read_split_manifest,
    split_records,
)
from wm_reward_model.model import (
    DualViewVideoMAE,
    preprocess_video_batch,
    save_checkpoint,
)


def _distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    return world_size, rank, local_rank, device


def _seed_everything(seed: int, rank: int) -> None:
    value = seed + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _load_pretrained(
    model_name_or_path: str, *, world_size: int, rank: int
) -> DualViewVideoMAE:
    # Rank 0 populates the shared node-local Hugging Face cache before peers load.
    if world_size == 1 or rank == 0:
        model = DualViewVideoMAE.from_pretrained(model_name_or_path)
    else:
        model = None
    if world_size > 1:
        dist.barrier()
        if rank != 0:
            model = DualViewVideoMAE.from_pretrained(model_name_or_path)
        dist.barrier()
    assert model is not None
    return model


def _mean_across_ranks(value: torch.Tensor, world_size: int) -> float:
    reduced = value.detach().float()
    if world_size > 1:
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        reduced /= world_size
    return float(reduced.item())


def _parse_fold(value: str) -> int | None:
    return None if value == "all" else int(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--held-out-fold", default="all")
    parser.add_argument("--exclude-episode-indices")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name-or-path", default="MCG-NJU/videomae-base")
    parser.add_argument("--model-source-uri")
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-GPU episode windows")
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
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    return parser.parse_args()


def _training_loader_batch_size(
    sampling_mode: str, per_gpu_window_batch_size: int
) -> int:
    if sampling_mode == "dense_stride4_same_state_hard_temporal":
        if per_gpu_window_batch_size != 2:
            raise ValueError(
                "dense_stride4_same_state_hard_temporal requires --batch-size 2 "
                "(one positive/negative pair per rank step)"
            )
        return 1
    return per_gpu_window_batch_size


def _flatten_hard_temporal_pair_batch(
    batch: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    front = batch["front"]
    wrist = batch["wrist"]
    labels = batch["label"]
    if (
        tuple(front.shape[:2]) != (1, 2)
        or tuple(wrist.shape[:2]) != (1, 2)
        or tuple(labels.shape) != (1, 2)
    ):
        raise ValueError("hard/temporal training requires exactly one pair per rank step")
    expected_labels = labels.new_tensor([[1, 0]])
    if not torch.equal(labels, expected_labels):
        raise ValueError("hard/temporal pair must contain positive then negative")
    return front[0], wrist[0], labels[0]


def _classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    focal_gamma: float,
) -> torch.Tensor:
    if focal_gamma < 0.0:
        raise ValueError("focal-gamma must be non-negative")
    losses = F.cross_entropy(logits, labels, reduction="none")
    if focal_gamma == 0.0:
        return losses.mean()
    target_probabilities = torch.softmax(logits.float(), dim=-1).gather(
        1, labels[:, None]
    )[:, 0]
    return ((1.0 - target_probabilities) ** focal_gamma * losses).mean()


def main() -> None:
    args = parse_args()
    if args.focal_gamma < 0.0:
        raise ValueError("focal-gamma must be non-negative")
    held_out_fold = _parse_fold(args.held_out_fold)
    world_size, rank, local_rank, device = _distributed()
    _seed_everything(args.seed, rank)
    torch.set_float32_matmul_precision("high")

    records, assignments = read_split_manifest(args.split_manifest)
    excluded_episode_indices: list[int] = []
    excluded_sha256 = None
    if args.exclude_episode_indices:
        if held_out_fold is not None:
            raise ValueError(
                "--exclude-episode-indices and a numeric --held-out-fold are mutually exclusive"
            )
        excluded_bytes = Path(args.exclude_episode_indices).read_bytes()
        parsed_exclusions = [int(value) for value in json.loads(excluded_bytes)]
        excluded_episode_indices = sorted(parsed_exclusions)
        if parsed_exclusions != excluded_episode_indices or len(
            set(parsed_exclusions)
        ) != len(parsed_exclusions):
            raise ValueError("excluded episode indices must be sorted and unique")
        excluded_sha256 = hashlib.sha256(excluded_bytes).hexdigest()
        expected = {record.episode_index for record in records}
        if not set(excluded_episode_indices) < expected:
            raise ValueError("excluded episode indices must be a strict subset of records")
        excluded_set = set(excluded_episode_indices)
        train_records = [
            record
            for record in records
            if record.episode_index not in excluded_set
        ]
    else:
        train_records, _ = split_records(
            records, assignments, held_out_fold=held_out_fold
        )
    if args.sampling_mode == "wmpo_pair":
        dataset = PandaTrainingWindowDataset(
            train_records,
            negative_variants=args.negative_variants,
            seed=args.seed,
        )
    elif args.sampling_mode == "dense_stride4":
        dataset = PandaDenseTrainingWindowDataset(train_records)
    elif args.sampling_mode == "dense_stride4_same_state_hard_temporal":
        dataset = PandaDenseSameStateHardTemporalPairDataset(train_records)
    else:
        raise ValueError(f"unsupported sampling mode: {args.sampling_mode}")
    loader_batch_size = _training_loader_batch_size(
        args.sampling_mode, args.batch_size
    )
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
        if world_size > 1
        else None
    )
    loader = DataLoader(
        dataset,
        batch_size=loader_batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        drop_last=True,
    )

    model = _load_pretrained(
        args.model_name_or_path, world_size=world_size, rank=rank
    ).to(device)
    wrapped: DualViewVideoMAE | DistributedDataParallel
    if world_size > 1:
        wrapped = DistributedDataParallel(model, device_ids=[local_rank])
    else:
        wrapped = model
    optimizer = torch.optim.AdamW(
        wrapped.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    output_dir = Path(args.output_dir)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=False)
        log_file = (output_dir / "train.jsonl").open("w")
    else:
        log_file = None
    if world_size > 1:
        dist.barrier()

    global_step = 0
    epoch = 0
    start_time = time.monotonic()
    while global_step < args.max_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            if args.sampling_mode == "dense_stride4_same_state_hard_temporal":
                front_frames, wrist_frames, labels = (
                    _flatten_hard_temporal_pair_batch(batch)
                )
            else:
                front_frames = batch["front"]
                wrist_frames = batch["wrist"]
                labels = batch["label"]
            front = preprocess_video_batch(
                front_frames.to(device, non_blocking=True)
            )
            wrist = preprocess_video_batch(
                wrist_frames.to(device, non_blocking=True)
            )
            labels = labels.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = wrapped(front, wrist)
                loss = _classification_loss(
                    logits,
                    labels,
                    focal_gamma=args.focal_gamma,
                )
            loss.backward()
            optimizer.step()
            global_step += 1
            if global_step % args.log_every == 0 or global_step == 1:
                mean_loss = _mean_across_ranks(loss, world_size)
                if rank == 0:
                    row = {
                        "step": global_step,
                        "epoch": epoch,
                        "loss": mean_loss,
                        "elapsed_seconds": time.monotonic() - start_time,
                    }
                    assert log_file is not None
                    log_file.write(json.dumps(row, sort_keys=True) + "\n")
                    log_file.flush()
                    print(json.dumps(row, sort_keys=True), flush=True)
            if global_step >= args.max_steps:
                break
        epoch += 1

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        unwrapped = wrapped.module if isinstance(wrapped, DistributedDataParallel) else wrapped
        manifest_bytes = Path(args.split_manifest).read_bytes()
        metadata: dict[str, Any] = {
            "model_name_or_path": args.model_name_or_path,
            "model_source_uri": args.model_source_uri,
            "held_out_fold": held_out_fold,
            "excluded_episode_indices": excluded_episode_indices,
            "excluded_episode_indices_sha256": excluded_sha256,
            "checkpoint_role": (
                "deployment_calibration_candidate"
                if excluded_episode_indices
                else "crossfit_fold_model"
            ),
            "deployment_approved": False if excluded_episode_indices else None,
            "train_episode_indices": [row.episode_index for row in train_records],
            "split_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "max_steps": args.max_steps,
            "world_size": world_size,
            "batch_size_per_gpu": args.batch_size,
            "global_batch_size": world_size * args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "focal_gamma": args.focal_gamma,
            "sampling_mode": args.sampling_mode,
            "seed": args.seed,
        }
        if isinstance(dataset, PandaDenseSameStateHardTemporalPairDataset):
            metadata["training_pair_count"] = len(dataset)
            metadata["training_pair_kind_counts"] = dict(dataset.pair_kind_counts)
        save_checkpoint(
            str(output_dir / "checkpoint.pt"),
            unwrapped,
            threshold=args.threshold,
            metadata=metadata,
        )
        assert log_file is not None
        log_file.close()
        (output_dir / "complete.json").write_text(
            json.dumps({"global_step": global_step, "metadata": metadata}, indent=2)
            + "\n"
        )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
