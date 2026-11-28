"""Score corrected LIBERO successors with the quarantined official VideoMAE.

This is a diagnostic-only bridge between ``libero_rm_successor_replay`` and
the existing reward-model implementation.  It deliberately fixes the
deployment checkpoint, preprocessing, class mapping, threshold, and window
schedule.  It never selects a threshold or aggregation on frozen500.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from wm_reward_model.data import evaluation_window_ends
from wm_reward_model.libero_rm_frozen_diagnostics import (
    DEPLOYMENT_THRESHOLD,
    _aggregators,
    _binary_metrics,
    _trigger_metrics,
)
from wm_reward_model.model import (
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    NUM_FRAMES,
    load_checkpoint,
    preprocess_video_batch,
    success_probabilities,
)
from wm_reward_model.metrics import binary_metrics as official_binary_metrics
from wm_reward_model.service import (
    initial_online_reward_state,
    update_online_reward_state,
)


EXPECTED_CHECKPOINT_SHA256 = (
    "e07de65b3aabed1f9e18ae64e9ad5df1f31b065dbb80a388b56d2606754e52e9"
)
EXPECTED_DATASET_MANIFEST_SHA256 = (
    "88efbbac5db0b631cfa6da3d24f0ce28b27c2f0cb76ea92064ffbe4482e69fda"
)
WINDOW_STRIDE = 4
MIN_END_EXCLUSIVE = 64
REPLAY_ALIGNMENT_SCHEMA_VERSION = 2
VARIANTS = ("zero_dwell", "stable_hold_32")
FORMAL_METHODS = (
    "last_window",
    "terminal_window",
    "official_deployment_aggregation",
)
ONLINE_METHODS = (
    "lifetime_top2",
    "rolling_2_of_3_latched",
    "rolling_3_of_5_latched",
    "ema_alpha_0.2_latched",
    "ema_alpha_0.5_latched",
    "consecutive_2_latched",
    "consecutive_3_latched",
)
REPLAY_REQUIRED_GATES = (
    "success_labels_exact",
    "rewards_exact",
    "terminated_exact",
    "ground_truth_signals_exact",
    "first_success_frame_exact",
    "state_max_abs_error_le_tolerance",
    "post_action_to_next_pre_raw_sha_exact",
    "front_decode_mae_le_tolerance",
    "wrist_decode_mae_le_tolerance",
)
REPLAY_CAPTURE_CONTRACT = (
    "env_step_returned_post_action_raw_uint8_rgb_paired_by_action_index"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(json.dumps(array.shape, separators=(",", ":")).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _write_exclusive(path, _json_bytes(value))


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    _write_exclusive(path, b"".join(_json_bytes(dict(row)) for row in rows))


def _checkpoint_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    if payload.get("format_version") != 1:
        raise ValueError("deployment checkpoint format_version changed")
    contract = dict(payload["contract"])
    expected = {
        "input_views": ["front", "wrist"],
        "input_color_space": "RGB",
        "input_layout": "B,T,H,W,C",
        "fps": 20,
        "num_frames": NUM_FRAMES,
        "image_size": IMAGE_SIZE,
        "resize_mode": "bicubic",
        "resize_align_corners": False,
        "image_mean": list(IMAGE_MEAN),
        "image_std": list(IMAGE_STD),
        "class_labels": {"0": "not_success", "1": "success"},
        "score_transform": "softmax_success_class_1",
        "episode_aggregation": "running_top_k_mean_window_probability",
        "online_episode_aggregator": "running_top_k_mean",
        "online_episode_aggregator_k": 2,
        "online_episode_aggregator_min_observations": 2,
        "window_stride": WINDOW_STRIDE,
        "min_end_exclusive": MIN_END_EXCLUSIVE,
        "threshold": DEPLOYMENT_THRESHOLD,
    }
    changed = {
        key: {"expected": value, "actual": contract.get(key)}
        for key, value in expected.items()
        if contract.get(key) != value
    }
    if changed:
        raise ValueError(f"deployment checkpoint contract changed: {changed}")
    return contract


def _window_clips(frames: torch.Tensor, ends: Sequence[int]) -> torch.Tensor:
    indices = torch.tensor(
        [list(range(end - NUM_FRAMES, end)) for end in ends],
        dtype=torch.long,
    )
    return frames[indices]


def _independent_preprocess(frames: torch.Tensor) -> torch.Tensor:
    """Independent transcription used only for deterministic smoke parity."""

    if frames.ndim != 5 or frames.shape[-1] != 3:
        raise ValueError("independent preprocessor expects B,T,H,W,3")
    batch, time, height, width, channels = frames.shape
    pixels = (
        frames.to(dtype=torch.float32)
        .permute(0, 1, 4, 2, 3)
        .reshape(batch * time, channels, height, width)
    )
    pixels = F.interpolate(
        pixels,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bicubic",
        align_corners=False,
    )
    pixels = pixels.reshape(
        batch, time, channels, IMAGE_SIZE, IMAGE_SIZE
    ).div_(255.0)
    mean = pixels.new_tensor(IMAGE_MEAN).view(1, 1, 3, 1, 1)
    std = pixels.new_tensor(IMAGE_STD).view(1, 1, 3, 1, 1)
    return (pixels - mean) / std


def _validate_frames(name: str, value: np.ndarray, length: int) -> np.ndarray:
    if value.dtype != np.uint8 or value.shape != (length, 256, 256, 3):
        raise ValueError(
            f"{name} must be uint8 {length}x256x256x3, got {value.dtype} {value.shape}"
        )
    return np.ascontiguousarray(value)


def _episode_identity(detail: Mapping[str, Any], slot: int) -> tuple[int, int, int]:
    if int(detail["slot"]) != slot:
        raise ValueError("replay slot identity changed")
    task_id = int(detail["task_id"])
    init_state_id = int(detail["init_state_id"])
    episode_index = task_id * 50 + init_state_id
    if not (0 <= task_id < 10 and 0 <= init_state_id < 50):
        raise ValueError("task/init-state identity is out of range")
    return episode_index, task_id, init_state_id


def _score_ends(
    *,
    model: torch.nn.Module,
    device: torch.device,
    front_frames: np.ndarray,
    wrist_frames: np.ndarray,
    ends: Sequence[int],
    batch_size: int,
    verify_independent_parity: bool,
) -> tuple[dict[int, tuple[float, float, float]], list[dict[str, Any]]]:
    front_tensor = torch.from_numpy(front_frames)
    wrist_tensor = torch.from_numpy(wrist_frames)
    output: dict[int, tuple[float, float, float]] = {}
    parity_rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for offset in range(0, len(ends), batch_size):
            batch_ends = list(ends[offset : offset + batch_size])
            front = preprocess_video_batch(
                _window_clips(front_tensor, batch_ends).to(
                    device, non_blocking=True
                )
            )
            wrist = preprocess_video_batch(
                _window_clips(wrist_tensor, batch_ends).to(
                    device, non_blocking=True
                )
            )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(front, wrist)
                scores = success_probabilities(logits)
            if verify_independent_parity:
                reproduced_front = _independent_preprocess(
                    _window_clips(front_tensor, batch_ends).to(
                        device, non_blocking=True
                    )
                )
                reproduced_wrist = _independent_preprocess(
                    _window_clips(wrist_tensor, batch_ends).to(
                        device, non_blocking=True
                    )
                )
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    reproduced_logits = model(
                        reproduced_front, reproduced_wrist
                    )
                    reproduced_scores = success_probabilities(
                        reproduced_logits
                    )
                reproduced_logits_cpu = reproduced_logits.float().cpu()
                reproduced_scores_cpu = reproduced_scores.float().cpu()
            else:
                reproduced_logits_cpu = None
                reproduced_scores_cpu = None
            logits_cpu = logits.float().cpu()
            scores_cpu = scores.float().cpu()
            for row, end_exclusive in enumerate(batch_ends):
                logit0 = float(logits_cpu[row, 0])
                logit1 = float(logits_cpu[row, 1])
                score = float(scores_cpu[row])
                recomputed = float(torch.softmax(logits_cpu[row], dim=0)[1])
                if abs(score - recomputed) > 1e-6:
                    raise RuntimeError("success score differs from float32 softmax")
                output[int(end_exclusive)] = (logit0, logit1, score)
                if reproduced_scores_cpu is not None:
                    reproduced_score = float(reproduced_scores_cpu[row])
                    reproduced_logit0 = float(reproduced_logits_cpu[row, 0])
                    reproduced_logit1 = float(reproduced_logits_cpu[row, 1])
                    parity_rows.append(
                        {
                            "end_exclusive": int(end_exclusive),
                            "official_implementation": (
                                "wm_reward_model.model."
                                "preprocess_video_batch+success_probabilities"
                            ),
                            "reproduction_implementation": (
                                "libero_rm_successor_score."
                                "_independent_preprocess+float32_softmax_class1"
                            ),
                            "official_score": score,
                            "reproduced_score": reproduced_score,
                            "score_abs_error": abs(score - reproduced_score),
                            "logit0_abs_error": abs(
                                logit0 - reproduced_logit0
                            ),
                            "logit1_abs_error": abs(
                                logit1 - reproduced_logit1
                            ),
                        }
                    )
    if set(output) != set(ends):
        raise AssertionError("scored window ends changed")
    if parity_rows and max(row["score_abs_error"] for row in parity_rows) > 1e-6:
        raise RuntimeError("official/reproduction smoke score parity exceeded 1e-6")
    return output, parity_rows


def _score_episode(
    *,
    detail: Mapping[str, Any],
    slot: int,
    model: torch.nn.Module,
    contract: Mapping[str, Any],
    device: torch.device,
    batch_size: int,
    verify_independent_parity: bool,
    allow_unstable_hold_diagnostic: bool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    episode_index, task_id, init_state_id = _episode_identity(detail, slot)
    artifact = detail["episode_npz"]
    path = Path(str(artifact["path"]))
    actual_sha = _sha256_file(path)
    if actual_sha != artifact["sha256"]:
        raise ValueError(f"successor NPZ SHA mismatch: {path}")
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {
            "initial_front",
            "initial_wrist",
            "post_front",
            "post_wrist",
            "alignment_schema_version",
            "action_index",
            "label_index",
            "rewards",
            "terminated",
            "check_success",
            "hold_front",
            "hold_wrist",
            "hold_check_success",
        }:
            raise ValueError(f"successor NPZ schema changed: {path}")
        length = int(detail["frames"])
        alignment_schema_version = int(
            np.asarray(source["alignment_schema_version"]).item()
        )
        action_index = np.asarray(source["action_index"], dtype=np.int64)
        label_index = np.asarray(source["label_index"], dtype=np.int64)
        expected_indices = np.arange(length, dtype=np.int64)
        if (
            alignment_schema_version != REPLAY_ALIGNMENT_SCHEMA_VERSION
            or int(detail.get("schema_version", -1))
            != REPLAY_ALIGNMENT_SCHEMA_VERSION
            or not np.array_equal(action_index, expected_indices)
            or not np.array_equal(label_index, expected_indices)
            or not np.array_equal(action_index, label_index)
        ):
            raise ValueError(
                "refusing legacy or misaligned replay: scorer requires "
                "post_frame[i] and success label[i] to share action_index i"
            )
        alignment_contract = detail.get("alignment_contract")
        if (
            not isinstance(alignment_contract, dict)
            or alignment_contract.get("legacy_pre_action_frames_used_for_scoring")
            is not False
            or alignment_contract.get("action_index_equals_label_index") is not True
        ):
            raise ValueError("replay alignment contract is missing or ambiguous")
        initial_front = np.asarray(source["initial_front"])
        initial_wrist = np.asarray(source["initial_wrist"])
        if (
            initial_front.dtype != np.uint8
            or initial_front.shape != (256, 256, 3)
            or initial_wrist.dtype != np.uint8
            or initial_wrist.shape != (256, 256, 3)
        ):
            raise ValueError("initial keyframe schema changed")
        post_front = _validate_frames(
            "post_front", np.asarray(source["post_front"]), length
        )
        post_wrist = _validate_frames(
            "post_wrist", np.asarray(source["post_wrist"]), length
        )
        rewards = np.asarray(source["rewards"], dtype=np.float32)
        terminated = np.asarray(source["terminated"], dtype=np.bool_)
        check_success = np.asarray(source["check_success"], dtype=np.bool_)
        if (
            rewards.shape != (length,)
            or terminated.shape != (length,)
            or check_success.shape != (length,)
        ):
            raise ValueError("success signal shape changed")
        success_indices = np.flatnonzero(check_success)
        if not (
            np.array_equal(rewards > 0.0, terminated)
            and np.array_equal(terminated, check_success)
        ):
            raise ValueError("reward/terminated/check_success semantics diverged")
        label = int(bool(detail["expected_success"]))
        replayed_label = int(success_indices.size > 0)
        if label != replayed_label or not bool(detail["success_match"]):
            raise ValueError("replayed successor label changed")
        first_success_exclusive = (
            int(success_indices[0]) + 1 if success_indices.size else -1
        )
        if label and first_success_exclusive != length:
            raise ValueError(
                "frozen successful episode does not terminate at its first success"
            )
        hold_length = 32 if label else 0
        hold_front = _validate_frames(
            "hold_front", np.asarray(source["hold_front"]), hold_length
        )
        hold_wrist = _validate_frames(
            "hold_wrist", np.asarray(source["hold_wrist"]), hold_length
        )
        hold_check_success = np.asarray(
            source["hold_check_success"], dtype=np.bool_
        )
        if hold_check_success.shape != (hold_length,):
            raise ValueError("hold check_success shape changed")
        stable_hold_success_all = bool(
            not label or hold_check_success.all()
        )
        stable_hold_success_frames = int(hold_check_success.sum())
        stable_hold_first_lost_index = (
            int(np.flatnonzero(~hold_check_success)[0])
            if label and not stable_hold_success_all
            else None
        )
        if (
            label
            and not stable_hold_success_all
            and not allow_unstable_hold_diagnostic
        ):
            raise ValueError("stable hold lost simulator success")

    timelines = {
        "zero_dwell": (post_front, post_wrist),
        "stable_hold_32": (
            np.concatenate((post_front, hold_front), axis=0),
            np.concatenate((post_wrist, hold_wrist), axis=0),
        ),
    }
    official_ends_by_variant = {
        variant: evaluation_window_ends(
            len(front),
            window=NUM_FRAMES,
            min_end_exclusive=MIN_END_EXCLUSIVE,
            stride=WINDOW_STRIDE,
        )
        for variant, (front, _) in timelines.items()
    }
    window_rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        front, wrist = timelines[variant]
        terminal_end_exclusive = length
        score_ends = sorted(
            {
                *official_ends_by_variant[variant],
                terminal_end_exclusive,
                len(front),
            }
        )
        scores_by_end, local_parity = _score_ends(
            model=model,
            device=device,
            front_frames=front,
            wrist_frames=wrist,
            ends=score_ends,
            batch_size=batch_size,
            verify_independent_parity=verify_independent_parity,
        )
        for parity in local_parity:
            parity_rows.append(
                {
                    **parity,
                    "variant": variant,
                    "episode_index": episode_index,
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                }
            )
        raw_scores: list[float] = []
        online_state = initial_online_reward_state()
        online_trace: list[dict[str, Any]] = []
        for end_exclusive in official_ends_by_variant[variant]:
            logit0, logit1, score = scores_by_end[end_exclusive]
            raw_scores.append(score)
            update = update_online_reward_state(
                dict(contract),
                online_state,
                score,
            )
            online_state = dict(update["state"])
            online_trace.append(
                {
                    "end_exclusive": int(end_exclusive),
                    "raw_window_score": score,
                    "aggregate_score": update["aggregate_score"],
                    "reward_event": bool(update["reward_event"]),
                }
            )
            window_rows.append(
                {
                    "schema_version": 1,
                    "variant": variant,
                    "episode_index": episode_index,
                    "slot": slot,
                    "local_episode_index": int(detail["local_episode_index"]),
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                    "label": label,
                    "first_success_exclusive": first_success_exclusive,
                    "end_exclusive": int(end_exclusive),
                    "window_label": int(
                        label == 1 and end_exclusive >= first_success_exclusive
                    ),
                    "logit_not_success": logit0,
                    "logit_success": logit1,
                    "score": score,
                }
            )
        if len(online_state["top_k_scores"]) != 2:
            raise RuntimeError("official deployment aggregation saw fewer than two windows")
        deployment_score = float(
            sum(float(value) for value in online_state["top_k_scores"]) / 2.0
        )
        terminal_indices = range(
            terminal_end_exclusive - NUM_FRAMES,
            terminal_end_exclusive,
        )
        last_indices = range(len(front) - NUM_FRAMES, len(front))
        episode_rows.append(
            {
                "schema_version": 1,
                "variant": variant,
                "episode_index": episode_index,
                "slot": slot,
                "local_episode_index": int(detail["local_episode_index"]),
                "task_id": task_id,
                "init_state_id": init_state_id,
                "task_language": str(detail["task_language"]),
                "label": label,
                "stable_hold_protocol_valid": stable_hold_success_all,
                "stable_hold_success_frames": stable_hold_success_frames,
                "stable_hold_first_lost_index": stable_hold_first_lost_index,
                "first_success_exclusive": first_success_exclusive,
                "length": len(front),
                "ends": official_ends_by_variant[variant],
                "raw_scores": raw_scores,
                "terminal_end_exclusive": terminal_end_exclusive,
                "last_end_exclusive": len(front),
                "terminal_window_score": float(
                    scores_by_end[terminal_end_exclusive][2]
                ),
                "last_window_score": float(scores_by_end[len(front)][2]),
                "official_deployment_aggregation_score": deployment_score,
                "official_deployment_online_trace": online_trace,
                "source_npz_sha256": actual_sha,
                "replay_alignment_schema_version": alignment_schema_version,
                "frame_label_binding": (
                    "post_frame[i], reward[i], terminated[i], check_success[i] "
                    "describe successor(action[i])"
                ),
                "initial_front_sha256": _sha256_array(initial_front),
                "initial_wrist_sha256": _sha256_array(initial_wrist),
                "terminal_front_window_sha256": _sha256_array(
                    front[list(terminal_indices)]
                ),
                "terminal_wrist_window_sha256": _sha256_array(
                    wrist[list(terminal_indices)]
                ),
                "last_front_window_sha256": _sha256_array(
                    front[list(last_indices)]
                ),
                "last_wrist_window_sha256": _sha256_array(
                    wrist[list(last_indices)]
                ),
            }
        )
    return window_rows, episode_rows, parity_rows


def score_slot(args: argparse.Namespace) -> dict[str, Any]:
    if not 0 <= args.slot < 8:
        raise ValueError("--slot must be in [0,7]")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, mode=0o700)

    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = _sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"deployment checkpoint SHA mismatch: {checkpoint_sha}")
    replay_root = args.replay_root.resolve()
    replay_provenance = json.loads(
        (replay_root.parents[1] / "provenance/workflow_provenance.json").read_text()
    )
    if (
        replay_provenance.get("evaluation_commit")
        != args.expected_replay_commit
    ):
        raise ValueError("successor replay source commit changed")
    if (
        replay_provenance.get("fd_generation_performed") is not False
        or replay_provenance.get("diagnostic_only") is not True
    ):
        raise ValueError("successor replay provenance is not diagnostic-only")
    slot_summary_path = replay_root / f"slot_{args.slot}" / "summary.json"
    slot_summary = json.loads(slot_summary_path.read_text())
    replay_gates = dict(slot_summary["gates"])
    if args.allow_unstable_hold_diagnostic:
        if (
            slot_summary["status"] != "failed"
            or replay_gates.get("stable_hold_success_exact") is not False
            or not all(replay_gates.get(gate) is True for gate in REPLAY_REQUIRED_GATES)
        ):
            raise ValueError(
                "successor replay is not the expected stable-hold-only "
                "protocol failure"
            )
    elif slot_summary["status"] != "passed" or not all(replay_gates.values()):
        raise ValueError("successor replay slot did not pass all gates")
    if (
        slot_summary.get("dataset_manifest_sha256")
        != EXPECTED_DATASET_MANIFEST_SHA256
    ):
        raise ValueError("successor replay dataset manifest changed")
    if (
        int(slot_summary.get("seed", -1)) != 42
        or int(slot_summary.get("warmup_steps", -1)) != 5
        or int(slot_summary.get("fps", -1)) != 20
    ):
        raise ValueError("successor replay seed/warmup/fps contract changed")
    summary_alignment = slot_summary.get("alignment_contract")
    if (
        int(slot_summary.get("schema_version", -1))
        != REPLAY_ALIGNMENT_SCHEMA_VERSION
        or slot_summary.get("capture") != REPLAY_CAPTURE_CONTRACT
        or not isinstance(summary_alignment, dict)
        or summary_alignment.get("source_error")
        != "pre_action_frame_paired_with_post_action_label"
        or summary_alignment.get("corrected_binding")
        != (
            "post_frame[i], reward[i], terminated[i], check_success[i] "
            "all describe successor(action[i])"
        )
        or summary_alignment.get("scoring_accepts_legacy_schema") is not False
    ):
        raise ValueError("successor replay frame/label contract changed")
    details = list(slot_summary["episodes_detail"])
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            raise ValueError("--max-episodes must be positive")
        details = details[: args.max_episodes]

    if torch.cuda.device_count() != 1:
        raise RuntimeError("each scorer process must see exactly one GPU")
    device = torch.device("cuda", 0)
    model, payload = load_checkpoint(str(checkpoint), map_location="cpu")
    contract = _checkpoint_contract(payload)
    model = model.to(device).eval()

    windows: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    parity_rows: list[dict[str, Any]] = []
    for position, detail in enumerate(details, 1):
        episode_windows, episode_rows, episode_parity = _score_episode(
            detail=detail,
            slot=args.slot,
            model=model,
            contract=contract,
            device=device,
            batch_size=args.batch_size,
            verify_independent_parity=args.verify_independent_parity,
            allow_unstable_hold_diagnostic=args.allow_unstable_hold_diagnostic,
        )
        windows.extend(episode_windows)
        episodes.extend(episode_rows)
        parity_rows.extend(episode_parity)
        print(
            json.dumps(
                {
                    "event": "successor_score_progress",
                    "slot": args.slot,
                    "processed": position,
                    "assigned": len(details),
                    "episode_index": episode_rows[0]["episode_index"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    window_path = output_dir / "window_scores.jsonl"
    episode_path = output_dir / "episode_scores.jsonl"
    _write_jsonl(window_path, windows)
    _write_jsonl(episode_path, episodes)
    parity_path = output_dir / "official_reproduction_parity.jsonl"
    _write_jsonl(parity_path, parity_rows)
    parity_max = max(
        (float(row["score_abs_error"]) for row in parity_rows), default=0.0
    )
    summary = {
        "schema_version": 1,
        "status": "passed",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "slot": args.slot,
        "episodes": len(details),
        "variant_episode_rows": len(episodes),
        "window_rows": len(windows),
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": checkpoint_sha,
            "contract": contract,
        },
        "protocol": {
            "diagnostic_only": True,
            "threshold_selected_on_frozen500": False,
            "threshold": DEPLOYMENT_THRESHOLD,
            "window_frames": NUM_FRAMES,
            "window_stride": WINDOW_STRIDE,
            "min_end_exclusive": MIN_END_EXCLUSIVE,
            "preprocessing": "wm_reward_model.model.preprocess_video_batch",
            "inference_autocast": "cuda_bfloat16",
            "score_transform": "softmax(float32_logits,dim=-1)[1]",
            "variants": list(VARIANTS),
            "zero_dwell_formal_protocol_valid": True,
            "stable_hold_32_formal_protocol_valid": (
                not args.allow_unstable_hold_diagnostic
            ),
            "unstable_hold_scored_for_diagnostics_only": (
                args.allow_unstable_hold_diagnostic
            ),
            "official_reproduction_parity_max_abs_error": parity_max,
            "official_reproduction_parity_limit": 1e-6,
        },
        "inputs": {
            "replay_slot_summary": {
                "path": str(slot_summary_path),
                "sha256": _sha256_file(slot_summary_path),
            }
        },
        "outputs": {
            "window_scores": {
                "path": str(window_path),
                "sha256": _sha256_file(window_path),
            },
            "episode_scores": {
                "path": str(episode_path),
                "sha256": _sha256_file(episode_path),
            },
            "official_reproduction_parity": {
                "path": str(parity_path),
                "sha256": _sha256_file(parity_path),
                "rows": len(parity_rows),
                "maximum_absolute_error": parity_max,
            },
        },
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def _ece(labels: Sequence[int], scores: Sequence[float], bins: int = 15) -> float:
    labels_array = np.asarray(labels, dtype=np.float64)
    scores_array = np.asarray(scores, dtype=np.float64)
    total = len(labels)
    value = 0.0
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        selected = (scores_array >= lower) & (
            scores_array <= upper if index == bins - 1 else scores_array < upper
        )
        if selected.any():
            value += float(selected.mean()) * abs(
                float(scores_array[selected].mean())
                - float(labels_array[selected].mean())
            )
    return value


def _fixed_official_metrics(
    labels: Sequence[int], scores: Sequence[float]
) -> dict[str, Any]:
    """Use the official F1 implementation, then add fixed diagnostics."""

    official = official_binary_metrics(
        list(labels),
        list(scores),
        threshold=DEPLOYMENT_THRESHOLD,
    )
    extended = _binary_metrics(labels, scores)
    for key in (
        "tp",
        "fp",
        "tn",
        "fn",
        "success_precision",
        "success_recall",
        "success_f1",
        "failure_precision",
        "failure_recall",
        "failure_f1",
        "macro_f1",
    ):
        left = official[key]
        right = extended[key]
        if isinstance(left, int):
            if int(left) != int(right):
                raise RuntimeError(f"official metric mismatch for {key}")
        elif abs(float(left) - float(right)) > 1e-12:
            raise RuntimeError(f"official metric mismatch for {key}")
    result = dict(extended)
    result.update(official)
    result.update(
        {
            "support": len(labels),
            "success_support": sum(int(value) == 1 for value in labels),
            "failure_support": sum(int(value) == 0 for value in labels),
            "micro_f1": float(extended["micro_f1"]),
            "weighted_f1": float(extended["weighted_f1"]),
            "auroc": extended["auroc"],
            "auprc": extended["auprc"],
            "ece_15_equal_width": _ece(labels, scores),
            "canonical_primary_f1": float(official["success_f1"]),
            "canonical_primary_f1_definition": (
                "official binary class-1 success F1 at the immutable "
                "deployment threshold"
            ),
            "f1_implementation": "wm_reward_model.metrics.binary_metrics",
        }
    )
    return result


def _method_scores(
    variant_episodes: Sequence[Mapping[str, Any]],
) -> dict[str, list[float]]:
    aggregators = _aggregators()
    result = {
        method: [float(function(row["raw_scores"])) for row in variant_episodes]
        for method, function in aggregators.items()
    }
    result["last_window"] = [
        float(row["last_window_score"]) for row in variant_episodes
    ]
    result["terminal_window"] = [
        float(row["terminal_window_score"]) for row in variant_episodes
    ]
    result["official_deployment_aggregation"] = [
        float(row["official_deployment_aggregation_score"])
        for row in variant_episodes
    ]
    for official_score, diagnostic_score in zip(
        result["official_deployment_aggregation"],
        result["lifetime_top2"],
        strict=True,
    ):
        if abs(official_score - diagnostic_score) > 1e-12:
            raise RuntimeError("official deployment score differs from lifetime top-2")
    return result


def _task_stratified_bootstrap(
    variant_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    if replicates <= 0:
        raise ValueError("bootstrap replicates must be positive")
    rng = np.random.default_rng(seed)
    output: dict[str, Any] = {
        "schema_version": 1,
        "status": "fixed_protocol_confidence_intervals",
        "seed": seed,
        "replicates": replicates,
        "sampling": (
            "episode bootstrap with replacement independently within each "
            "of the ten LIBERO tasks; original per-task sample counts retained"
        ),
        "confidence_level": 0.95,
        "interval": "percentile",
        "threshold_selected_on_frozen500": False,
        "aggregation_selected_on_frozen500": False,
        "variants": {},
    }
    metric_names = (
        "success_f1",
        "success_recall",
        "failure_f1",
        "macro_f1",
    )
    for variant in VARIANTS:
        rows = list(variant_rows[variant])
        scores = _method_scores(rows)
        task_indices = {
            task_id: np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if int(row["task_id"]) == task_id
                ],
                dtype=np.int64,
            )
            for task_id in range(10)
        }
        if any(len(indices) != 50 for indices in task_indices.values()):
            raise ValueError("bootstrap requires exactly 50 episodes per task")
        draws: dict[str, dict[str, list[float]]] = {
            method: {metric: [] for metric in metric_names}
            for method in FORMAL_METHODS
        }
        for _ in range(replicates):
            sampled = np.concatenate(
                [
                    rng.choice(indices, size=len(indices), replace=True)
                    for indices in task_indices.values()
                ]
            )
            labels = [int(rows[int(index)]["label"]) for index in sampled]
            for method in FORMAL_METHODS:
                sampled_scores = [
                    float(scores[method][int(index)]) for index in sampled
                ]
                metrics = official_binary_metrics(
                    labels,
                    sampled_scores,
                    threshold=DEPLOYMENT_THRESHOLD,
                )
                for metric in metric_names:
                    draws[method][metric].append(float(metrics[metric]))
        output["variants"][variant] = {}
        labels = [int(row["label"]) for row in rows]
        for method in FORMAL_METHODS:
            point = _fixed_official_metrics(labels, scores[method])
            output["variants"][variant][method] = {
                metric: {
                    "point": float(point[metric]),
                    "lower": float(
                        np.quantile(draws[method][metric], 0.025)
                    ),
                    "upper": float(
                        np.quantile(draws[method][metric], 0.975)
                    ),
                }
                for metric in metric_names
            }
    return output


def aggregate_scores(args: argparse.Namespace) -> dict[str, Any]:
    scored_root = args.scored_root.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True, mode=0o700)
    episodes: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    slot_summaries: list[dict[str, Any]] = []
    for slot in range(8):
        root = scored_root / f"slot_{slot}"
        summary = json.loads((root / "summary.json").read_text())
        if summary["status"] != "passed":
            raise ValueError(f"scorer slot {slot} failed")
        slot_summaries.append(summary)
        episodes.extend(
            json.loads(line)
            for line in (root / "episode_scores.jsonl").read_text().splitlines()
            if line
        )
        windows.extend(
            json.loads(line)
            for line in (root / "window_scores.jsonl").read_text().splitlines()
            if line
        )
    expected_episodes = args.expected_episodes
    if len(episodes) != expected_episodes * len(VARIANTS):
        raise ValueError("aggregate variant episode count changed")
    identities = {
        (row["variant"], int(row["episode_index"])) for row in episodes
    }
    if len(identities) != len(episodes):
        raise ValueError("duplicate variant/episode rows")

    overall: dict[str, Any] = {}
    per_task: dict[str, Any] = {}
    premature: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    merged_episode_rows: list[dict[str, Any]] = []
    task_ids = sorted({int(row["task_id"]) for row in episodes})
    variant_rows: dict[str, list[dict[str, Any]]] = {}
    for variant in VARIANTS:
        variant_episodes = sorted(
            (row for row in episodes if row["variant"] == variant),
            key=lambda row: int(row["episode_index"]),
        )
        variant_rows[variant] = variant_episodes
        labels = [int(row["label"]) for row in variant_episodes]
        method_scores = _method_scores(variant_episodes)
        overall[variant] = {}
        for method, scores in method_scores.items():
            metrics = _fixed_official_metrics(labels, scores)
            overall[variant][method] = metrics
        per_task[variant] = {}
        for task_id in task_ids:
            indices = [
                index
                for index, row in enumerate(variant_episodes)
                if int(row["task_id"]) == task_id
            ]
            task_labels = [labels[index] for index in indices]
            per_task[variant][str(task_id)] = {}
            for method, scores in method_scores.items():
                metrics = _fixed_official_metrics(
                    task_labels, [scores[index] for index in indices]
                )
                per_task[variant][str(task_id)][method] = metrics
                csv_rows.append(
                    {
                        "variant": variant,
                        "task_id": task_id,
                        "method": method,
                        **{
                            key: metrics[key]
                            for key in (
                                "count",
                                "support",
                                "success_support",
                                "failure_support",
                                "tp",
                                "fp",
                                "tn",
                                "fn",
                                "success_precision",
                                "success_recall",
                                "success_f1",
                                "failure_precision",
                                "failure_recall",
                                "failure_f1",
                                "macro_f1",
                                "micro_f1",
                                "weighted_f1",
                                "canonical_primary_f1",
                                "auroc",
                                "auprc",
                                "ece_15_equal_width",
                                "score_distribution",
                            )
                        },
                    }
                )
        variant_premature = {
            method: _trigger_metrics(variant_episodes, method=method)
            for method in ONLINE_METHODS
        }
        variant_premature["official_deployment_aggregation"] = {
            **variant_premature["lifetime_top2"],
            "method": "official_deployment_aggregation",
            "equivalent_diagnostic": "lifetime_top2",
            "implementation": (
                "wm_reward_model.service.update_online_reward_state"
            ),
        }
        premature[variant] = variant_premature
        for method in (
            "lifetime_top2",
            "official_deployment_aggregation",
            "rolling_2_of_3_latched",
            "rolling_3_of_5_latched",
            "ema_alpha_0.2_latched",
            "ema_alpha_0.5_latched",
            "consecutive_2_latched",
            "consecutive_3_latched",
        ):
            overall[variant][method]["premature_trigger_rate"] = float(
                variant_premature[method]["premature_trigger_rate"]
            )
            overall[variant][method]["post_success_trigger_delay_frames"] = (
                variant_premature[method][
                    "post_success_trigger_delay_frames"
                ]
            )
        for index, row in enumerate(variant_episodes):
            merged_episode_rows.append(
                {
                    **row,
                    "aggregated_scores": {
                        method: float(scores[index])
                        for method, scores in method_scores.items()
                    },
                }
            )

    canonical = overall["zero_dwell"]["official_deployment_aggregation"]
    successful_zero_dwell = [
        row for row in variant_rows["zero_dwell"] if int(row["label"]) == 1
    ]
    stable_success_rows = [
        row
        for row in successful_zero_dwell
        if bool(row["stable_hold_protocol_valid"])
    ]
    unstable_success_rows = [
        row
        for row in successful_zero_dwell
        if not bool(row["stable_hold_protocol_valid"])
    ]
    stable_hold_integrity = {
        "schema_version": 1,
        "status": (
            "valid"
            if not unstable_success_rows
            else "protocol_invalid_simulator_success_not_persistent"
        ),
        "formal_metric_eligible": not unstable_success_rows,
        "trajectory_successes": len(successful_zero_dwell),
        "successes_remaining_true_all_32": len(stable_success_rows),
        "successes_losing_check_success_during_hold": len(
            unstable_success_rows
        ),
        "retention_rate": (
            len(stable_success_rows) / len(successful_zero_dwell)
            if successful_zero_dwell
            else 0.0
        ),
        "lost_by_task": {
            str(task_id): sum(
                int(row["task_id"]) == task_id for row in unstable_success_rows
            )
            for task_id in task_ids
        },
        "diagnostic_scores_available": True,
        "diagnostic_scores_must_not_be_treated_as_formal": bool(
            unstable_success_rows
        ),
    }
    task_canonical = [
        per_task["zero_dwell"][str(task)][
            "official_deployment_aggregation"
        ]
        for task in task_ids
    ]
    complete_frozen500_inventory = (
        expected_episodes == 500
        and task_ids == list(range(10))
        and all(
            sum(
                int(row["task_id"]) == task_id
                for row in episodes
                if row["variant"] == "zero_dwell"
            )
            == 50
            for task_id in range(10)
        )
    )
    reverse_or_near_random: dict[str, Any] = {}
    for variant in VARIANTS:
        rows = []
        for task_id in task_ids:
            metrics = per_task[variant][str(task_id)][
                "official_deployment_aggregation"
            ]
            auroc = metrics["auroc"]
            if auroc is not None and float(auroc) <= 0.55:
                rows.append(
                    {
                        "task_id": task_id,
                        "auroc": float(auroc),
                        "classification": (
                            "reverse" if float(auroc) < 0.5 else "near_random"
                        ),
                    }
                )
        reverse_or_near_random[variant] = rows

    window_path = output_dir / "window_scores.jsonl"
    episode_path = output_dir / "episode_scores.jsonl"
    csv_path = output_dir / "per_task_metrics.csv"
    premature_path = output_dir / "premature_trigger_metrics.json"
    _write_jsonl(
        window_path,
        sorted(
            windows,
            key=lambda row: (
                str(row["variant"]),
                int(row["episode_index"]),
                int(row["end_exclusive"]),
            ),
        ),
    )
    _write_jsonl(
        episode_path,
        sorted(
            merged_episode_rows,
            key=lambda row: (str(row["variant"]), int(row["episode_index"])),
        ),
    )
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{csv_path.name}.",
        suffix=".tmp",
        dir=output_dir,
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        if csv_path.exists():
            raise FileExistsError(csv_path)
        os.link(temporary, csv_path)
    finally:
        temporary.unlink(missing_ok=True)
    _write_json(
        premature_path,
        {
            "schema_version": 1,
            "status": "diagnostic_only_no_selection",
            "threshold": DEPLOYMENT_THRESHOLD,
            "variants": premature,
        },
    )
    bootstrap = _task_stratified_bootstrap(
        variant_rows,
        replicates=args.bootstrap_replicates,
        seed=args.bootstrap_seed,
    )
    bootstrap_path = output_dir / "bootstrap_ci.json"
    _write_json(bootstrap_path, bootstrap)
    summary = {
        "schema_version": 1,
        "status": (
            "diagnostic_only_no_test_tuning"
            if stable_hold_integrity["formal_metric_eligible"]
            else "zero_dwell_valid_stable_hold_protocol_invalid"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "episode_count": expected_episodes,
        "task_ids": task_ids,
        "variant_episode_rows": len(episodes),
        "window_rows": len(windows),
        "threshold": {
            "value": DEPLOYMENT_THRESHOLD,
            "source": "quarantined deployment checkpoint",
            "selected_on_frozen500": False,
        },
        "canonical_primary": {
            "variant": "zero_dwell",
            "aggregation": "official_deployment_aggregation",
            "canonical_primary_f1": canonical["success_f1"],
            "positive_class": "success",
            "selection_fixed_before_scoring": True,
            "metrics": canonical,
        },
        "formal_protocols": {
            "zero_dwell": {
                method: {
                    **overall["zero_dwell"][method],
                    "protocol_valid": True,
                    "use": "formal_diagnostic_evaluation",
                }
                for method in FORMAL_METHODS
            },
            "stable_hold_32": {
                method: {
                    **overall["stable_hold_32"][method],
                    "protocol_valid": bool(
                        stable_hold_integrity["formal_metric_eligible"]
                    ),
                    "use": (
                        "formal_diagnostic_evaluation"
                        if stable_hold_integrity["formal_metric_eligible"]
                        else "invalid_protocol_diagnostic_only"
                    ),
                }
                for method in FORMAL_METHODS
            },
        },
        "stable_hold_32_integrity": stable_hold_integrity,
        "diagnostic_protocols": {
            variant: {
                method: metrics
                for method, metrics in overall[variant].items()
                if method not in FORMAL_METHODS
            }
            for variant in VARIANTS
        },
        "reverse_or_near_random_tasks": reverse_or_near_random,
        "diagnostic_constraints": {
            "checkpoint_quarantined": True,
            "diagnostic_only": True,
            "threshold_tuned_on_frozen500": False,
            "aggregation_selected_on_frozen500": False,
            "checkpoint_selected_on_frozen500": False,
            "eligible_for_fd_ranking": False,
            "eligible_for_rl_reward": False,
            "eligible_for_promotion": False,
            "eligible_to_unquarantine": False,
        },
        "overall": overall,
        "per_task": per_task,
        "inputs": {
            "slot_summaries": [
                {
                    "slot": summary["slot"],
                    "checkpoint_sha256": summary["checkpoint"]["sha256"],
                    "summary_sha256": _sha256_file(
                        scored_root / f"slot_{summary['slot']}" / "summary.json"
                    ),
                }
                for summary in slot_summaries
            ]
        },
        "outputs": {
            "window_scores": {
                "path": str(window_path),
                "sha256": _sha256_file(window_path),
            },
            "episode_scores": {
                "path": str(episode_path),
                "sha256": _sha256_file(episode_path),
            },
            "per_task_metrics": {
                "path": str(csv_path),
                "sha256": _sha256_file(csv_path),
            },
            "premature_trigger_metrics": {
                "path": str(premature_path),
                "sha256": _sha256_file(premature_path),
            },
            "bootstrap_ci": {
                "path": str(bootstrap_path),
                "sha256": _sha256_file(bootstrap_path),
            },
        },
    }
    overall_path = output_dir / "overall_metrics.json"
    _write_json(overall_path, summary)
    root_cause_path = output_dir / "root_cause_report.md"
    near_lines = []
    for variant in VARIANTS:
        entries = reverse_or_near_random[variant]
        near_lines.append(
            f"- `{variant}`: "
            + (
                ", ".join(
                    f"task {row['task_id']} ({row['classification']}, "
                    f"AUROC={row['auroc']:.6f})"
                    for row in entries
                )
                if entries
                else "none"
            )
        )
    root_cause = "\n".join(
        [
            "# Root-cause report",
            "",
            "This evaluation uses only deterministic LIBERO simulator replay "
            "frames captured immediately after each recorded action. No FD "
            "prediction or FD video was generated.",
            "",
            "The frozen500 videos themselves are not valid terminal-success "
            "visual evidence: the collector saved the pre-action observation "
            "and then attached reward/termination returned by the subsequent "
            "step. The isolated replay corrects this one-step capture-order "
            "misalignment and records the true terminal successor.",
            "",
            "The checkpoint remains quarantined. Its fixed threshold and "
            "running top-2 deployment aggregation were recovered from the "
            "checkpoint and promotion artifacts before scoring; neither was "
            "selected on frozen500.",
            "",
            "## Canonical result",
            "",
            f"- success F1: {float(canonical['success_f1']):.9f}",
            f"- success recall: {float(canonical['success_recall']):.9f}",
            f"- macro F1: {float(canonical['macro_f1']):.9f}",
            (
                "- confusion matrix: "
                f"TP={canonical['tp']}, FP={canonical['fp']}, "
                f"TN={canonical['tn']}, FN={canonical['fn']}"
            ),
            "",
            "## Reverse or near-random tasks",
            "",
            *near_lines,
            "",
            "## Stable-hold-32 protocol integrity",
            "",
            (
                "- Simulator success remained true for all 32 hold steps in "
                f"{len(stable_success_rows)}/{len(successful_zero_dwell)} "
                "successful trajectories."
            ),
            (
                "- The remaining "
                f"{len(unstable_success_rows)} successful trajectories lost "
                "`env.check_success()` during hold. Stable-hold-32 metrics are "
                "therefore protocol-invalid and are retained only as marked "
                "diagnostics; they are not a formal result."
            ),
            "",
            "These results are diagnostic only and cannot be used for FD "
            "ranking, RL reward, checkpoint selection, promotion, or removal "
            "of the RM quarantine.",
            "",
        ]
    )
    _write_exclusive(root_cause_path, root_cause.encode("utf-8"))
    summary["outputs"]["overall_metrics"] = {
        "path": str(overall_path),
        "sha256": _sha256_file(overall_path),
    }
    summary["outputs"]["root_cause_report"] = {
        "path": str(root_cause_path),
        "sha256": _sha256_file(root_cause_path),
    }
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)
    score = subparsers.add_parser("score")
    score.add_argument("--replay-root", type=Path, required=True)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--slot", type=int, required=True)
    score.add_argument("--batch-size", type=int, default=8)
    score.add_argument("--max-episodes", type=int)
    score.add_argument("--expected-replay-commit", required=True)
    score.add_argument(
        "--allow-unstable-hold-diagnostic",
        action="store_true",
        help=(
            "Permit scoring stable-hold frames only as an explicitly invalid "
            "diagnostic when every other real-replay gate passed."
        ),
    )
    score.add_argument(
        "--verify-independent-parity",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    aggregate = subparsers.add_parser("aggregate")
    aggregate.add_argument("--scored-root", type=Path, required=True)
    aggregate.add_argument("--output-dir", type=Path, required=True)
    aggregate.add_argument("--expected-episodes", type=int, default=500)
    aggregate.add_argument("--bootstrap-replicates", type=int, default=2000)
    aggregate.add_argument("--bootstrap-seed", type=int, default=20260728)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output_dir.resolve()
    output_preexisted = output.exists()
    try:
        result = score_slot(args) if args.command == "score" else aggregate_scores(args)
    except Exception as exc:
        if not output_preexisted:
            output.mkdir(parents=True, exist_ok=True)
            failed = output / "FAILED.json"
            if not failed.exists():
                _write_json(
                    failed,
                    {
                        "schema_version": 1,
                        "status": "failed",
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                    },
                )
        raise
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
