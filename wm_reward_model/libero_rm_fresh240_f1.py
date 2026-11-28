"""One-shot promotion-matched fixed240 real-LIBERO reward-model F1 gate.

This module accepts only newly collected 240-step LeRobot episodes with the
fresh240 audit sidecar.  It scores the fixed deployment checkpoint and reports
the predeclared episode-level gate without tuning or selecting any parameter.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from wm_reward_model.data import evaluation_window_ends
from wm_reward_model.libero_rm_successor_score import (
    EXPECTED_CHECKPOINT_SHA256,
    _checkpoint_contract,
    _score_ends,
)
from wm_reward_model.metrics import binary_metrics
from wm_reward_model.model import NUM_FRAMES, load_checkpoint


THRESHOLD = 0.8878651559352875
EPISODE_STEPS = 240
FPS = 20
HEIGHT = 256
WIDTH = 256
POLICY_VERSION = 40
WINDOW_ENDS = tuple(
    evaluation_window_ends(
        EPISODE_STEPS,
        window=NUM_FRAMES,
        min_end_exclusive=64,
        stride=4,
    )
)
EXPECTED_WINDOW_ENDS = tuple(range(64, 241, 4))
FRESH_SIDECAR_FIELDS = {
    "rewards",
    "terminated",
    "truncated",
    "instantaneous_env_check_success",
    "success_once",
    "record_reset",
    "segment_ids",
    "raw_front_frame_sha256",
    "raw_wrist_frame_sha256",
    "raw_front_sequence_sha256",
    "raw_wrist_sequence_sha256",
    "raw_frame_sha256_basis",
    "capture_timing",
}
FRONT_KEY = "observation.images.image"
WRIST_KEY = "observation.images.wrist_image"


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def _pair_sha256(front_sha256: str, wrist_sha256: str) -> str:
    return hashlib.sha256(
        f"{front_sha256}:{wrist_sha256}".encode("ascii")
    ).hexdigest()


def _json_bytes(value: Any, *, pretty: bool = True) -> bytes:
    options: dict[str, Any] = {
        "allow_nan": False,
        "ensure_ascii": False,
        "sort_keys": True,
    }
    if pretty:
        options["indent"] = 2
    else:
        options["separators"] = (",", ":")
    return (json.dumps(value, **options) + "\n").encode("utf-8")


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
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
    _write_exclusive(
        path,
        b"".join(_json_bytes(dict(row), pretty=False) for row in rows),
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _scalar(value: Any) -> Any:
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise ValueError(f"expected scalar-compatible value, got {array.shape}")
    return array[0].item()


def _constant(values: Sequence[Any], name: str) -> Any:
    unique = {_scalar(value) for value in values}
    if len(unique) != 1:
        raise ValueError(f"{name} changed within an episode")
    return next(iter(unique))


def _validate_sha256(value: str, name: str) -> str:
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} is not a lowercase SHA256")
    return value


def _layout(dataset_root: Path, expected_episodes: int) -> dict[str, Any]:
    info = _read_json(dataset_root / "meta/info.json")
    expected = {
        "codebase_version": "v2.1",
        "total_episodes": expected_episodes,
        "total_frames": expected_episodes * EPISODE_STEPS,
        "fps": FPS,
        "video_frame_alignment": "post_action",
        "paired_capture_schema_version": 1,
        "paired_capture_policy_version": POLICY_VERSION,
    }
    changed = {
        key: {"expected": value, "actual": info.get(key)}
        for key, value in expected.items()
        if info.get(key) != value
    }
    if changed:
        raise ValueError(f"fresh240 LeRobot metadata changed: {changed}")
    if info.get("total_videos") != expected_episodes * 2:
        raise ValueError("fresh240 dataset must have exactly two videos per episode")
    chunks_size = int(info.get("chunks_size", 0))
    if chunks_size <= 0:
        raise ValueError("invalid LeRobot chunk size")
    for key in ("data_path", "video_path", "paired_capture_path"):
        if not isinstance(info.get(key), str):
            raise ValueError(f"LeRobot metadata is missing {key}")
    features = info.get("features")
    if not isinstance(features, dict):
        raise ValueError("LeRobot features are missing")
    for video_key in (FRONT_KEY, WRIST_KEY):
        feature = features.get(video_key)
        media = feature.get("info", {}) if isinstance(feature, dict) else {}
        required = {
            "video.codec": "av1",
            "video.pix_fmt": "yuv420p",
            "video.fps": FPS,
            "video.height": HEIGHT,
            "video.width": WIDTH,
            "has_audio": False,
        }
        if (
            not isinstance(feature, dict)
            or feature.get("dtype") != "video"
            or feature.get("shape") != [HEIGHT, WIDTH, 3]
            or any(media.get(key) != value for key, value in required.items())
        ):
            raise ValueError(f"video media contract changed for {video_key}: {feature}")
    episode_rows = [
        json.loads(line)
        for line in (dataset_root / "meta/episodes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line
    ]
    if len(episode_rows) != expected_episodes:
        raise ValueError("episode metadata cardinality changed")
    if [int(row["episode_index"]) for row in episode_rows] != list(
        range(expected_episodes)
    ):
        raise ValueError("episode indices are not contiguous")
    if any(int(row["length"]) != EPISODE_STEPS for row in episode_rows):
        raise ValueError("not every episode is exactly 240 frames")
    return {
        "info": info,
        "episode_rows": episode_rows,
        "chunks_size": chunks_size,
    }


def _episode_paths(
    dataset_root: Path,
    layout: Mapping[str, Any],
    episode_index: int,
) -> dict[str, Path]:
    info = layout["info"]
    chunk = episode_index // int(layout["chunks_size"])
    return {
        "parquet": dataset_root
        / str(info["data_path"]).format(
            episode_chunk=chunk,
            episode_index=episode_index,
        ),
        "sidecar": dataset_root
        / str(info["paired_capture_path"]).format(
            episode_chunk=chunk,
            episode_index=episode_index,
        ),
        "front": dataset_root
        / str(info["video_path"]).format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key=FRONT_KEY,
        ),
        "wrist": dataset_root
        / str(info["video_path"]).format(
            episode_chunk=chunk,
            episode_index=episode_index,
            video_key=WRIST_KEY,
        ),
    }


def _decode_video(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    file_sha256 = _sha256(path)
    container = av.open(str(path))
    decoded: list[np.ndarray] = []
    source_formats: Counter[str] = Counter()
    try:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 0:
            raise ValueError(f"{path}: expected one video stream and no audio")
        stream = container.streams.video[0]
        decoder_name = stream.codec_context.name
        decoder_long_name = stream.codec_context.codec.long_name
        if "av1" not in decoder_long_name.lower():
            raise ValueError(
                f"{path}: decoder is {decoder_name}/{decoder_long_name}, "
                "expected an AV1 bitstream"
            )
        if (stream.width, stream.height) != (WIDTH, HEIGHT):
            raise ValueError(f"{path}: dimensions changed")
        if stream.average_rate is None or abs(float(stream.average_rate) - FPS) > 1e-6:
            raise ValueError(f"{path}: frame rate changed")
        for frame in container.decode(video=0):
            source_formats[frame.format.name] += 1
            decoded.append(frame.to_ndarray(format="rgb24"))
    finally:
        container.close()
    if len(decoded) != EPISODE_STEPS:
        raise ValueError(f"{path}: decoded {len(decoded)} frames, expected 240")
    if set(source_formats) != {"yuv420p"}:
        raise ValueError(f"{path}: decoded pixel format changed: {source_formats}")
    frames = np.ascontiguousarray(np.stack(decoded))
    if frames.dtype != np.uint8 or frames.shape != (
        EPISODE_STEPS,
        HEIGHT,
        WIDTH,
        3,
    ):
        raise ValueError(f"{path}: decoded RGB schema changed: {frames.shape}")
    return frames, {
        "path": str(path),
        "file_sha256": file_sha256,
        "decoded_rgb_sha256": _array_sha256(frames),
        "codec": "av1",
        "pyav_decoder": decoder_name,
        "pixel_format": "yuv420p",
        "fps": FPS,
        "frames": EPISODE_STEPS,
        "height": HEIGHT,
        "width": WIDTH,
        "decoder": "PyAV",
    }


def _sidecar_hashes(value: np.ndarray, name: str) -> list[str]:
    if value.shape != (EPISODE_STEPS,) or value.dtype.kind not in {"S", "U"}:
        raise ValueError(f"{name} must contain 240 encoded SHA256 strings")
    output = [
        item.decode("ascii") if isinstance(item, bytes) else str(item)
        for item in value.tolist()
    ]
    return [_validate_sha256(item, name) for item in output]


def _load_episode(
    *,
    dataset_root: Path,
    layout: Mapping[str, Any],
    episode_index: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    paths = _episode_paths(dataset_root, layout, episode_index)
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    table = pq.read_table(paths["parquet"])
    if table.num_rows != EPISODE_STEPS:
        raise ValueError(f"episode {episode_index}: parquet is not fixed240")
    required_columns = {
        "action",
        "reward",
        "terminated",
        "truncated",
        "success_once",
        "is_success",
        "task_id",
        "init_state_id",
        "reset_state_id",
        "episode_repeat",
        "frame_index",
        "timestamp",
        "done",
    }
    if not required_columns.issubset(table.column_names):
        raise ValueError(
            f"episode {episode_index}: missing parquet fields "
            f"{sorted(required_columns.difference(table.column_names))}"
        )
    values = table.select(sorted(required_columns)).to_pydict()
    task_id = int(_constant(values["task_id"], "task_id"))
    init_state_id = int(_constant(values["init_state_id"], "init_state_id"))
    reset_state_id = int(_constant(values["reset_state_id"], "reset_state_id"))
    episode_repeat = int(
        _constant(values["episode_repeat"], "episode_repeat")
    )
    label = bool(_constant(values["is_success"], "is_success"))
    if (
        not 0 <= task_id < 10
        or not 0 <= init_state_id < 50
        or reset_state_id != task_id * 50 + init_state_id
        or episode_repeat != 0
    ):
        raise ValueError(f"episode {episode_index}: invalid official identity")
    frame_indices = [int(_scalar(value)) for value in values["frame_index"]]
    if frame_indices != list(range(EPISODE_STEPS)):
        raise ValueError(f"episode {episode_index}: frame index gap")
    timestamps = np.asarray(
        [_scalar(value) for value in values["timestamp"]], dtype=np.float64
    )
    if not np.allclose(
        timestamps,
        np.arange(EPISODE_STEPS, dtype=np.float64) / FPS,
        rtol=0,
        atol=1e-6,
    ):
        raise ValueError(f"episode {episode_index}: timestamp gap")

    actions = np.asarray(values["action"], dtype=np.float32)
    rewards = np.asarray(
        [_scalar(value) for value in values["reward"]], dtype=np.float32
    )
    terminated = np.asarray(
        [_scalar(value) for value in values["terminated"]], dtype=bool
    )
    truncated = np.asarray(
        [_scalar(value) for value in values["truncated"]], dtype=bool
    )
    success_once = np.asarray(
        [_scalar(value) for value in values["success_once"]], dtype=bool
    )
    done = np.asarray([_scalar(value) for value in values["done"]], dtype=bool)
    if actions.shape != (EPISODE_STEPS, 7) or not np.isfinite(actions).all():
        raise ValueError(f"episode {episode_index}: action schema changed")
    expected_final_flag = np.zeros(EPISODE_STEPS, dtype=bool)
    expected_final_flag[-1] = True
    if (
        terminated.any()
        or not np.array_equal(truncated, expected_final_flag)
        or not np.array_equal(done, expected_final_flag)
    ):
        raise ValueError(
            f"episode {episode_index}: early exit, terminal repeat, or stitching"
        )

    with np.load(paths["sidecar"], allow_pickle=False) as capture:
        if not FRESH_SIDECAR_FIELDS.issubset(capture.files):
            raise ValueError(
                f"episode {episode_index}: fresh240 audit fields are missing"
            )
        if (
            int(_scalar(capture["schema_version"])) != 1
            or str(_scalar(capture["video_frame_alignment"])) != "post_action"
            or int(_scalar(capture["policy_version"])) != POLICY_VERSION
            or int(_scalar(capture["task_id"])) != task_id
            or int(_scalar(capture["init_state_id"])) != init_state_id
            or int(_scalar(capture["reset_state_id"])) != reset_state_id
            or int(_scalar(capture["episode_repeat"])) != episode_repeat
            or int(_scalar(capture["replica"])) != 0
            or int(_scalar(capture["fifo_entry"])) != reset_state_id
            or bool(_scalar(capture["real_success"])) != label
        ):
            raise ValueError(f"episode {episode_index}: sidecar identity changed")
        if (
            str(_scalar(capture["capture_timing"]))
            != "immediately_post_env_step"
            or str(_scalar(capture["raw_frame_sha256_basis"]))
            != "sha256(contiguous_uint8_RGB_HWC_bytes)"
        ):
            raise ValueError(f"episode {episode_index}: capture timing changed")
        capture_actions = np.asarray(capture["actions"], dtype=np.float32)
        capture_rewards = np.asarray(capture["rewards"], dtype=np.float32)
        capture_terminated = np.asarray(capture["terminated"], dtype=bool)
        capture_truncated = np.asarray(capture["truncated"], dtype=bool)
        check_success = np.asarray(
            capture["instantaneous_env_check_success"], dtype=bool
        )
        capture_success_once = np.asarray(capture["success_once"], dtype=bool)
        record_reset = np.asarray(capture["record_reset"], dtype=bool)
        segment_ids = np.asarray(capture["segment_ids"], dtype=np.int64)
        if (
            not np.array_equal(capture_actions, actions)
            or not np.array_equal(capture_rewards, rewards)
            or not np.array_equal(capture_terminated, terminated)
            or not np.array_equal(capture_truncated, truncated)
            or not np.array_equal(capture_success_once, success_once)
        ):
            raise ValueError(f"episode {episode_index}: sidecar/parquet mismatch")
        for name, array in (
            ("reward", capture_rewards),
            ("terminated", capture_terminated),
            ("truncated", capture_truncated),
            ("instantaneous_check_success", check_success),
            ("success_once", capture_success_once),
            ("record_reset", record_reset),
            ("segment_ids", segment_ids),
        ):
            if array.shape != (EPISODE_STEPS,):
                raise ValueError(
                    f"episode {episode_index}: {name} is not length 240"
                )
        expected_latch = np.logical_or.accumulate(check_success)
        if (
            not np.array_equal(success_once, expected_latch)
            or bool(success_once[-1]) != label
        ):
            raise ValueError(f"episode {episode_index}: success latch changed")
        if record_reset.any() or segment_ids.any():
            raise ValueError(
                f"episode {episode_index}: reset stitching or segment splicing"
            )
        success_indices = np.flatnonzero(success_once)
        first_success_frame = (
            int(success_indices[0]) if success_indices.size else None
        )
        first_success_step = (
            first_success_frame + 1 if first_success_frame is not None else -1
        )
        if int(_scalar(capture["first_success_step"])) != first_success_step:
            raise ValueError(f"episode {episode_index}: first success changed")
        raw_front_frame_sha256 = _sidecar_hashes(
            np.asarray(capture["raw_front_frame_sha256"]),
            "raw_front_frame_sha256",
        )
        raw_wrist_frame_sha256 = _sidecar_hashes(
            np.asarray(capture["raw_wrist_frame_sha256"]),
            "raw_wrist_frame_sha256",
        )
        raw_front_sequence_sha256 = _validate_sha256(
            str(_scalar(capture["raw_front_sequence_sha256"])),
            "raw_front_sequence_sha256",
        )
        raw_wrist_sequence_sha256 = _validate_sha256(
            str(_scalar(capture["raw_wrist_sequence_sha256"])),
            "raw_wrist_sequence_sha256",
        )
        task_name = str(_scalar(capture["task_name"]))

    front, front_media = _decode_video(paths["front"])
    wrist, wrist_media = _decode_video(paths["wrist"])
    positive_windows = sum(
        label
        and end_exclusive
        >= (first_success_frame + 1 if first_success_frame is not None else math.inf)
        for end_exclusive in WINDOW_ENDS
    )
    return (
        {
            "schema_version": "fresh240_episode_audit_v1",
            "episode_index": episode_index,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "reset_state_id": reset_state_id,
            "episode_repeat": episode_repeat,
            "task_name": task_name,
            "label": int(label),
            "first_success_frame": first_success_frame,
            "first_success_exclusive": (
                first_success_frame + 1
                if first_success_frame is not None
                else -1
            ),
            "steps": EPISODE_STEPS,
            "true_post_action_frames": EPISODE_STEPS,
            "reward_count": int(rewards.size),
            "terminated_true_count": int(terminated.sum()),
            "truncated_true_indices": np.flatnonzero(truncated).tolist(),
            "instantaneous_check_success_true_count": int(check_success.sum()),
            "success_once_true_count": int(success_once.sum()),
            "action_sha256": _array_sha256(actions),
            "sidecar_sha256": _sha256(paths["sidecar"]),
            "front_video": front_media,
            "wrist_video": wrist_media,
            "encoded_video_pair_sha256": _pair_sha256(
                front_media["file_sha256"],
                wrist_media["file_sha256"],
            ),
            "decoded_video_pair_sha256": _pair_sha256(
                front_media["decoded_rgb_sha256"],
                wrist_media["decoded_rgb_sha256"],
            ),
            "raw_front_frame_sha256_count": len(raw_front_frame_sha256),
            "raw_wrist_frame_sha256_count": len(raw_wrist_frame_sha256),
            "raw_front_sequence_sha256": raw_front_sequence_sha256,
            "raw_wrist_sequence_sha256": raw_wrist_sequence_sha256,
            "positive_window_count": int(positive_windows),
            "post_success_frames_strict": (
                EPISODE_STEPS - first_success_frame - 1
                if first_success_frame is not None
                else None
            ),
            "frames_from_first_success_inclusive": (
                EPISODE_STEPS - first_success_frame
                if first_success_frame is not None
                else None
            ),
            "no_early_exit": True,
            "no_reset_stitch": True,
            "no_terminal_frame_repeat_or_padding": True,
            "policy_visible_success": False,
        },
        front,
        wrist,
    )


def _score_episode(
    *,
    audit: dict[str, Any],
    front: np.ndarray,
    wrist: np.ndarray,
    model: torch.nn.Module,
    contract: Mapping[str, Any],
    device: torch.device,
    batch_size: int,
    verify_independent_parity: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    if WINDOW_ENDS != EXPECTED_WINDOW_ENDS:
        raise RuntimeError(f"window schedule changed: {WINDOW_ENDS}")
    scores, parity = _score_ends(
        model=model,
        device=device,
        front_frames=front,
        wrist_frames=wrist,
        ends=WINDOW_ENDS,
        batch_size=batch_size,
        verify_independent_parity=verify_independent_parity,
    )
    top_scores: list[float] = []
    first_trigger_end: int | None = None
    first_correct_trigger_end: int | None = None
    first_success_exclusive = int(audit["first_success_exclusive"])
    label = int(audit["label"])
    windows: list[dict[str, Any]] = []
    for end_exclusive in WINDOW_ENDS:
        logit0, logit1, score = scores[end_exclusive]
        top_scores.append(float(score))
        top_scores.sort(reverse=True)
        del top_scores[2:]
        aggregate = (
            float(sum(top_scores) / 2.0) if len(top_scores) == 2 else None
        )
        triggered = aggregate is not None and aggregate >= THRESHOLD
        window_label = int(
            label == 1 and end_exclusive >= first_success_exclusive
        )
        if triggered and first_trigger_end is None:
            first_trigger_end = end_exclusive
        if triggered and window_label and first_correct_trigger_end is None:
            first_correct_trigger_end = end_exclusive
        windows.append(
            {
                "schema_version": "fresh240_window_score_v1",
                "episode_index": audit["episode_index"],
                "task_id": audit["task_id"],
                "init_state_id": audit["init_state_id"],
                "label": label,
                "first_success_frame": audit["first_success_frame"],
                "first_success_exclusive": first_success_exclusive,
                "end_exclusive": end_exclusive,
                "window_label": window_label,
                "logit_not_success": logit0,
                "logit_success": logit1,
                "raw_score": score,
                "running_lifetime_top2_mean": aggregate,
                "threshold": THRESHOLD,
                "triggered": triggered,
            }
        )
    if len(top_scores) != 2:
        raise RuntimeError("official top-2 aggregation saw fewer than two windows")
    final_score = float(sum(top_scores) / 2.0)
    premature = bool(
        first_trigger_end is not None
        and (label == 0 or first_trigger_end < first_success_exclusive)
    )
    episode = {
        **audit,
        "window_ends": list(WINDOW_ENDS),
        "window_count": len(WINDOW_ENDS),
        "score": final_score,
        "prediction": int(final_score >= THRESHOLD),
        "threshold": THRESHOLD,
        "aggregation": "running_lifetime_top2_mean",
        "aggregation_k": 2,
        "first_trigger_end_exclusive": first_trigger_end,
        "premature_trigger": premature,
        "first_correct_trigger_end_exclusive": first_correct_trigger_end,
        "first_correct_trigger_delay_frames": (
            first_correct_trigger_end - first_success_exclusive
            if first_correct_trigger_end is not None and label == 1
            else None
        ),
    }
    parity_rows = [
        {
            **row,
            "episode_index": audit["episode_index"],
            "task_id": audit["task_id"],
            "init_state_id": audit["init_state_id"],
        }
        for row in parity
    ]
    return episode, windows, parity_rows


def score_shard(args: argparse.Namespace) -> int:
    if (
        args.world_size <= 0
        or args.slot < 0
        or args.slot >= args.world_size
        or args.batch_size <= 0
    ):
        raise ValueError("invalid shard or batch configuration")
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, mode=0o700)
    if _sha256(args.checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("deployment checkpoint SHA256 changed")
    protocol = _read_json(args.protocol)
    if (
        int(protocol["rollout_seed_contract"]["base_rollout_seed"])
        != 200783341048829096
        or float(protocol["reward_model"]["threshold"]) != THRESHOLD
        or protocol["status"] != "locked_before_any_rollout"
    ):
        raise ValueError("locked protocol changed")
    layout = _layout(args.dataset_root, args.expected_episodes)
    assigned = [
        index
        for index in range(args.expected_episodes)
        if index % args.world_size == args.slot
    ]
    if torch.cuda.device_count() != 1:
        raise RuntimeError("each scorer process must see exactly one GPU")
    device = torch.device("cuda", 0)
    model, checkpoint_payload = load_checkpoint(
        str(args.checkpoint), map_location="cpu"
    )
    contract = _checkpoint_contract(checkpoint_payload)
    if (
        float(contract["threshold"]) != THRESHOLD
        or int(contract["online_episode_aggregator_k"]) != 2
    ):
        raise ValueError("deployment score contract changed")
    model = model.to(device).eval()

    episodes: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    parity: list[dict[str, Any]] = []
    for position, episode_index in enumerate(assigned, start=1):
        audit, front, wrist = _load_episode(
            dataset_root=args.dataset_root,
            layout=layout,
            episode_index=episode_index,
        )
        episode, episode_windows, episode_parity = _score_episode(
            audit=audit,
            front=front,
            wrist=wrist,
            model=model,
            contract=contract,
            device=device,
            batch_size=args.batch_size,
            verify_independent_parity=args.verify_independent_parity,
        )
        episodes.append(episode)
        windows.extend(episode_windows)
        parity.extend(episode_parity)
        print(
            json.dumps(
                {
                    "event": "fresh240_score_progress",
                    "slot": args.slot,
                    "processed": position,
                    "assigned": len(assigned),
                    "episode_index": episode_index,
                    "task_id": episode["task_id"],
                    "init_state_id": episode["init_state_id"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    _write_jsonl(args.output_dir / "episode_scores.jsonl", episodes)
    _write_jsonl(args.output_dir / "window_scores.jsonl", windows)
    _write_jsonl(args.output_dir / "official_independent_parity.jsonl", parity)
    parity_max = max(
        (float(row["score_abs_error"]) for row in parity), default=0.0
    )
    _write_json(
        args.output_dir / "summary.json",
        {
            "schema_version": "fresh240_score_shard_summary_v1",
            "status": "passed",
            "created_utc": _utc(),
            "slot": args.slot,
            "world_size": args.world_size,
            "assigned_episode_indices": assigned,
            "episodes": len(episodes),
            "windows": len(windows),
            "parity_rows": len(parity),
            "parity_max_score_abs_error": parity_max,
            "verify_independent_parity": args.verify_independent_parity,
            "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "threshold": THRESHOLD,
            "aggregation": "running_lifetime_top2_mean",
            "aggregation_k": 2,
            "window_ends": list(WINDOW_ENDS),
        },
    )
    return 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def smoke_gate(args: argparse.Namespace) -> int:
    output = args.output_dir
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, mode=0o700)
    try:
        summary = _read_json(args.score_dir / "summary.json")
        episodes = _read_jsonl(args.score_dir / "episode_scores.jsonl")
        windows = _read_jsonl(args.score_dir / "window_scores.jsonl")
        parity = _read_jsonl(
            args.score_dir / "official_independent_parity.jsonl"
        )
        by_identity = {
            (int(row["task_id"]), int(row["init_state_id"])): row
            for row in episodes
        }
        expected = {(0, 46): 1, (3, 0): 0}
        if (
            summary.get("status") != "passed"
            or len(episodes) != 2
            or len(by_identity) != 2
            or {identity: int(row["label"]) for identity, row in by_identity.items()}
            != expected
            or len(windows) != 2 * len(WINDOW_ENDS)
            or len(parity) != 2 * len(WINDOW_ENDS)
        ):
            raise RuntimeError("fixed smoke identities or actual labels did not pass")
        for row in episodes:
            if (
                int(row["steps"]) != EPISODE_STEPS
                or int(row["true_post_action_frames"]) != EPISODE_STEPS
                or int(row["terminated_true_count"]) != 0
                or row["truncated_true_indices"] != [EPISODE_STEPS - 1]
                or int(row["raw_front_frame_sha256_count"]) != EPISODE_STEPS
                or int(row["raw_wrist_frame_sha256_count"]) != EPISODE_STEPS
                or row["no_early_exit"] is not True
                or row["no_reset_stitch"] is not True
                or row["no_terminal_frame_repeat_or_padding"] is not True
            ):
                raise RuntimeError("smoke trajectory integrity gate failed")
        parity_max = max(float(row["score_abs_error"]) for row in parity)
        if parity_max > 1e-6:
            raise RuntimeError(
                f"official/independent score error {parity_max} exceeded 1e-6"
            )
        _write_json(
            output / "SMOKE_PASSED.json",
            {
                "schema_version": "fresh240_smoke_gate_v1",
                "status": "passed",
                "created_utc": _utc(),
                "episodes": 2,
                "identities_and_actual_labels": {
                    "task0_init46": "success",
                    "task3_init0": "failure",
                },
                "steps_per_episode": EPISODE_STEPS,
                "true_post_action_frames_per_episode": EPISODE_STEPS,
                "no_early_exit": True,
                "no_reset_stitch": True,
                "official_independent_score_max_abs_error": parity_max,
                "formal_500_authorized": True,
                "retry_or_smoke_identity_substitution_performed": False,
            },
        )
    except Exception as error:
        _write_json(
            output / "SMOKE_FAILED.json",
            {
                "schema_version": "fresh240_smoke_gate_v1",
                "status": "failed",
                "created_utc": _utc(),
                "error_type": type(error).__name__,
                "error": str(error),
                "formal_500_authorized": False,
                "retry_or_smoke_identity_substitution_performed": False,
            },
        )
        raise
    return 0


def _ece(labels: Sequence[int], scores: Sequence[float], bins: int = 15) -> float:
    if len(labels) != len(scores) or not labels:
        raise ValueError("ECE inputs must be non-empty and aligned")
    total = len(labels)
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        indices = [
            index
            for index, score in enumerate(scores)
            if score >= lower
            and (score < upper or (bin_index == bins - 1 and score <= upper))
        ]
        if not indices:
            continue
        confidence = statistics.mean(scores[index] for index in indices)
        accuracy = statistics.mean(labels[index] for index in indices)
        error += len(indices) / total * abs(accuracy - confidence)
    return float(error)


def _ranking_metrics(
    labels: Sequence[int], scores: Sequence[float]
) -> dict[str, float | None]:
    if len(set(labels)) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
    }


def _complete_metrics(
    rows: Sequence[Mapping[str, Any]],
    *,
    label_key: str = "label",
    score_key: str = "score",
) -> dict[str, Any]:
    labels = [int(row[label_key]) for row in rows]
    scores = [float(row[score_key]) for row in rows]
    base = binary_metrics(labels, scores, threshold=THRESHOLD)
    predictions = [int(score >= THRESHOLD) for score in scores]
    ranking = _ranking_metrics(labels, scores)
    return {
        "count": len(labels),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
        "threshold": THRESHOLD,
        "TP": int(base["tp"]),
        "FP": int(base["fp"]),
        "TN": int(base["tn"]),
        "FN": int(base["fn"]),
        "success_precision": float(base["success_precision"]),
        "success_recall": float(base["success_recall"]),
        "success_f1": float(base["success_f1"]),
        "failure_precision": float(base["failure_precision"]),
        "failure_recall": float(base["failure_recall"]),
        "failure_f1": float(base["failure_f1"]),
        "macro_f1": float(base["macro_f1"]),
        "micro_f1": float(
            f1_score(labels, predictions, average="micro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(labels, predictions, average="weighted", zero_division=0)
        ),
        "accuracy": float(base["accuracy"]),
        "AUROC": ranking["auroc"],
        "AUPRC": ranking["auprc"],
        "ECE_15_equal_width": _ece(labels, scores, bins=15),
    }


def _distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "min": int(array.min()),
        "max": int(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "median": float(np.median(array)),
        "quantiles": {
            str(quantile): float(np.quantile(array, quantile))
            for quantile in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
        },
        "histogram_20_frame_bins": {
            f"{start:03d}-{min(start + 19, 239):03d}": int(
                np.logical_and(array >= start, array < start + 20).sum()
            )
            for start in range(0, 240, 20)
        },
    }


def _hash_paths(paths: Sequence[Path], workers: int = 32) -> dict[str, str]:
    unique = sorted(set(paths), key=str)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        hashes = list(executor.map(_sha256, unique))
    return {str(path): digest for path, digest in zip(unique, hashes, strict=True)}


def _frozen_action_hashes(root: Path) -> set[str]:
    hashes: set[str] = set()
    for parquet in sorted(root.glob("shards/slot_*/data/chunk-*/file-*.parquet")):
        table = pq.read_table(parquet, columns=["episode_index", "action"])
        values = table.to_pydict()
        grouped: dict[int, list[Any]] = defaultdict(list)
        for episode_index, action in zip(
            values["episode_index"], values["action"], strict=True
        ):
            grouped[int(episode_index)].append(action)
        for actions in grouped.values():
            array = np.asarray(actions, dtype=np.float32)
            hashes.add(_array_sha256(array))
    if len(hashes) != 500:
        raise RuntimeError(
            f"frozen500 action hash cardinality changed: {len(hashes)}"
        )
    return hashes


def _overlap_report(
    *,
    episodes: Sequence[Mapping[str, Any]],
    promotion_validation_report: Path,
    promotion_dataset: Path,
    frozen_dataset: Path,
) -> dict[str, Any]:
    new_actions = {str(row["action_sha256"]) for row in episodes}
    new_front_files = {
        str(row["front_video"]["file_sha256"]) for row in episodes
    }
    new_wrist_files = {
        str(row["wrist_video"]["file_sha256"]) for row in episodes
    }
    new_pairs = {str(row["encoded_video_pair_sha256"]) for row in episodes}
    promotion_report = _read_json(promotion_validation_report)
    promotion_records = list(promotion_report["episode_records"])
    if len(promotion_records) != 2500:
        raise RuntimeError("promotion episode record cardinality changed")
    promotion_actions = {
        str(record["actions_sha256"]) for record in promotion_records
    }
    promotion_paths: list[Path] = []
    for record in promotion_records:
        promotion_paths.extend(
            (
                promotion_dataset / str(record["front_video"]),
                promotion_dataset / str(record["wrist_video"]),
            )
        )
    promotion_file_hashes = _hash_paths(promotion_paths)
    promotion_front = {
        promotion_file_hashes[str(promotion_dataset / str(record["front_video"]))]
        for record in promotion_records
    }
    promotion_wrist = {
        promotion_file_hashes[str(promotion_dataset / str(record["wrist_video"]))]
        for record in promotion_records
    }
    promotion_pairs = {
        _pair_sha256(
            promotion_file_hashes[
                str(promotion_dataset / str(record["front_video"]))
            ],
            promotion_file_hashes[
                str(promotion_dataset / str(record["wrist_video"]))
            ],
        )
        for record in promotion_records
    }

    frozen_manifest = _read_json(frozen_dataset / "dataset_manifest.json")
    frozen_video_inventory = [
        record
        for record in frozen_manifest["inventory"]
        if str(record["path"]).endswith(".mp4")
    ]
    if len(frozen_video_inventory) != 16:
        raise RuntimeError("frozen500 encoded video object inventory changed")
    frozen_video_files = {
        str(record["sha256"]) for record in frozen_video_inventory
    }
    frozen_actions = _frozen_action_hashes(frozen_dataset)

    def intersection(left: set[str], right: set[str]) -> list[str]:
        return sorted(left.intersection(right))

    promotion_action_overlap = intersection(new_actions, promotion_actions)
    promotion_front_overlap = intersection(new_front_files, promotion_front)
    promotion_wrist_overlap = intersection(new_wrist_files, promotion_wrist)
    promotion_pair_overlap = intersection(new_pairs, promotion_pairs)
    frozen_action_overlap = intersection(new_actions, frozen_actions)
    frozen_encoded_object_overlap = intersection(
        new_front_files.union(new_wrist_files), frozen_video_files
    )
    return {
        "schema_version": "fresh240_historical_sha_overlap_v1",
        "new": {
            "episodes": len(episodes),
            "unique_action_sha256": len(new_actions),
            "unique_front_encoded_file_sha256": len(new_front_files),
            "unique_wrist_encoded_file_sha256": len(new_wrist_files),
            "unique_encoded_video_pair_sha256": len(new_pairs),
        },
        "promotion": {
            "episodes": 2500,
            "action_sha256_basis": "sha256(contiguous_float32_240x7_bytes)",
            "encoded_video_sha256_basis": "sha256(exact_mp4_file_bytes)",
            "action_overlap_count": len(promotion_action_overlap),
            "front_encoded_file_overlap_count": len(promotion_front_overlap),
            "wrist_encoded_file_overlap_count": len(promotion_wrist_overlap),
            "encoded_video_pair_overlap_count": len(promotion_pair_overlap),
            "action_overlap_sha256": promotion_action_overlap,
            "front_overlap_sha256": promotion_front_overlap,
            "wrist_overlap_sha256": promotion_wrist_overlap,
            "pair_overlap_sha256": promotion_pair_overlap,
            "overlaps_were_filtered": False,
        },
        "frozen500": {
            "episodes": 500,
            "action_sha256_basis": (
                "sha256(contiguous_float32_per_episode_action_bytes); "
                "historical episode lengths retained"
            ),
            "encoded_video_sha256_basis": "sha256(exact_mp4_file_bytes)",
            "encoded_video_granularity": (
                "frozen500 stores 16 concatenated shard/view MP4 objects; "
                "the exact-file check compares new per-episode MP4 hashes "
                "against those immutable shard object hashes"
            ),
            "action_overlap_count": len(frozen_action_overlap),
            "encoded_video_object_overlap_count": len(
                frozen_encoded_object_overlap
            ),
            "action_overlap_sha256": frozen_action_overlap,
            "encoded_video_object_overlap_sha256": frozen_encoded_object_overlap,
            "overlaps_were_filtered": False,
        },
        "disposition": (
            "All overlaps, if any, are disclosed and retained; no episode was "
            "screened, filtered, or replaced."
        ),
    }


def _markdown_report(
    overall: Mapping[str, Any],
    window: Mapping[str, Any],
    gate: Mapping[str, Any],
    per_task: Sequence[Mapping[str, Any]],
    trigger: Mapping[str, Any],
    overlap: Mapping[str, Any],
) -> str:
    lines = [
        "# Promotion-matched fresh240 real-LIBERO RM F1",
        "",
        (
            f"Canonical one-shot gate: **{gate['status']}** — episode class-1 "
            f"success F1 = {overall['success_f1']:.6f}; required strictly > 0.90."
        ),
        "",
        "This is 500 fresh policy rollouts over the same 50 official init states "
        "per LIBERO Spatial task. It is a fresh rollout repeat, not an "
        "init-state-disjoint test.",
        "",
        "## Episode metrics",
        "",
        (
            f"TP={overall['TP']}, FP={overall['FP']}, TN={overall['TN']}, "
            f"FN={overall['FN']}; precision={overall['success_precision']:.6f}, "
            f"recall={overall['success_recall']:.6f}, "
            f"success F1={overall['success_f1']:.6f}, "
            f"failure F1={overall['failure_f1']:.6f}, "
            f"macro F1={overall['macro_f1']:.6f}, "
            f"micro F1={overall['micro_f1']:.6f}, "
            f"weighted F1={overall['weighted_f1']:.6f}."
        ),
        "",
        (
            f"AUROC={overall['AUROC']}, AUPRC={overall['AUPRC']}, "
            f"ECE(15 equal-width)={overall['ECE_15_equal_width']:.6f}."
        ),
        "",
        "## Window metric (reported separately)",
        "",
        (
            f"Window success F1={window['success_f1']:.6f}; this is not subject "
            "to the >0.90 episode gate."
        ),
        "",
        "## Per task",
        "",
        "| Task | Successes/50 | TP | FP | TN | FN | Success F1 | AUROC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_task:
        metrics = row["metrics"]
        lines.append(
            f"| {row['task_id']} | {metrics['positives']}/50 | "
            f"{metrics['TP']} | {metrics['FP']} | {metrics['TN']} | "
            f"{metrics['FN']} | {metrics['success_f1']:.6f} | "
            f"{metrics['AUROC']} |"
        )
    lines.extend(
        [
            "",
            "## Trigger and overlap summary",
            "",
            (
                f"Premature triggers={trigger['premature_trigger_episodes']}; "
                f"failure triggers={trigger['failure_trigger_episodes']}; "
                f"successful episodes with a correct trigger="
                f"{trigger['success_episodes_with_correct_trigger']}."
            ),
            "",
            (
                "Promotion overlap: "
                f"actions={overlap['promotion']['action_overlap_count']}, "
                f"front files={overlap['promotion']['front_encoded_file_overlap_count']}, "
                f"wrist files={overlap['promotion']['wrist_encoded_file_overlap_count']}, "
                f"video pairs={overlap['promotion']['encoded_video_pair_overlap_count']}."
            ),
            "",
            (
                "Frozen500 overlap: "
                f"actions={overlap['frozen500']['action_overlap_count']}, "
                "encoded video objects="
                f"{overlap['frozen500']['encoded_video_object_overlap_count']}."
            ),
            "",
            "No overlap was filtered. No threshold, aggregation, seed, policy, "
            "or checkpoint was changed after the protocol lock.",
            "",
        ]
    )
    return "\n".join(lines)


def aggregate(args: argparse.Namespace) -> int:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True, mode=0o700)
    episodes: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    for slot in range(args.world_size):
        shard = args.score_root / f"slot_{slot}"
        summary = _read_json(shard / "summary.json")
        if summary.get("status") != "passed" or int(summary["slot"]) != slot:
            raise RuntimeError(f"score shard {slot} did not pass")
        episodes.extend(_read_jsonl(shard / "episode_scores.jsonl"))
        windows.extend(_read_jsonl(shard / "window_scores.jsonl"))
    episodes.sort(key=lambda row: int(row["episode_index"]))
    windows.sort(
        key=lambda row: (int(row["episode_index"]), int(row["end_exclusive"]))
    )
    if (
        len(episodes) != 500
        or [int(row["episode_index"]) for row in episodes] != list(range(500))
        or len(windows) != 500 * len(WINDOW_ENDS)
    ):
        raise RuntimeError("formal score shards do not cover exactly 500 episodes")
    identities = {
        (int(row["task_id"]), int(row["init_state_id"])) for row in episodes
    }
    if identities != {(task, init) for task in range(10) for init in range(50)}:
        raise RuntimeError("formal result does not cover the official 10x50 matrix")

    overall = _complete_metrics(episodes)
    window_metrics = _complete_metrics(
        [
            {"label": row["window_label"], "score": row["raw_score"]}
            for row in windows
        ]
    )
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in episodes:
        grouped[int(row["task_id"])].append(row)
    per_task: list[dict[str, Any]] = []
    reverse_tasks: list[int] = []
    near_random_tasks: list[int] = []
    for task_id in range(10):
        task_rows = grouped[task_id]
        metrics = _complete_metrics(task_rows)
        if metrics["AUROC"] is not None and float(metrics["AUROC"]) < 0.5:
            reverse_tasks.append(task_id)
        if metrics["AUROC"] is not None and abs(float(metrics["AUROC"]) - 0.5) <= 0.1:
            near_random_tasks.append(task_id)
        per_task.append(
            {
                "task_id": task_id,
                "task_name": task_rows[0]["task_name"],
                "metrics": metrics,
            }
        )

    success_rows = [row for row in episodes if int(row["label"]) == 1]
    first_success_frames = [
        int(row["first_success_frame"]) for row in success_rows
    ]
    correct_delays = [
        int(row["first_correct_trigger_delay_frames"])
        for row in success_rows
        if row["first_correct_trigger_delay_frames"] is not None
    ]
    trigger = {
        "schema_version": "fresh240_trigger_metrics_v1",
        "threshold": THRESHOLD,
        "aggregation": "running_lifetime_top2_mean",
        "aggregation_k": 2,
        "success_episodes": len(success_rows),
        "premature_trigger_episodes": sum(
            bool(row["premature_trigger"]) for row in episodes
        ),
        "premature_success_trigger_episodes": sum(
            int(row["label"]) == 1 and bool(row["premature_trigger"])
            for row in episodes
        ),
        "failure_trigger_episodes": sum(
            int(row["label"]) == 0
            and row["first_trigger_end_exclusive"] is not None
            for row in episodes
        ),
        "success_episodes_with_correct_trigger": len(correct_delays),
        "success_episodes_without_correct_trigger": len(success_rows)
        - len(correct_delays),
        "first_correct_trigger_delay_frames": _distribution(correct_delays),
    }
    first_success = {
        "schema_version": "fresh240_first_success_distribution_v1",
        "frame_indexing": "zero-based post-action frame",
        "overall": _distribution(first_success_frames),
        "per_task": {
            str(task_id): _distribution(
                [
                    int(row["first_success_frame"])
                    for row in grouped[task_id]
                    if int(row["label"]) == 1
                ]
            )
            for task_id in range(10)
        },
    }
    success_diagnostics = [
        {
            "episode_index": row["episode_index"],
            "task_id": row["task_id"],
            "init_state_id": row["init_state_id"],
            "first_success_frame": row["first_success_frame"],
            "post_success_frames_strict": row["post_success_frames_strict"],
            "frames_from_first_success_inclusive": row[
                "frames_from_first_success_inclusive"
            ],
            "positive_window_count": row["positive_window_count"],
            "first_correct_trigger_end_exclusive": row[
                "first_correct_trigger_end_exclusive"
            ],
            "first_correct_trigger_delay_frames": row[
                "first_correct_trigger_delay_frames"
            ],
            "premature_trigger": row["premature_trigger"],
        }
        for row in success_rows
    ]
    overlap = _overlap_report(
        episodes=episodes,
        promotion_validation_report=args.promotion_validation_report,
        promotion_dataset=args.promotion_dataset,
        frozen_dataset=args.frozen_dataset,
    )
    gate_passed = float(overall["success_f1"]) > 0.90
    gate = {
        "schema_version": "fresh240_canonical_gate_v1",
        "metric": "episode_level_class_1_success_f1",
        "value": overall["success_f1"],
        "operator": ">",
        "threshold": 0.90,
        "passed": gate_passed,
        "status": "PASSED" if gate_passed else "FAILED",
        "one_shot": True,
        "rerun_or_parameter_change_performed": False,
        "window_f1_is_not_the_canonical_gate": True,
    }
    diagnostics = {
        "schema_version": "fresh240_task_diagnostics_v1",
        "reverse_tasks_auroc_below_0_5": reverse_tasks,
        "near_random_tasks_abs_auroc_minus_0_5_le_0_1": near_random_tasks,
        "near_random_tolerance_predeclared": 0.1,
    }

    _write_jsonl(args.output_dir / "episode_scores.jsonl", episodes)
    _write_jsonl(args.output_dir / "window_scores.jsonl", windows)
    _write_jsonl(
        args.output_dir / "successful_episode_post_success_diagnostics.jsonl",
        success_diagnostics,
    )
    _write_json(args.output_dir / "overall_metrics.json", overall)
    _write_json(args.output_dir / "window_metrics.json", window_metrics)
    _write_json(args.output_dir / "canonical_gate.json", gate)
    _write_json(args.output_dir / "trigger_metrics.json", trigger)
    _write_json(
        args.output_dir / "first_success_frame_distribution.json", first_success
    )
    _write_json(args.output_dir / "task_diagnostics.json", diagnostics)
    _write_json(args.output_dir / "historical_sha_overlap.json", overlap)
    _write_json(args.output_dir / "per_task_metrics.json", {"tasks": per_task})
    csv_path = args.output_dir / "per_task_metrics.csv"
    if csv_path.exists():
        raise FileExistsError(csv_path)
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task_id",
                "task_name",
                "episodes",
                "successes",
                "TP",
                "FP",
                "TN",
                "FN",
                "success_precision",
                "success_recall",
                "success_f1",
                "failure_f1",
                "macro_f1",
                "micro_f1",
                "weighted_f1",
                "AUROC",
                "AUPRC",
                "ECE",
            ]
        )
        for row in per_task:
            metric = row["metrics"]
            writer.writerow(
                [
                    row["task_id"],
                    row["task_name"],
                    metric["count"],
                    metric["positives"],
                    metric["TP"],
                    metric["FP"],
                    metric["TN"],
                    metric["FN"],
                    metric["success_precision"],
                    metric["success_recall"],
                    metric["success_f1"],
                    metric["failure_f1"],
                    metric["macro_f1"],
                    metric["micro_f1"],
                    metric["weighted_f1"],
                    metric["AUROC"],
                    metric["AUPRC"],
                    metric["ECE_15_equal_width"],
                ]
            )
        stream.flush()
        os.fsync(stream.fileno())
    _write_exclusive(
        args.output_dir / "report.md",
        _markdown_report(
            overall,
            window_metrics,
            gate,
            per_task,
            trigger,
            overlap,
        ).encode("utf-8"),
    )
    _write_json(
        args.output_dir / "COMPLETE.json",
        {
            "schema_version": "fresh240_formal_complete_v1",
            "status": "complete",
            "created_utc": _utc(),
            "episodes": 500,
            "frames": 500 * EPISODE_STEPS,
            "windows": len(windows),
            "canonical_gate": gate,
            "same_official_init_states_as_promotion": True,
            "init_state_disjoint": False,
            "fresh_rollouts": True,
            "recorded_promotion_actions_or_videos_reused": False,
            "threshold_or_aggregation_tuned": False,
            "result_driven_rerun_performed": False,
        },
    )
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser()
    commands = root.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score-shard")
    score.add_argument("--dataset-root", type=Path, required=True)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--protocol", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--expected-episodes", type=int, required=True)
    score.add_argument("--slot", type=int, required=True)
    score.add_argument("--world-size", type=int, required=True)
    score.add_argument("--batch-size", type=int, default=32)
    score.add_argument("--verify-independent-parity", action="store_true")
    score.set_defaults(handler=score_shard)

    smoke = commands.add_parser("smoke-gate")
    smoke.add_argument("--score-dir", type=Path, required=True)
    smoke.add_argument("--output-dir", type=Path, required=True)
    smoke.set_defaults(handler=smoke_gate)

    final = commands.add_parser("aggregate")
    final.add_argument("--score-root", type=Path, required=True)
    final.add_argument("--output-dir", type=Path, required=True)
    final.add_argument("--world-size", type=int, default=8)
    final.add_argument(
        "--promotion-validation-report", type=Path, required=True
    )
    final.add_argument("--promotion-dataset", type=Path, required=True)
    final.add_argument("--frozen-dataset", type=Path, required=True)
    final.set_defaults(handler=aggregate)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    for name in (
        "dataset_root",
        "checkpoint",
        "protocol",
        "score_dir",
        "score_root",
        "promotion_validation_report",
        "promotion_dataset",
        "frozen_dataset",
    ):
        if hasattr(args, name):
            value = getattr(args, name)
            setattr(args, name, value.resolve(strict=True))
    if hasattr(args, "output_dir"):
        args.output_dir = args.output_dir.resolve()
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
