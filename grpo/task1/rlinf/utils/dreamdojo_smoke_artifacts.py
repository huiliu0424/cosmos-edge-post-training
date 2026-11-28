"""Materialize and validate DreamDojo PPO smoke trajectory artifacts."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from rlinf.utils.init_state_dataset_queue import SeededInitStateDatasetQueue

TRAJECTORIES_PER_CYCLE = 512
STATES_PER_CYCLE = 64
REPLICAS_PER_STATE = 8
ACTOR_RANKS = 32
ROLLOUT_EPOCHS = 2
TRAJECTORY_FRAMES = 240
VIDEO_FPS = 20
RM_WINDOW_COUNT = 45
RM_WINDOW_SIZE = 8
RM_WINDOW_STRIDE = 4
RM_FIRST_END = 64


def build_rm_window_summary(
    probabilities: Sequence[float], threshold: float
) -> dict[str, Any]:
    """Build the exact 45-window terminal-reward trace for one trajectory."""
    values = [float(value) for value in probabilities]
    threshold = float(threshold)
    if len(values) != RM_WINDOW_COUNT:
        raise ValueError(
            f"expected {RM_WINDOW_COUNT} RM probabilities, got {len(values)}"
        )
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"RM threshold must be finite and in [0, 1], got {threshold}")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("RM probabilities must be finite and in [0, 1]")

    first_true_window: dict[str, int] | None = None
    windows: list[dict[str, Any]] = []
    for window_index, probability in enumerate(values):
        end = RM_FIRST_END + RM_WINDOW_STRIDE * window_index
        running_top2_mean = None
        if window_index >= 1:
            running_top2 = sorted(values[: window_index + 1], reverse=True)[:2]
            running_top2_mean = sum(running_top2) / 2.0
            if first_true_window is None and running_top2_mean >= threshold:
                first_true_window = {
                    "window_index": window_index,
                    "end": end,
                }
        windows.append(
            {
                "window_index": window_index,
                "end": end,
                "frame_start": end - RM_WINDOW_SIZE + 1,
                "frame_end": end,
                "probability": probability,
                "score_gte_threshold": probability >= threshold,
                "running_top2_mean": running_top2_mean,
            }
        )

    top2_indices = sorted(
        range(RM_WINDOW_COUNT), key=lambda index: (-values[index], index)
    )[:2]
    final_top2_windows = [
        {
            "window_index": index,
            "end": RM_FIRST_END + RM_WINDOW_STRIDE * index,
            "probability": values[index],
        }
        for index in top2_indices
    ]
    final_top2_mean = sum(values[index] for index in top2_indices) / 2.0
    terminal_reward = int(final_top2_mean >= threshold)
    top2_index_set = set(top2_indices)
    for window in windows:
        window["is_final_top2"] = window["window_index"] in top2_index_set

    return {
        "window_size": RM_WINDOW_SIZE,
        "stride": RM_WINDOW_STRIDE,
        "first_end": RM_FIRST_END,
        "threshold": threshold,
        "windows": windows,
        "final_top2_windows": final_top2_windows,
        "final_top2_mean": final_top2_mean,
        "terminal_reward": terminal_reward,
        "first_true_window": first_true_window,
    }


def write_trajectory_artifacts(
    output_root: str | Path,
    *,
    cycle: int,
    x0_front: np.ndarray,
    x0_wrist: np.ndarray,
    front_frames: np.ndarray,
    wrist_frames: np.ndarray,
    actions: np.ndarray,
    task_id: int,
    init_state_id: int,
    fifo_entry: Mapping[str, int],
    fifo_ordinal: int,
    env_rank: int,
    rollout_epoch: int,
    replica: int,
    policy_version: int | str,
    probabilities: Sequence[float],
    threshold: float,
) -> dict[str, Any]:
    """Write one no-clobber trajectory directory and return its manifest entry."""
    cycle = _require_nonnegative_int("cycle", cycle)
    task_id = _require_int_in_range("task_id", task_id, 0, 9)
    init_state_id = _require_int_in_range("init_state_id", init_state_id, 0, 49)
    replica = _require_int_in_range("replica", replica, 0, REPLICAS_PER_STATE - 1)
    policy_version = _normalize_policy_version(policy_version)
    normalized_fifo_entry = _normalize_fifo_entry(
        fifo_entry, task_id=task_id, init_state_id=init_state_id
    )
    fifo_ordinal = _require_int_in_range(
        "fifo_ordinal", fifo_ordinal, 0, STATES_PER_CYCLE - 1
    )
    env_rank = _require_int_in_range("env_rank", env_rank, 0, ACTOR_RANKS - 1)
    rollout_epoch = _require_int_in_range(
        "rollout_epoch", rollout_epoch, 0, ROLLOUT_EPOCHS - 1
    )
    if fifo_ordinal != env_rank * ROLLOUT_EPOCHS + rollout_epoch:
        raise ValueError("fifo_ordinal does not match env_rank/rollout_epoch")

    x0_front = _require_uint8_image("x0_front", x0_front)
    x0_wrist = _require_uint8_image("x0_wrist", x0_wrist)
    front_frames = _require_uint8_video("front_frames", front_frames)
    wrist_frames = _require_uint8_video("wrist_frames", wrist_frames)
    if front_frames.shape[0] != TRAJECTORY_FRAMES:
        raise ValueError(
            f"front_frames must contain x1..x{TRAJECTORY_FRAMES}, "
            f"got {front_frames.shape[0]} frames"
        )
    if wrist_frames.shape[0] != TRAJECTORY_FRAMES:
        raise ValueError(
            f"wrist_frames must contain x1..x{TRAJECTORY_FRAMES}, "
            f"got {wrist_frames.shape[0]} frames"
        )
    if x0_front.shape != front_frames.shape[1:]:
        raise ValueError("x0_front shape must match a front trajectory frame")
    if x0_wrist.shape != wrist_frames.shape[1:]:
        raise ValueError("x0_wrist shape must match a wrist trajectory frame")
    if front_frames.shape[1] != wrist_frames.shape[1]:
        raise ValueError("front and wrist frames must have the same height")
    if front_frames.shape[1] % 2:
        raise ValueError("side-by-side video height must be even for yuv420p")

    actions = np.asarray(actions)
    if actions.shape != (TRAJECTORY_FRAMES, 7) or actions.dtype != np.float32:
        raise ValueError("actions must be a 240x7 float32 array")
    if not np.isfinite(actions).all():
        raise ValueError("actions must contain only finite values")

    rm_summary = build_rm_window_summary(probabilities, threshold)
    identity = {
        "cycle": cycle,
        "task_id": task_id,
        "init_state_id": init_state_id,
        "fifo_entry": normalized_fifo_entry,
        "fifo_ordinal": fifo_ordinal,
        "env_rank": env_rank,
        "rollout_epoch": rollout_epoch,
        "replica": replica,
        "policy_version": policy_version,
    }
    trajectory_id = _trajectory_id(identity)
    cycle_dir = _cycle_dir(output_root, cycle)
    trajectories_dir = cycle_dir / "trajectories"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    final_dir = trajectories_dir / trajectory_id
    if final_dir.exists():
        raise FileExistsError(f"trajectory artifact already exists: {final_dir}")

    staging_dir = Path(tempfile.mkdtemp(prefix=".tmp-", dir=trajectories_dir))
    try:
        x0_composite = np.concatenate((x0_front, x0_wrist), axis=1)
        _write_png(staging_dir / "x0.png", x0_composite)
        np.save(staging_dir / "actions.npy", actions, allow_pickle=False)
        _write_rm_json(staging_dir / "rm_windows.json", identity, rm_summary)
        _write_rm_csv(staging_dir / "rm_windows.csv", rm_summary)
        _write_video(
            staging_dir / "trajectory.mp4",
            front_frames,
            wrist_frames,
            identity,
            rm_summary,
        )

        files = _expected_files(trajectory_id)
        metadata = {
            "format": "dreamdojo_smoke_trajectory",
            "format_version": 1,
            "trajectory_id": trajectory_id,
            **identity,
            "front_shape": list(front_frames.shape),
            "wrist_shape": list(wrist_frames.shape),
            "x0_front_shape": list(x0_front.shape),
            "x0_wrist_shape": list(x0_wrist.shape),
            "x0_composite_shape": list(x0_composite.shape),
            "actions_shape": list(actions.shape),
            "actions_dtype": str(actions.dtype),
            "video_fps": VIDEO_FPS,
            "video_frame_count": TRAJECTORY_FRAMES,
            "rm_window_count": RM_WINDOW_COUNT,
            "threshold": rm_summary["threshold"],
            "final_top2_windows": rm_summary["final_top2_windows"],
            "final_top2_mean": rm_summary["final_top2_mean"],
            "terminal_reward": rm_summary["terminal_reward"],
            "first_true_window": rm_summary["first_true_window"],
            "files": files,
        }
        _write_json(staging_dir / "metadata.json", metadata)
        entry = {
            "trajectory_id": trajectory_id,
            **identity,
            "terminal_reward": rm_summary["terminal_reward"],
            "first_true_window": rm_summary["first_true_window"],
            "video_frame_count": TRAJECTORY_FRAMES,
            "rm_window_count": RM_WINDOW_COUNT,
            "files": files,
        }
        _write_json(staging_dir / "artifact.json", entry)
        staging_dir.rename(final_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return entry


def finalize_cycle_artifacts(output_root: str | Path, *, cycle: int) -> dict[str, Any]:
    """Validate exactly 512 artifacts, then write manifest.json and index.html."""
    cycle = _require_nonnegative_int("cycle", cycle)
    cycle_dir = _cycle_dir(output_root, cycle)
    entries = _load_artifact_entries(cycle_dir)
    _validate_cycle_entries(entries, cycle)
    for entry in entries:
        _validate_trajectory_artifacts(cycle_dir, entry)

    entries = sorted(entries, key=_entry_sort_key)
    policy_version = entries[0]["policy_version"]
    manifest = {
        "format": "dreamdojo_smoke_cycle",
        "format_version": 1,
        "cycle": cycle,
        "trajectory_count": len(entries),
        "unique_state_count": STATES_PER_CYCLE,
        "replicas_per_state": REPLICAS_PER_STATE,
        "actor_rank_count": ACTOR_RANKS,
        "rollout_epoch_count": ROLLOUT_EPOCHS,
        "video_frame_count_per_trajectory": TRAJECTORY_FRAMES,
        "rm_window_count_per_trajectory": RM_WINDOW_COUNT,
        "policy_version": policy_version,
        "entries": entries,
    }
    _atomic_write_json(cycle_dir / "manifest.json", manifest)
    _atomic_write_text(cycle_dir / "index.html", _render_index_html(manifest))
    return manifest


def validate_cycle_artifacts(output_root: str | Path, *, cycle: int) -> dict[str, Any]:
    """Revalidate a finalized cycle and return its manifest."""
    cycle = _require_nonnegative_int("cycle", cycle)
    cycle_dir = _cycle_dir(output_root, cycle)
    manifest_path = cycle_dir / "manifest.json"
    index_path = cycle_dir / "index.html"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing cycle manifest: {manifest_path}")
    if not index_path.is_file():
        raise FileNotFoundError(f"missing cycle gallery: {index_path}")
    manifest = _read_json(manifest_path)
    if manifest.get("format") != "dreamdojo_smoke_cycle":
        raise ValueError("invalid DreamDojo smoke manifest format")
    if manifest.get("format_version") != 1 or manifest.get("cycle") != cycle:
        raise ValueError("DreamDojo smoke manifest version or cycle mismatch")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("DreamDojo smoke manifest entries must be a list")
    _validate_cycle_entries(entries, cycle)
    if manifest.get("trajectory_count") != TRAJECTORIES_PER_CYCLE:
        raise ValueError("DreamDojo smoke manifest trajectory_count is not 512")
    expected_manifest_fields = {
        "unique_state_count": STATES_PER_CYCLE,
        "replicas_per_state": REPLICAS_PER_STATE,
        "actor_rank_count": ACTOR_RANKS,
        "rollout_epoch_count": ROLLOUT_EPOCHS,
        "video_frame_count_per_trajectory": TRAJECTORY_FRAMES,
        "rm_window_count_per_trajectory": RM_WINDOW_COUNT,
        "policy_version": entries[0]["policy_version"],
    }
    for field, expected in expected_manifest_fields.items():
        if manifest.get(field) != expected:
            raise ValueError(f"DreamDojo smoke manifest {field} is inconsistent")
    artifact_entries = sorted(_load_artifact_entries(cycle_dir), key=_entry_sort_key)
    if sorted(entries, key=_entry_sort_key) != artifact_entries:
        raise ValueError("manifest entries do not exactly match trajectory artifacts")
    for entry in entries:
        _validate_trajectory_artifacts(cycle_dir, entry)
    return manifest


def validate_resume_fifo_manifest_binding(
    queue_sidecar_path: str | Path,
    cycle_manifest_path: str | Path,
) -> dict[str, int]:
    """Bind one resumed cycle manifest to the checkpointed FIFO next batch."""
    sidecar_path = Path(queue_sidecar_path)
    manifest_path = Path(cycle_manifest_path)
    sidecar = _read_json(sidecar_path)
    if set(sidecar) != {"global_step", "queue"}:
        raise ValueError("init-state queue checkpoint sidecar is malformed")
    global_step = _require_nonnegative_int(
        "queue checkpoint global_step", sidecar["global_step"]
    )
    queue_state = sidecar["queue"]
    if not isinstance(queue_state, dict):
        raise ValueError("init-state queue checkpoint state must be an object")
    if queue_state.get("num_tasks") != 10 or queue_state.get("states_per_task") != 50:
        raise ValueError("resume FIFO proof requires the 10-task x 50-state dataset")

    queue = SeededInitStateDatasetQueue(
        num_tasks=queue_state["num_tasks"],
        states_per_task=queue_state["states_per_task"],
        seed=queue_state.get("seed"),
        active_task_ids=queue_state.get("active_task_ids"),
    )
    queue.load_state_dict(queue_state)
    if queue.dataset_size < STATES_PER_CYCLE:
        raise ValueError(
            "resume FIFO proof requires at least 64 active reset states"
        )
    expected_entries = queue.take_unique(STATES_PER_CYCLE)

    manifest = _read_json(manifest_path)
    if manifest.get("format") != "dreamdojo_smoke_cycle":
        raise ValueError("invalid DreamDojo smoke manifest format")
    if manifest.get("format_version") != 1:
        raise ValueError("invalid DreamDojo smoke manifest version")
    if manifest.get("cycle") != global_step:
        raise ValueError("resumed manifest cycle does not match checkpoint global_step")
    if manifest.get("policy_version") != global_step:
        raise ValueError("resumed manifest policy_version does not match checkpoint")
    expected_manifest_fields = {
        "trajectory_count": TRAJECTORIES_PER_CYCLE,
        "unique_state_count": STATES_PER_CYCLE,
        "replicas_per_state": REPLICAS_PER_STATE,
        "actor_rank_count": ACTOR_RANKS,
        "rollout_epoch_count": ROLLOUT_EPOCHS,
        "video_frame_count_per_trajectory": TRAJECTORY_FRAMES,
        "rm_window_count_per_trajectory": RM_WINDOW_COUNT,
    }
    for field, expected in expected_manifest_fields.items():
        if manifest.get(field) != expected:
            raise ValueError(f"resumed manifest {field} is inconsistent")
    entries = manifest.get("entries")
    if not isinstance(entries, list):
        raise ValueError("DreamDojo smoke manifest entries must be a list")
    _validate_cycle_entries(entries, global_step)
    if entries != sorted(entries, key=_entry_sort_key):
        raise ValueError("resumed manifest entries are not in canonical FIFO order")

    for state_index, expected in enumerate(expected_entries):
        state_entries = entries[
            state_index * REPLICAS_PER_STATE : (state_index + 1) * REPLICAS_PER_STATE
        ]
        expected_fifo_entry = {
            "task_id": expected.task_id,
            "init_state_id": expected.init_state_id,
            "shuffle_round": expected.shuffle_round,
        }
        expected_env_rank = state_index // ROLLOUT_EPOCHS
        expected_rollout_epoch = state_index % ROLLOUT_EPOCHS
        if [int(entry["replica"]) for entry in state_entries] != list(
            range(REPLICAS_PER_STATE)
        ):
            raise ValueError(
                f"resumed FIFO state {state_index} does not have replicas 0..7"
            )
        for entry in state_entries:
            if (
                entry["fifo_ordinal"] != state_index
                or entry["env_rank"] != expected_env_rank
                or entry["rollout_epoch"] != expected_rollout_epoch
                or entry["task_id"] != expected.task_id
                or entry["init_state_id"] != expected.init_state_id
                or entry["fifo_entry"] != expected_fifo_entry
            ):
                raise ValueError(
                    f"resumed FIFO state {state_index} identity or order does not match"
                )

    return {
        "checkpoint_global_step": global_step,
        "manifest_cycle": global_step,
        "matched_states": len(expected_entries),
        "matched_trajectories": len(entries),
    }


def _normalize_policy_version(policy_version: int | str) -> int | str:
    if isinstance(policy_version, np.integer):
        policy_version = int(policy_version)
    if isinstance(policy_version, bool) or not isinstance(policy_version, (int, str)):
        raise TypeError("policy_version must be an integer or string")
    if isinstance(policy_version, int) and policy_version < 0:
        raise ValueError("policy_version must be nonnegative")
    if isinstance(policy_version, str) and not policy_version.strip():
        raise ValueError("policy_version must not be empty")
    return policy_version


def _normalize_fifo_entry(
    fifo_entry: Mapping[str, int], *, task_id: int, init_state_id: int
) -> dict[str, int]:
    required = {"task_id", "init_state_id", "shuffle_round"}
    if set(fifo_entry) != required:
        raise ValueError(f"fifo_entry must contain exactly {sorted(required)}")
    normalized = {
        "task_id": _require_int_in_range("fifo task_id", fifo_entry["task_id"], 0, 9),
        "init_state_id": _require_int_in_range(
            "fifo init_state_id", fifo_entry["init_state_id"], 0, 49
        ),
        "shuffle_round": _require_nonnegative_int(
            "fifo shuffle_round", fifo_entry["shuffle_round"]
        ),
    }
    if normalized["shuffle_round"] < 1:
        raise ValueError("fifo shuffle_round must be positive")
    if normalized["task_id"] != task_id or normalized["init_state_id"] != init_state_id:
        raise ValueError("task/init identity does not match fifo_entry")
    return normalized


def _require_nonnegative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    normalized = int(value)
    if normalized < 0:
        raise ValueError(f"{name} must be nonnegative")
    return normalized


def _require_int_in_range(name: str, value: Any, low: int, high: int) -> int:
    normalized = _require_nonnegative_int(name, value)
    if not low <= normalized <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {normalized}")
    return normalized


def _require_uint8_image(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"{name} must be an HxWx3 uint8 array")
    return array


def _require_uint8_video(name: str, value: np.ndarray) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.uint8 or array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"{name} must be a TxHxWx3 uint8 array")
    return array


def _cycle_dir(output_root: str | Path, cycle: int) -> Path:
    return Path(output_root) / f"cycle_{cycle:06d}"


def _trajectory_id(identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(encoded).hexdigest()[:12]
    fifo_entry = identity["fifo_entry"]
    return (
        f"task-{identity['task_id']:02d}_init-{identity['init_state_id']:02d}_"
        f"fifo-{identity['fifo_ordinal']:02d}_rank-{identity['env_rank']:02d}_"
        f"epoch-{identity['rollout_epoch']}_round-{fifo_entry['shuffle_round']:06d}_"
        f"replica-{identity['replica']}_"
        f"{digest}"
    )


def _expected_files(trajectory_id: str) -> dict[str, str]:
    relative_dir = Path("trajectories") / trajectory_id
    return {
        "video": (relative_dir / "trajectory.mp4").as_posix(),
        "x0": (relative_dir / "x0.png").as_posix(),
        "actions": (relative_dir / "actions.npy").as_posix(),
        "metadata": (relative_dir / "metadata.json").as_posix(),
        "rm_json": (relative_dir / "rm_windows.json").as_posix(),
        "rm_csv": (relative_dir / "rm_windows.csv").as_posix(),
        "artifact": (relative_dir / "artifact.json").as_posix(),
    }


def _write_png(path: Path, image: np.ndarray) -> None:
    try:
        import imageio.v3 as iio
    except ImportError as exc:
        raise ImportError("imageio is required for DreamDojo smoke artifacts") from exc
    iio.imwrite(path, image, extension=".png")


def _write_video(
    path: Path,
    front_frames: np.ndarray,
    wrist_frames: np.ndarray,
    identity: Mapping[str, Any],
    rm_summary: Mapping[str, Any],
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for DreamDojo smoke MP4 output")
    height = int(front_frames.shape[1])
    width = int(front_frames.shape[2] + wrist_frames.shape[2])
    process = subprocess.Popen(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(VIDEO_FPS),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if process.stdin is None or process.stderr is None:
        process.kill()
        raise RuntimeError("failed to open ffmpeg pipes")
    try:
        for offset in range(TRAJECTORY_FRAMES):
            composite = np.concatenate(
                (front_frames[offset], wrist_frames[offset]), axis=1
            )
            process.stdin.write(
                _overlay_timeline(composite, offset + 1, identity, rm_summary).tobytes()
            )
        process.stdin.close()
        stderr = process.stderr.read()
        returncode = process.wait()
        if returncode:
            raise RuntimeError(
                f"ffmpeg exited with status {returncode}: "
                f"{stderr.decode(errors='replace').strip()}"
            )
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def _overlay_timeline(
    frame: np.ndarray,
    frame_number: int,
    identity: Mapping[str, Any],
    rm_summary: Mapping[str, Any],
) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise ImportError("Pillow is required for smoke video overlays") from exc

    image = Image.fromarray(frame.copy())
    draw = ImageDraw.Draw(image)
    width, height = image.size
    latest_index = None
    if frame_number >= RM_FIRST_END:
        latest_index = min(
            RM_WINDOW_COUNT - 1, (frame_number - RM_FIRST_END) // RM_WINDOW_STRIDE
        )
    first_true = rm_summary["first_true_window"]
    first_true_label = "null" if first_true is None else f"x{first_true['end']}"
    if latest_index is None:
        score_label = "RM pending"
    else:
        window = rm_summary["windows"][latest_index]
        running = window["running_top2_mean"]
        running_label = "n/a" if running is None else f"{running:.3f}"
        score_label = (
            f"w{latest_index:02d} p={window['probability']:.3f} "
            f"run-top2={running_label}"
        )

    overlay_height = min(height, 25)
    draw.rectangle((0, 0, width - 1, overlay_height - 1), fill=(0, 0, 0))
    draw.text(
        (2, 1),
        (
            f"x{frame_number:03d}/x240  task={identity['task_id']} "
            f"init={identity['init_state_id']} rep={identity['replica']}"
        ),
        fill=(255, 255, 255),
    )
    draw.text(
        (2, 12),
        (
            f"{score_label} th={rm_summary['threshold']:.3f} "
            f"reward={rm_summary['terminal_reward']} first={first_true_label}"
        ),
        fill=(255, 255, 255),
    )

    timeline_y = max(0, height - 4)
    draw.line((0, timeline_y, width - 1, timeline_y), fill=(160, 160, 160), width=1)
    for window in rm_summary["windows"]:
        x = _timeline_x(window["end"], width)
        color = (0, 190, 0) if window["score_gte_threshold"] else (190, 45, 45)
        draw.point((x, timeline_y), fill=color)
    for top_window in rm_summary["final_top2_windows"]:
        x = _timeline_x(top_window["end"], width)
        draw.line((x, max(0, timeline_y - 3), x, timeline_y), fill=(0, 255, 255))
    if first_true is not None:
        x = _timeline_x(first_true["end"], width)
        draw.line((x, max(0, timeline_y - 2), x, timeline_y), fill=(255, 255, 0))
    cursor_x = _timeline_x(frame_number, width)
    draw.line(
        (cursor_x, max(0, timeline_y - 3), cursor_x, timeline_y),
        fill=(255, 255, 255),
    )
    return np.asarray(image)


def _timeline_x(frame_number: int, width: int) -> int:
    return round((frame_number - 1) * (width - 1) / (TRAJECTORY_FRAMES - 1))


def _write_rm_json(
    path: Path, identity: Mapping[str, Any], summary: Mapping[str, Any]
) -> None:
    _write_json(
        path,
        {
            "format": "dreamdojo_rm_window_trace",
            "format_version": 1,
            "identity": dict(identity),
            **summary,
        },
    )


def _write_rm_csv(path: Path, summary: Mapping[str, Any]) -> None:
    first_true = summary["first_true_window"]
    top2_json = json.dumps(summary["final_top2_windows"], separators=(",", ":"))
    fieldnames = [
        "window_index",
        "end",
        "frame_start",
        "frame_end",
        "probability",
        "threshold",
        "score_gte_threshold",
        "running_top2_mean",
        "is_final_top2",
        "final_top2_windows",
        "final_top2_mean",
        "terminal_reward",
        "first_true_window_index",
        "first_true_window_end",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for window in summary["windows"]:
            writer.writerow(
                {
                    **window,
                    "threshold": summary["threshold"],
                    "running_top2_mean": (
                        ""
                        if window["running_top2_mean"] is None
                        else window["running_top2_mean"]
                    ),
                    "final_top2_windows": top2_json,
                    "final_top2_mean": summary["final_top2_mean"],
                    "terminal_reward": summary["terminal_reward"],
                    "first_true_window_index": (
                        "" if first_true is None else first_true["window_index"]
                    ),
                    "first_true_window_end": (
                        "" if first_true is None else first_true["end"]
                    ),
                }
            )


def _load_artifact_entries(cycle_dir: Path) -> list[dict[str, Any]]:
    trajectories_dir = cycle_dir / "trajectories"
    if not trajectories_dir.is_dir():
        return []
    entries = []
    for trajectory_dir in sorted(trajectories_dir.iterdir()):
        if not trajectory_dir.is_dir():
            raise ValueError(f"unexpected file in trajectory root: {trajectory_dir}")
        artifact_path = trajectory_dir / "artifact.json"
        if not artifact_path.is_file():
            raise ValueError(f"incomplete trajectory directory: {trajectory_dir}")
        entry = _read_json(artifact_path)
        if entry.get("trajectory_id") != trajectory_dir.name:
            raise ValueError(
                "trajectory directory name does not match artifact identity"
            )
        entries.append(entry)
    return entries


def _validate_cycle_entries(entries: Sequence[Mapping[str, Any]], cycle: int) -> None:
    if len(entries) != TRAJECTORIES_PER_CYCLE:
        raise ValueError(
            f"cycle must contain exactly {TRAJECTORIES_PER_CYCLE} trajectories, "
            f"got {len(entries)}"
        )
    trajectory_ids: set[str] = set()
    identities: set[str] = set()
    state_replicas: dict[tuple[int, int], set[int]] = defaultdict(set)
    state_rounds: dict[tuple[int, int], set[int]] = defaultdict(set)
    ordinal_states: dict[int, set[tuple[int, int, int, int, int]]] = defaultdict(set)
    policy_versions: set[str] = set()

    for entry in entries:
        entry_cycle = _require_nonnegative_int("entry cycle", entry.get("cycle"))
        if entry_cycle != cycle:
            raise ValueError("trajectory cycle does not match cycle manifest")
        task_id = _require_int_in_range("entry task_id", entry.get("task_id"), 0, 9)
        init_state_id = _require_int_in_range(
            "entry init_state_id", entry.get("init_state_id"), 0, 49
        )
        replica = _require_int_in_range(
            "entry replica", entry.get("replica"), 0, REPLICAS_PER_STATE - 1
        )
        policy_version = _normalize_policy_version(entry.get("policy_version"))
        fifo_entry = _normalize_fifo_entry(
            entry.get("fifo_entry", {}),
            task_id=task_id,
            init_state_id=init_state_id,
        )
        fifo_ordinal = _require_int_in_range(
            "entry fifo_ordinal", entry.get("fifo_ordinal"), 0, STATES_PER_CYCLE - 1
        )
        env_rank = _require_int_in_range(
            "entry env_rank", entry.get("env_rank"), 0, ACTOR_RANKS - 1
        )
        rollout_epoch = _require_int_in_range(
            "entry rollout_epoch",
            entry.get("rollout_epoch"),
            0,
            ROLLOUT_EPOCHS - 1,
        )
        if fifo_ordinal != env_rank * ROLLOUT_EPOCHS + rollout_epoch:
            raise ValueError("entry FIFO ordinal does not match rank/epoch")
        identity = {
            "cycle": entry_cycle,
            "task_id": task_id,
            "init_state_id": init_state_id,
            "fifo_entry": fifo_entry,
            "fifo_ordinal": fifo_ordinal,
            "env_rank": env_rank,
            "rollout_epoch": rollout_epoch,
            "replica": replica,
            "policy_version": policy_version,
        }
        trajectory_id = entry.get("trajectory_id")
        if trajectory_id != _trajectory_id(identity):
            raise ValueError("trajectory_id does not match trajectory identity")
        identity_json = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        if trajectory_id in trajectory_ids or identity_json in identities:
            raise ValueError("duplicate trajectory identity")
        trajectory_ids.add(trajectory_id)
        identities.add(identity_json)
        state = (task_id, init_state_id)
        state_replicas[state].add(replica)
        state_rounds[state].add(fifo_entry["shuffle_round"])
        ordinal_states[fifo_ordinal].add(
            (
                task_id,
                init_state_id,
                fifo_entry["shuffle_round"],
                env_rank,
                rollout_epoch,
            )
        )
        policy_versions.add(
            json.dumps(policy_version, sort_keys=True, separators=(",", ":"))
        )
        if entry.get("video_frame_count") != TRAJECTORY_FRAMES:
            raise ValueError("trajectory does not claim exactly 240 video frames")
        if entry.get("rm_window_count") != RM_WINDOW_COUNT:
            raise ValueError("trajectory does not claim exactly 45 RM windows")
        if entry.get("terminal_reward") not in (0, 1):
            raise ValueError("terminal_reward must be 0 or 1")

    if len(policy_versions) != 1:
        raise ValueError("all trajectories in one cycle must share one policy_version")
    if len(state_replicas) != STATES_PER_CYCLE:
        raise ValueError(
            f"cycle must contain {STATES_PER_CYCLE} unique states, "
            f"got {len(state_replicas)}"
        )
    expected_replicas = set(range(REPLICAS_PER_STATE))
    if set(ordinal_states) != set(range(STATES_PER_CYCLE)):
        raise ValueError("cycle does not contain FIFO ordinals 0..63 exactly")
    if any(len(states) != 1 for states in ordinal_states.values()):
        raise ValueError("one FIFO ordinal maps to more than one state identity")
    for state, replicas in state_replicas.items():
        if replicas != expected_replicas:
            raise ValueError(
                f"state {state} does not contain replicas 0..7 exactly once"
            )
        if len(state_rounds[state]) != 1:
            raise ValueError(f"state {state} maps to more than one FIFO shuffle round")


def _validate_trajectory_artifacts(cycle_dir: Path, entry: Mapping[str, Any]) -> None:
    files = entry.get("files")
    required_files = {
        "video",
        "x0",
        "actions",
        "metadata",
        "rm_json",
        "rm_csv",
        "artifact",
    }
    if not isinstance(files, Mapping) or set(files) != required_files:
        raise ValueError("trajectory files do not match the artifact contract")
    if files != _expected_files(entry["trajectory_id"]):
        raise ValueError("trajectory files do not match the identity-bound paths")
    resolved = {
        name: _resolve_cycle_file(cycle_dir, value) for name, value in files.items()
    }
    for name, path in resolved.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing trajectory {name}: {path}")

    stored_entry = _read_json(resolved["artifact"])
    if stored_entry != entry:
        raise ValueError("manifest entry does not match artifact.json")
    metadata = _read_json(resolved["metadata"])
    identity_keys = [
        "trajectory_id",
        "cycle",
        "task_id",
        "init_state_id",
        "fifo_entry",
        "fifo_ordinal",
        "env_rank",
        "rollout_epoch",
        "replica",
        "policy_version",
        "terminal_reward",
        "first_true_window",
        "files",
    ]
    if any(metadata.get(key) != entry.get(key) for key in identity_keys):
        raise ValueError("metadata identity does not match manifest entry")
    if metadata.get("video_frame_count") != TRAJECTORY_FRAMES:
        raise ValueError("metadata does not record exactly 240 video frames")
    if metadata.get("rm_window_count") != RM_WINDOW_COUNT:
        raise ValueError("metadata does not record exactly 45 RM windows")

    frame_count, fps, video_size = _probe_video(resolved["video"])
    if frame_count != TRAJECTORY_FRAMES:
        raise ValueError(f"video has {frame_count} frames instead of 240")
    if not math.isclose(fps, VIDEO_FPS, abs_tol=0.01):
        raise ValueError(f"video fps is {fps} instead of 20")
    composite_shape = metadata.get("x0_composite_shape")
    if not isinstance(composite_shape, list) or len(composite_shape) != 3:
        raise ValueError("metadata is missing x0 composite shape")
    if video_size != (composite_shape[1], composite_shape[0]):
        raise ValueError("video size does not match front+wrist x0 composite")

    x0 = _read_png(resolved["x0"])
    if list(x0.shape) != composite_shape or x0.dtype != np.uint8:
        raise ValueError("x0 PNG does not match metadata")
    actions = np.load(resolved["actions"], allow_pickle=False)
    if actions.shape != (TRAJECTORY_FRAMES, 7) or actions.dtype != np.float32:
        raise ValueError("actions.npy is not exactly 240x7 float32")
    if list(actions.shape) != metadata.get("actions_shape"):
        raise ValueError("actions.npy shape does not match metadata")
    if str(actions.dtype) != metadata.get("actions_dtype"):
        raise ValueError("actions.npy dtype does not match metadata")

    rm_trace = _read_json(resolved["rm_json"])
    expected_identity = {
        key: entry[key]
        for key in (
            "cycle",
            "task_id",
            "init_state_id",
            "fifo_entry",
            "fifo_ordinal",
            "env_rank",
            "rollout_epoch",
            "replica",
            "policy_version",
        )
    }
    if rm_trace.get("identity") != expected_identity:
        raise ValueError("RM JSON identity does not match trajectory identity")
    windows = rm_trace.get("windows")
    if not isinstance(windows, list) or len(windows) != RM_WINDOW_COUNT:
        raise ValueError("RM JSON must contain exactly 45 windows")
    rebuilt = build_rm_window_summary(
        [window.get("probability") for window in windows], rm_trace.get("threshold")
    )
    for key, value in rebuilt.items():
        if rm_trace.get(key) != value:
            raise ValueError(f"RM JSON field {key!r} is inconsistent")
    if rm_trace["terminal_reward"] != entry["terminal_reward"]:
        raise ValueError("RM terminal reward does not match manifest entry")
    if rm_trace["first_true_window"] != entry["first_true_window"]:
        raise ValueError("RM first_true_window does not match manifest entry")
    metadata_rm_fields = (
        "threshold",
        "final_top2_windows",
        "final_top2_mean",
        "terminal_reward",
        "first_true_window",
    )
    if any(metadata.get(key) != rebuilt[key] for key in metadata_rm_fields):
        raise ValueError("metadata RM summary does not match RM JSON")
    _validate_rm_csv(resolved["rm_csv"], rebuilt)


def _validate_rm_csv(path: Path, summary: Mapping[str, Any]) -> None:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != RM_WINDOW_COUNT:
        raise ValueError("RM CSV must contain exactly 45 rows")
    first_true = summary["first_true_window"]
    for expected, row in zip(summary["windows"], rows):
        if int(row["window_index"]) != expected["window_index"]:
            raise ValueError("RM CSV window_index is inconsistent")
        if int(row["end"]) != expected["end"]:
            raise ValueError("RM CSV end is inconsistent")
        if int(row["frame_start"]) != expected["frame_start"]:
            raise ValueError("RM CSV frame_start is inconsistent")
        if int(row["frame_end"]) != expected["frame_end"]:
            raise ValueError("RM CSV frame_end is inconsistent")
        if not math.isclose(float(row["probability"]), expected["probability"]):
            raise ValueError("RM CSV probability is inconsistent")
        if not math.isclose(float(row["threshold"]), summary["threshold"]):
            raise ValueError("RM CSV threshold is inconsistent")
        running = expected["running_top2_mean"]
        if running is None and row["running_top2_mean"]:
            raise ValueError("RM CSV first running_top2_mean must be empty")
        if running is not None and not math.isclose(
            float(row["running_top2_mean"]), running
        ):
            raise ValueError("RM CSV running_top2_mean is inconsistent")
        if (
            _parse_csv_bool(row["score_gte_threshold"])
            != expected["score_gte_threshold"]
        ):
            raise ValueError("RM CSV score threshold flag is inconsistent")
        if _parse_csv_bool(row["is_final_top2"]) != expected["is_final_top2"]:
            raise ValueError("RM CSV final top-2 flag is inconsistent")
        if int(row["terminal_reward"]) != summary["terminal_reward"]:
            raise ValueError("RM CSV terminal_reward is inconsistent")
        if json.loads(row["final_top2_windows"]) != summary["final_top2_windows"]:
            raise ValueError("RM CSV final_top2_windows is inconsistent")
        if not math.isclose(float(row["final_top2_mean"]), summary["final_top2_mean"]):
            raise ValueError("RM CSV final_top2_mean is inconsistent")
        expected_first_index = (
            "" if first_true is None else str(first_true["window_index"])
        )
        expected_first_end = "" if first_true is None else str(first_true["end"])
        if row["first_true_window_index"] != expected_first_index:
            raise ValueError("RM CSV first_true_window_index is inconsistent")
        if row["first_true_window_end"] != expected_first_end:
            raise ValueError("RM CSV first_true_window_end is inconsistent")


def _parse_csv_bool(value: str) -> bool:
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError(f"invalid CSV boolean: {value!r}")


def _resolve_cycle_file(cycle_dir: Path, relative_path: Any) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError("artifact file path must be a non-empty string")
    path = Path(relative_path)
    if path.is_absolute():
        raise ValueError("artifact file paths must be relative")
    resolved_cycle = cycle_dir.resolve()
    resolved = (cycle_dir / path).resolve()
    if resolved != resolved_cycle and resolved_cycle not in resolved.parents:
        raise ValueError("artifact file path escapes the cycle directory")
    return resolved


def _probe_video(path: Path) -> tuple[int, float, tuple[int, int]]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required to validate DreamDojo smoke MP4")
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"ffprobe could not read {path}: {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"expected one video stream in {path}")
    stream = streams[0]
    count_value = stream.get("nb_read_frames", stream.get("nb_frames"))
    if count_value in (None, "N/A"):
        raise ValueError(f"ffprobe did not return an exact frame count for {path}")
    numerator, denominator = stream["avg_frame_rate"].split("/", maxsplit=1)
    fps = int(numerator) / int(denominator)
    return (
        int(count_value),
        fps,
        (int(stream["width"]), int(stream["height"])),
    )


def _read_png(path: Path) -> np.ndarray:
    try:
        import imageio.v3 as iio
    except ImportError as exc:
        raise ImportError("imageio is required to validate smoke PNG") from exc
    return np.asarray(iio.imread(path))


def _entry_sort_key(entry: Mapping[str, Any]) -> tuple[int, int]:
    return int(entry["fifo_ordinal"]), int(entry["replica"])


def _render_index_html(manifest: Mapping[str, Any]) -> str:
    entries_json = json.dumps(
        manifest["entries"], sort_keys=True, separators=(",", ":")
    ).replace("<", "\\u003c")
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DreamDojo smoke cycle {manifest["cycle"]}</title>
  <style>
    body {{ font-family: sans-serif; margin: 1rem; background: #111; color: #eee; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: .75rem; margin-bottom: 1rem; }}
    label {{ display: flex; flex-direction: column; gap: .2rem; }}
    input, select {{ padding: .35rem; }}
    #results {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 1rem; }}
    article {{ border: 1px solid #555; padding: .6rem; background: #1b1b1b; }}
    video {{ width: 100%; }}
    .links {{ display: flex; flex-wrap: wrap; gap: .6rem; font-size: .85rem; }}
  </style>
</head>
<body>
  <h1>DreamDojo smoke cycle {manifest["cycle"]}</h1>
  <p id="count"></p>
  <div class="filters">
    <label>Task <input id="task" type="number" min="0" max="9"></label>
    <label>Init state <input id="init" type="number" min="0" max="49"></label>
    <label>Reward
      <select id="reward"><option value="">any</option><option>1</option><option>0</option></select>
    </label>
    <label>First-true window <input id="first" placeholder="e.g. w1, 68, or null"></label>
  </div>
  <main id="results"></main>
  <script>
    const trajectories = {entries_json};
    const controls = ['task', 'init', 'reward', 'first'];
    function matches(entry) {{
      const task = document.querySelector('#task').value;
      const init = document.querySelector('#init').value;
      const reward = document.querySelector('#reward').value;
      const first = document.querySelector('#first').value.trim().toLowerCase();
      const firstValues = entry.first_true_window === null
        ? ['null']
        : [String(entry.first_true_window.window_index), `w${{entry.first_true_window.window_index}}`, String(entry.first_true_window.end)];
      return (!task || Number(task) === entry.task_id)
        && (!init || Number(init) === entry.init_state_id)
        && (!reward || Number(reward) === entry.terminal_reward)
        && (!first || firstValues.includes(first));
    }}
    function render() {{
      const filtered = trajectories.filter(matches);
      document.querySelector('#count').textContent = `${{filtered.length}} / ${{trajectories.length}} trajectories`;
      const results = document.querySelector('#results');
      results.replaceChildren();
      for (const entry of filtered) {{
        const article = document.createElement('article');
        const first = entry.first_true_window === null ? 'null' : `w${{entry.first_true_window.window_index}} / x${{entry.first_true_window.end}}`;
        article.innerHTML = `<h2>task ${{entry.task_id}} · init ${{entry.init_state_id}} · replica ${{entry.replica}}</h2>
          <p>reward=${{entry.terminal_reward}} · first_true=${{first}} · policy=${{entry.policy_version}}</p>
          <video controls preload="metadata" src="${{entry.files.video}}"></video>
          <div class="links"><a href="${{entry.files.x0}}">x0</a><a href="${{entry.files.actions}}">actions</a><a href="${{entry.files.metadata}}">metadata</a><a href="${{entry.files.rm_json}}">RM JSON</a><a href="${{entry.files.rm_csv}}">RM CSV</a></div>`;
        results.appendChild(article);
      }}
    }}
    for (const id of controls) document.querySelector(`#${{id}}`).addEventListener('input', render);
    render();
  </script>
</body>
</html>
"""


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object in {path}")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _atomic_write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
