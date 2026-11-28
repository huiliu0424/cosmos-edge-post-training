"""LeRobot episode and window adapters for the Panda reward model."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

FRONT_VIDEO_KEY = "observation.images.image"
WRIST_VIDEO_KEY = "observation.images.wrist_image"

LEROBOT_V21_EPISODES = 2500
LEROBOT_V21_TASKS = 10
LEROBOT_V21_STATES_PER_TASK = 50
LEROBOT_V21_REPEATS = 5
LEROBOT_V21_EPISODE_LENGTH = 240
LEROBOT_V21_FPS = 20
LEROBOT_V21_POLICY_VERSION = 40
LEROBOT_V21_PAIRED_CAPTURE_SCHEMA_BY_POLICY = {40: 1, 200: 2}


@dataclass(frozen=True)
class EpisodeRecord:
    """One labeled two-view trajectory."""

    episode_index: int
    task_id: int
    init_state_id: int
    is_success: bool
    first_success_frame: int | None
    length: int
    front_path: str
    wrist_path: str
    episode_repeat: int | None = None

    @property
    def replica_id(self) -> int | None:
        """Replica identity used by the fixed same-state 4/1 split."""

        return self.episode_repeat

    @property
    def finish_frame_exclusive(self) -> int:
        """Exclusive end of the outcome clip, with no off-by-one ambiguity."""

        if self.is_success:
            if self.first_success_frame is None:
                raise ValueError(
                    f"successful episode {self.episode_index} has no first_success_frame"
                )
            return self.first_success_frame + 1
        return self.length

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.episode_repeat is None:
            payload.pop("episode_repeat")
        return payload

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> EpisodeRecord:
        return cls(**value)


def _video_path(dataset_root: Path, episode_index: int, video_key: str) -> Path:
    chunk = episode_index // 1000
    return (
        dataset_root
        / "videos"
        / f"chunk-{chunk:03d}"
        / video_key
        / f"episode_{episode_index:06d}.mp4"
    )


def build_lerobot_episode_records(
    dataset_root: str | Path,
    *,
    episode_start: int = 2000,
    episode_end: int = 2500,
    require_files: bool = True,
    require_unique_task_init: bool = True,
) -> list[EpisodeRecord]:
    """Read the DreamDojo manifest and retain the requested episode range."""

    root = Path(dataset_root).resolve()
    manifest_path = root / "meta" / "dreamdojo_manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text().splitlines() if line]
    selected: list[EpisodeRecord] = []
    for row in rows:
        episode_index = int(row["episode_index"])
        if not episode_start <= episode_index < episode_end:
            continue
        front_path = _video_path(root, episode_index, FRONT_VIDEO_KEY)
        wrist_path = _video_path(root, episode_index, WRIST_VIDEO_KEY)
        if require_files:
            for path in (front_path, wrist_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
        first_success = row.get("first_success_frame")
        selected.append(
            EpisodeRecord(
                episode_index=episode_index,
                task_id=int(row["task_id"]),
                init_state_id=int(row["init_state_id"]),
                is_success=bool(row["is_success"]),
                first_success_frame=(
                    int(first_success) if first_success is not None else None
                ),
                length=int(row["length"]),
                front_path=str(front_path),
                wrist_path=str(wrist_path),
            )
        )
    selected.sort(key=lambda record: record.episode_index)
    expected = episode_end - episode_start
    if len(selected) != expected:
        raise ValueError(f"expected {expected} episodes, found {len(selected)}")
    identities = {(row.task_id, row.init_state_id) for row in selected}
    if require_unique_task_init and len(identities) != len(selected):
        raise ValueError("task_id/init_state_id identities are not unique")
    return selected


def _scalar(value: Any) -> Any:
    array = np.asarray(value).reshape(-1)
    if array.size != 1:
        raise ValueError(f"expected scalar-compatible value, got shape {array.shape}")
    return array[0].item()


def _constant_scalar(values: Sequence[Any], *, name: str, episode_index: int) -> Any:
    unique = {_scalar(value) for value in values}
    if len(unique) != 1:
        raise ValueError(f"episode {episode_index}: {name} changes within the episode")
    return next(iter(unique))


def _lerobot_pattern_path(
    root: Path,
    pattern: str,
    *,
    episode_index: int,
    chunks_size: int,
    video_key: str | None = None,
) -> Path:
    fields: dict[str, Any] = {
        "episode_chunk": episode_index // chunks_size,
        "episode_index": episode_index,
    }
    if video_key is not None:
        fields["video_key"] = video_key
    return root / pattern.format(**fields)


def _require_standard_lerobot_v21_info(
    info: dict[str, Any],
    *,
    expected_policy_version: int,
    expected_episodes: int = LEROBOT_V21_EPISODES,
) -> None:
    if expected_policy_version not in LEROBOT_V21_PAIRED_CAPTURE_SCHEMA_BY_POLICY:
        raise ValueError("expected policy version must be 40 or 200")
    expected_capture_schema = LEROBOT_V21_PAIRED_CAPTURE_SCHEMA_BY_POLICY[
        expected_policy_version
    ]
    expected_info = {
        "codebase_version": "v2.1",
        "total_episodes": expected_episodes,
        "total_frames": expected_episodes * LEROBOT_V21_EPISODE_LENGTH,
        "total_tasks": LEROBOT_V21_TASKS,
        "total_videos": expected_episodes * 2,
        "fps": LEROBOT_V21_FPS,
        "video_frame_alignment": "post_action",
        "paired_capture_schema_version": expected_capture_schema,
        "paired_capture_policy_version": expected_policy_version,
    }
    for key, expected in expected_info.items():
        if info.get(key) != expected:
            raise ValueError(
                f"LeRobot {key} must be {expected!r}, got {info.get(key)!r}"
            )


def build_standard_lerobot_v21_episode_records(
    dataset_root: str | Path,
    *,
    require_files: bool = True,
    expected_policy_version: int = LEROBOT_V21_POLICY_VERSION,
    expected_episode_repeats: Sequence[int] = tuple(
        range(LEROBOT_V21_REPEATS)
    ),
    expected_policy_rng_replica_id: int | None = None,
) -> list[EpisodeRecord]:
    """Read a complete LeRobot v2.1 state-by-replica panel.

    The source ``train``/``val`` ranges are intentionally ignored.  They group by
    replica and therefore cannot be used as the reward-model split.
    """

    import pyarrow.parquet as pq

    root = Path(dataset_root).resolve()
    repeats = tuple(expected_episode_repeats)
    if (
        not repeats
        or any(type(value) is not int or value < 0 for value in repeats)
        or repeats != tuple(sorted(set(repeats)))
    ):
        raise ValueError(
            "expected_episode_repeats must be sorted unique non-negative integers"
        )
    if (
        expected_policy_rng_replica_id is not None
        and (
            type(expected_policy_rng_replica_id) is not int
            or expected_policy_rng_replica_id < 0
        )
    ):
        raise ValueError(
            "expected_policy_rng_replica_id must be a non-negative integer"
        )
    expected_episodes = (
        LEROBOT_V21_TASKS
        * LEROBOT_V21_STATES_PER_TASK
        * len(repeats)
    )
    info = json.loads((root / "meta" / "info.json").read_text())
    _require_standard_lerobot_v21_info(
        info,
        expected_policy_version=expected_policy_version,
        expected_episodes=expected_episodes,
    )
    paired_capture_schema_version = LEROBOT_V21_PAIRED_CAPTURE_SCHEMA_BY_POLICY[
        expected_policy_version
    ]
    initializer_selection_sha256 = info.get("rollout_initializer_selection_sha256")
    if paired_capture_schema_version == 2 and (
        not isinstance(initializer_selection_sha256, str)
        or len(initializer_selection_sha256) != 64
        or any(
            character not in "0123456789abcdef"
            for character in initializer_selection_sha256
        )
    ):
        raise ValueError(
            "LeRobot rollout_initializer_selection_sha256 must be a lowercase "
            "SHA-256 digest for paired-capture schema 2"
        )

    chunks_size = int(info.get("chunks_size", 0))
    if chunks_size <= 0:
        raise ValueError("LeRobot chunks_size must be a positive integer")
    data_pattern = info.get("data_path")
    video_pattern = info.get("video_path")
    paired_capture_pattern = info.get("paired_capture_path")
    if (
        not isinstance(data_pattern, str)
        or not isinstance(video_pattern, str)
        or not isinstance(paired_capture_pattern, str)
    ):
        raise ValueError(
            "LeRobot data_path, video_path, and paired_capture_path must be strings"
        )

    features = info.get("features", {})
    for video_key in (FRONT_VIDEO_KEY, WRIST_VIDEO_KEY):
        feature = features.get(video_key)
        if not isinstance(feature, dict) or feature.get("dtype") != "video":
            raise ValueError(f"LeRobot is missing video feature {video_key}")
        if feature.get("shape") != [256, 256, 3]:
            raise ValueError(f"LeRobot video feature {video_key} must be 256x256 RGB")
        if feature.get("info", {}).get("video.fps") != LEROBOT_V21_FPS:
            raise ValueError(f"LeRobot video feature {video_key} must be 20 FPS")

    episode_rows = [
        json.loads(line)
        for line in (root / "meta" / "episodes.jsonl").read_text().splitlines()
        if line
    ]
    if len(episode_rows) != expected_episodes:
        raise ValueError(
            f"expected {expected_episodes} episode metadata rows, "
            f"found {len(episode_rows)}"
        )

    records: list[EpisodeRecord] = []
    identities: Counter[tuple[int, int, int]] = Counter()
    action_identities: dict[tuple[int, int], set[bytes]] = {}
    columns = [
        "action",
        "episode_index",
        "frame_index",
        "reset_state_id",
        "task_id",
        "init_state_id",
        "episode_repeat",
        "is_success",
        "success_once",
    ]
    for episode_index, episode_row in enumerate(episode_rows):
        if int(episode_row.get("episode_index", -1)) != episode_index:
            raise ValueError("episodes.jsonl is not globally reindexed")
        if int(episode_row.get("length", -1)) != LEROBOT_V21_EPISODE_LENGTH:
            raise ValueError(f"episode {episode_index}: metadata length is not 240")

        parquet_path = _lerobot_pattern_path(
            root,
            data_pattern,
            episode_index=episode_index,
            chunks_size=chunks_size,
        )
        if require_files and not parquet_path.is_file():
            raise FileNotFoundError(parquet_path)
        table = pq.read_table(parquet_path, columns=columns)
        if table.num_rows != LEROBOT_V21_EPISODE_LENGTH:
            raise ValueError(
                f"episode {episode_index}: parquet does not have 240 frames"
            )
        values = table.to_pydict()
        parquet_episode_index = int(
            _constant_scalar(
                values["episode_index"],
                name="episode_index",
                episode_index=episode_index,
            )
        )
        if parquet_episode_index != episode_index:
            raise ValueError(f"episode {episode_index}: parquet identity mismatch")
        frame_indices = [int(_scalar(value)) for value in values["frame_index"]]
        if frame_indices != list(range(LEROBOT_V21_EPISODE_LENGTH)):
            raise ValueError(f"episode {episode_index}: frame indices are not 0..239")

        task_id = int(
            _constant_scalar(
                values["task_id"], name="task_id", episode_index=episode_index
            )
        )
        init_state_id = int(
            _constant_scalar(
                values["init_state_id"],
                name="init_state_id",
                episode_index=episode_index,
            )
        )
        episode_repeat = int(
            _constant_scalar(
                values["episode_repeat"],
                name="episode_repeat",
                episode_index=episode_index,
            )
        )
        if not 0 <= task_id < LEROBOT_V21_TASKS:
            raise ValueError(f"episode {episode_index}: task_id is out of range")
        if not 0 <= init_state_id < LEROBOT_V21_STATES_PER_TASK:
            raise ValueError(f"episode {episode_index}: init_state_id is out of range")
        if episode_repeat not in repeats:
            raise ValueError(
                f"episode {episode_index}: episode_repeat is outside the expected panel"
            )
        reset_state_id = int(
            _constant_scalar(
                values["reset_state_id"],
                name="reset_state_id",
                episode_index=episode_index,
            )
        )
        if reset_state_id != task_id * LEROBOT_V21_STATES_PER_TASK + init_state_id:
            raise ValueError(f"episode {episode_index}: reset_state_id mismatch")
        identities[(task_id, init_state_id, episode_repeat)] += 1

        actions = np.asarray(values["action"], dtype=np.float32)
        if actions.shape != (LEROBOT_V21_EPISODE_LENGTH, 7):
            raise ValueError(f"episode {episode_index}: actions are not 240x7")
        if not np.isfinite(actions).all():
            raise ValueError(f"episode {episode_index}: actions contain non-finite values")
        action_identities.setdefault((task_id, init_state_id), set()).add(
            actions.tobytes()
        )

        success_once = [bool(_scalar(value)) for value in values["success_once"]]
        if any(
            before and not after
            for before, after in zip(success_once, success_once[1:])
        ):
            raise ValueError(f"episode {episode_index}: success_once regresses")
        is_success = bool(
            _constant_scalar(
                values["is_success"],
                name="is_success",
                episode_index=episode_index,
            )
        )
        if is_success != success_once[-1]:
            raise ValueError(f"episode {episode_index}: success label mismatch")
        first_success_frame = next(
            (index for index, succeeded in enumerate(success_once) if succeeded), None
        )

        front_path = _lerobot_pattern_path(
            root,
            video_pattern,
            episode_index=episode_index,
            chunks_size=chunks_size,
            video_key=FRONT_VIDEO_KEY,
        )
        wrist_path = _lerobot_pattern_path(
            root,
            video_pattern,
            episode_index=episode_index,
            chunks_size=chunks_size,
            video_key=WRIST_VIDEO_KEY,
        )
        if require_files:
            for path in (front_path, wrist_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            capture_path = _lerobot_pattern_path(
                root,
                paired_capture_pattern,
                episode_index=episode_index,
                chunks_size=chunks_size,
            )
            if not capture_path.is_file():
                raise FileNotFoundError(capture_path)
            with np.load(capture_path, allow_pickle=False) as capture:
                required_capture_fields = {
                    "schema_version",
                    "video_frame_alignment",
                    "task_id",
                    "init_state_id",
                    "reset_state_id",
                    "episode_repeat",
                    "fifo_entry",
                    "replica",
                    "policy_version",
                    "real_success",
                    "first_success_step",
                    "x0_front",
                    "x0_wrist",
                    "actions",
                }
                if paired_capture_schema_version == 2:
                    required_capture_fields.update(
                        {
                            "policy_rng_replica_id",
                            "rollout_initializer_selection_sha256",
                        }
                    )
                missing = required_capture_fields.difference(capture.files)
                if missing:
                    raise ValueError(
                        f"episode {episode_index}: paired capture is missing "
                        f"{sorted(missing)}"
                    )
                expected_capture_scalars = {
                    "schema_version": paired_capture_schema_version,
                    "video_frame_alignment": "post_action",
                    "task_id": task_id,
                    "init_state_id": init_state_id,
                    "reset_state_id": reset_state_id,
                    "episode_repeat": episode_repeat,
                    "fifo_entry": reset_state_id,
                    "replica": episode_repeat,
                    "policy_version": expected_policy_version,
                    "real_success": is_success,
                    "first_success_step": (
                        first_success_frame + 1
                        if first_success_frame is not None
                        else -1
                    ),
                }
                if paired_capture_schema_version == 2:
                    expected_capture_scalars.update(
                        {
                            "policy_rng_replica_id": (
                                episode_repeat
                                if expected_policy_rng_replica_id is None
                                else expected_policy_rng_replica_id
                            ),
                            "rollout_initializer_selection_sha256": (
                                initializer_selection_sha256
                            ),
                        }
                    )
                for name, expected in expected_capture_scalars.items():
                    if _scalar(capture[name]) != expected:
                        raise ValueError(
                            f"episode {episode_index}: paired capture {name} mismatch"
                        )
                capture_actions = np.asarray(capture["actions"], dtype=np.float32)
                if not np.array_equal(capture_actions, actions):
                    raise ValueError(
                        f"episode {episode_index}: paired capture actions mismatch"
                    )
                for name in ("x0_front", "x0_wrist"):
                    image = np.asarray(capture[name])
                    if image.dtype != np.uint8 or image.shape != (256, 256, 3):
                        raise ValueError(
                            f"episode {episode_index}: {name} is not lossless 256x256 RGB"
                        )
        records.append(
            EpisodeRecord(
                episode_index=episode_index,
                task_id=task_id,
                init_state_id=init_state_id,
                is_success=is_success,
                first_success_frame=first_success_frame,
                length=LEROBOT_V21_EPISODE_LENGTH,
                front_path=str(front_path),
                wrist_path=str(wrist_path),
                episode_repeat=episode_repeat,
            )
        )

    expected_identities = {
        (task_id, init_state_id, episode_repeat)
        for task_id in range(LEROBOT_V21_TASKS)
        for init_state_id in range(LEROBOT_V21_STATES_PER_TASK)
        for episode_repeat in repeats
    }
    if set(identities) != expected_identities or any(
        count != 1 for count in identities.values()
    ):
        raise ValueError("LeRobot task/init-state/repeat identity matrix is incomplete")
    if set(action_identities) != {
        (task_id, init_state_id)
        for task_id in range(LEROBOT_V21_TASKS)
        for init_state_id in range(LEROBOT_V21_STATES_PER_TASK)
    } or any(
        len(replica_actions) != len(repeats)
        for replica_actions in action_identities.values()
    ):
        raise ValueError(
            "every init state must have one distinct action trajectory per expected repeat"
        )
    return records


def build_replica_heldout_train_val_split(
    records: Sequence[EpisodeRecord], *, validation_repeat: int = 4
) -> dict[int, int]:
    """Assign four replicas to train fold 0 and one fixed replica to val fold 1."""

    if len(records) != LEROBOT_V21_EPISODES:
        raise ValueError(f"expected exactly {LEROBOT_V21_EPISODES} episodes")
    if type(validation_repeat) is not int or not 0 <= validation_repeat < 5:
        raise ValueError("validation_repeat must be one of 0..4")
    if len({record.episode_index for record in records}) != len(records):
        raise ValueError("episode indices are not unique")

    triples: Counter[tuple[int, int, int]] = Counter()
    for record in records:
        if type(record.episode_repeat) is not int:
            raise ValueError(
                f"episode {record.episode_index}: episode_repeat is required"
            )
        triples[(record.task_id, record.init_state_id, record.episode_repeat)] += 1

    expected_triples = {
        (task_id, init_state_id, episode_repeat)
        for task_id in range(LEROBOT_V21_TASKS)
        for init_state_id in range(LEROBOT_V21_STATES_PER_TASK)
        for episode_repeat in range(LEROBOT_V21_REPEATS)
    }
    if set(triples) != expected_triples or any(
        count != 1 for count in triples.values()
    ):
        raise ValueError("task/init-state/replica triples are not exact and unique")

    assignments = {
        record.episode_index: int(record.episode_repeat == validation_repeat)
        for record in records
    }
    train, validation = split_records(records, assignments, held_out_fold=1)
    if len(train) != 2000 or len(validation) != 500:
        raise AssertionError("replica split is not exactly 2000 train / 500 val")
    per_state_folds: dict[tuple[int, int], Counter[int]] = {}
    for record in records:
        state = (record.task_id, record.init_state_id)
        fold_counts = per_state_folds.setdefault(state, Counter())
        fold_counts[assignments[record.episode_index]] += 1
    if set(per_state_folds) != {
        (task_id, init_state_id)
        for task_id in range(LEROBOT_V21_TASKS)
        for init_state_id in range(LEROBOT_V21_STATES_PER_TASK)
    } or any(counts != {0: 4, 1: 1} for counts in per_state_folds.values()):
        raise AssertionError("every state must have exactly 4 train and 1 val replica")
    return assignments


def write_replica_heldout_split_manifest(
    path: str | Path,
    records: Sequence[EpisodeRecord],
    *,
    validation_repeat: int = 4,
) -> dict[int, int]:
    """Write every trajectory triple and its replica-held-out split assignment."""

    assignments = build_replica_heldout_train_val_split(
        records, validation_repeat=validation_repeat
    )
    payload = {
        "format_version": 1,
        "num_folds": 2,
        "strategy": "replica_heldout",
        "identity_fields": ["task_id", "init_state_id", "replica_id"],
        "replica_id_source_field": "episode_repeat",
        "validation_replica_id": validation_repeat,
        "validation_episode_repeat": validation_repeat,
        "train_episode_indices": sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 0
        ),
        "validation_episode_indices": sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 1
        ),
        "episodes": [
            {
                **record.to_dict(),
                "replica_id": record.replica_id,
                "fold": assignments[record.episode_index],
            }
            for record in sorted(records, key=lambda row: row.episode_index)
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return assignments


def _stratum_seed(seed: int, task_id: int, is_success: bool) -> int:
    value = f"{seed}:{task_id}:{int(is_success)}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def build_stratified_folds(
    records: Sequence[EpisodeRecord], *, num_folds: int = 3, seed: int = 42
) -> dict[int, int]:
    """Assign episodes to deterministic task-by-label stratified folds."""

    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    strata: dict[tuple[int, bool], list[EpisodeRecord]] = {}
    for record in records:
        strata.setdefault((record.task_id, record.is_success), []).append(record)
    assignments: dict[int, int] = {}
    for stratum_index, ((task_id, is_success), rows) in enumerate(sorted(strata.items())):
        if len(rows) < num_folds:
            raise ValueError(
                f"stratum task={task_id}, success={is_success} has {len(rows)} "
                f"episodes, fewer than num_folds={num_folds}"
            )
        rows = sorted(rows, key=lambda row: row.episode_index)
        random.Random(_stratum_seed(seed, task_id, is_success)).shuffle(rows)
        fold_offset = stratum_index % num_folds
        for index, row in enumerate(rows):
            assignments[row.episode_index] = (index + fold_offset) % num_folds
    if len(assignments) != len(records):
        raise AssertionError("not every episode received a fold")
    return assignments


def build_deployment_calibration_ids(
    records: Sequence[EpisodeRecord], *, fraction: float = 0.2, seed: int = 314159
) -> list[int]:
    """Select a task-by-label stratified set for deployment calibration."""

    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be strictly between 0 and 1")
    strata: dict[tuple[int, bool], list[EpisodeRecord]] = {}
    for record in records:
        strata.setdefault((record.task_id, record.is_success), []).append(record)
    selected: list[int] = []
    for (task_id, is_success), rows in sorted(strata.items()):
        rows = sorted(rows, key=lambda row: row.episode_index)
        random.Random(_stratum_seed(seed, task_id, is_success)).shuffle(rows)
        count = min(len(rows) - 1, max(1, round(len(rows) * fraction)))
        selected.extend(row.episode_index for row in rows[:count])
    return sorted(selected)


def write_split_manifest(
    path: str | Path,
    records: Sequence[EpisodeRecord],
    assignments: dict[int, int],
    *,
    num_folds: int,
    seed: int,
) -> None:
    """Persist the exact cross-fitting identity."""

    payload = {
        "format_version": 1,
        "num_folds": num_folds,
        "seed": seed,
        "episodes": [
            {**record.to_dict(), "fold": assignments[record.episode_index]}
            for record in records
        ],
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_split_manifest(path: str | Path) -> tuple[list[EpisodeRecord], dict[int, int]]:
    """Load records and fold assignments from a versioned manifest."""

    payload = json.loads(Path(path).read_text())
    if payload.get("format_version") != 1:
        raise ValueError(f"unsupported split format: {payload.get('format_version')}")
    records: list[EpisodeRecord] = []
    assignments: dict[int, int] = {}
    for row in payload["episodes"]:
        row = dict(row)
        fold = int(row.pop("fold"))
        replica_id = row.pop("replica_id", None)
        record = EpisodeRecord.from_dict(row)
        if replica_id is not None and replica_id != record.episode_repeat:
            raise ValueError(
                f"episode {record.episode_index}: replica_id does not match "
                "episode_repeat"
            )
        if record.episode_index in assignments:
            raise ValueError(f"duplicate episode index: {record.episode_index}")
        records.append(record)
        assignments[record.episode_index] = fold
    if payload.get("strategy") == "replica_heldout":
        validation_repeat = payload.get("validation_episode_repeat")
        if (
            payload.get("identity_fields")
            != ["task_id", "init_state_id", "replica_id"]
            or payload.get("replica_id_source_field") != "episode_repeat"
            or payload.get("validation_replica_id") != validation_repeat
        ):
            raise ValueError("replica-held-out manifest identity contract is invalid")
        expected_assignments = build_replica_heldout_train_val_split(
            records, validation_repeat=validation_repeat
        )
        if assignments != expected_assignments:
            raise ValueError("replica-held-out manifest fold assignments are invalid")
        expected_train = sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 0
        )
        expected_validation = sorted(
            episode_index
            for episode_index, fold in assignments.items()
            if fold == 1
        )
        if (
            payload.get("train_episode_indices") != expected_train
            or payload.get("validation_episode_indices") != expected_validation
        ):
            raise ValueError(
                "replica-held-out manifest episode lists do not match folds"
            )
    return records, assignments


def split_records(
    records: Sequence[EpisodeRecord],
    assignments: dict[int, int],
    *,
    held_out_fold: int | None,
) -> tuple[list[EpisodeRecord], list[EpisodeRecord]]:
    """Return train and held-out records; ``None`` trains on every record."""

    if held_out_fold is None:
        return list(records), []
    train = [row for row in records if assignments[row.episode_index] != held_out_fold]
    held_out = [row for row in records if assignments[row.episode_index] == held_out_fold]
    if not train or not held_out:
        raise ValueError(f"fold {held_out_fold} produced an empty split")
    return train, held_out


def decode_frames(path: str | Path, frame_indices: Iterable[int]) -> np.ndarray:
    """Decode exact RGB frames sequentially; this supports the source AV1 videos."""

    import av

    requested = sorted({int(index) for index in frame_indices})
    if not requested or requested[0] < 0:
        raise ValueError(f"invalid frame indices: {requested}")
    requested_set = set(requested)
    decoded: dict[int, np.ndarray] = {}
    container = av.open(str(path))
    try:
        for index, frame in enumerate(container.decode(video=0)):
            if index in requested_set:
                decoded[index] = frame.to_ndarray(format="rgb24")
            if index >= requested[-1]:
                break
    finally:
        container.close()
    missing = [index for index in requested if index not in decoded]
    if missing:
        raise ValueError(f"video {path} is missing frames {missing}")
    return np.stack([decoded[index] for index in requested])


def decode_video_exact(
    path: str | Path,
    *,
    expected_length: int,
    expected_fps: int = 20,
    expected_height: int = 256,
    expected_width: int = 256,
) -> np.ndarray:
    """Decode a complete generated-video input and enforce its media contract."""

    import av

    container = av.open(str(path))
    try:
        if len(container.streams.video) != 1 or container.streams.audio:
            raise ValueError(f"video {path} must have one video stream and no audio")
        stream = container.streams.video[0]
        if stream.width != expected_width or stream.height != expected_height:
            raise ValueError(
                f"video {path} is {stream.width}x{stream.height}, expected "
                f"{expected_width}x{expected_height}"
            )
        if stream.average_rate is None or abs(float(stream.average_rate) - expected_fps) > 1e-6:
            raise ValueError(
                f"video {path} FPS is {stream.average_rate}, expected {expected_fps}"
            )
        frames = [
            frame.to_ndarray(format="rgb24")
            for frame in container.decode(video=0)
        ]
    finally:
        container.close()
    if len(frames) != expected_length:
        raise ValueError(
            f"video {path} has {len(frames)} frames, expected {expected_length}"
        )
    result = np.stack(frames)
    expected_shape = (expected_length, expected_height, expected_width, 3)
    if result.shape != expected_shape:
        raise ValueError(
            f"video {path} decodes to {result.shape}, expected {expected_shape}"
        )
    return result


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def replace_video_paths(
    records: Sequence[EpisodeRecord],
    manifest_path: str | Path,
    *,
    verify_file_hashes: bool = True,
) -> list[EpisodeRecord]:
    """Replace only paths using a strict generated-video identity manifest."""

    rows = [
        json.loads(line)
        for line in Path(manifest_path).read_text().splitlines()
        if line
    ]
    by_episode: dict[int, dict[str, Any]] = {}
    required = {
        "episode_index",
        "front_path",
        "wrist_path",
        "length",
        "fps",
        "height",
        "width",
        "front_sha256",
        "wrist_sha256",
    }
    for row in rows:
        if set(row) != required:
            raise ValueError(
                f"video manifest keys must be exactly {sorted(required)}, got {sorted(row)}"
            )
        episode_index = int(row["episode_index"])
        if episode_index in by_episode:
            raise ValueError(f"duplicate video manifest episode {episode_index}")
        by_episode[episode_index] = row
    expected = {record.episode_index for record in records}
    if set(by_episode) != expected:
        missing = sorted(expected - set(by_episode))
        extra = sorted(set(by_episode) - expected)
        raise ValueError(f"video manifest identity mismatch: missing={missing}, extra={extra}")
    replaced: list[EpisodeRecord] = []
    for record in records:
        row = by_episode[record.episode_index]
        if int(row["length"]) != record.length:
            raise ValueError(
                f"episode {record.episode_index} length changed from {record.length} to {row['length']}"
            )
        if (int(row["fps"]), int(row["height"]), int(row["width"])) != (
            20,
            256,
            256,
        ):
            raise ValueError(
                f"episode {record.episode_index} media declaration must be 20 FPS 256x256"
            )
        front_path = Path(row["front_path"]).resolve()
        wrist_path = Path(row["wrist_path"]).resolve()
        for view, path in (("front", front_path), ("wrist", wrist_path)):
            if not path.is_file():
                raise FileNotFoundError(path)
            if verify_file_hashes:
                actual_sha256 = _file_sha256(path)
                if actual_sha256 != row[f"{view}_sha256"]:
                    raise ValueError(
                        f"episode {record.episode_index} {view} SHA256 mismatch"
                    )
        replaced.append(
            replace(record, front_path=str(front_path), wrist_path=str(wrist_path))
        )
    return replaced


def _clip_indices(end_exclusive: int, window: int) -> range:
    if end_exclusive < window:
        raise ValueError(f"clip end {end_exclusive} is shorter than window {window}")
    return range(end_exclusive - window, end_exclusive)


class PandaTrainingWindowDataset(Dataset[dict[str, Any]]):
    """Balanced WMPO-style terminal/early windows with deterministic variants."""

    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        window: int = 8,
        negative_variants: int = 16,
        seed: int = 42,
    ) -> None:
        if window <= 0 or negative_variants <= 0:
            raise ValueError("window and negative_variants must be positive")
        self.records = list(records)
        self.window = window
        self.negative_variants = negative_variants
        self.seed = seed

    def __len__(self) -> int:
        return len(self.records) * 2 * self.negative_variants

    def _sample_identity(self, index: int) -> tuple[EpisodeRecord, bool, int]:
        pair_count = len(self.records) * 2
        variant = index // pair_count
        pair_index = index % pair_count
        record = self.records[pair_index // 2]
        is_terminal = pair_index % 2 == 0
        return record, is_terminal, variant

    def _early_end(self, record: EpisodeRecord, variant: int) -> int:
        maximum = record.finish_frame_exclusive - self.window
        if maximum < self.window:
            raise ValueError(
                f"episode {record.episode_index} has no non-terminal {self.window}-frame window"
            )
        value = f"{self.seed}:{record.episode_index}:{variant}".encode()
        offset = int.from_bytes(hashlib.sha256(value).digest()[:8], "big")
        return self.window + offset % (maximum - self.window + 1)

    def window_spec(self, index: int) -> tuple[EpisodeRecord, int, int]:
        """Return record, exclusive clip end, and binary label."""

        record, is_terminal, variant = self._sample_identity(index)
        if is_terminal:
            return record, record.finish_frame_exclusive, int(record.is_success)
        return record, self._early_end(record, variant), 0

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, end_exclusive, label = self.window_spec(index)
        indices = _clip_indices(end_exclusive, self.window)
        return {
            "front": torch.from_numpy(decode_frames(record.front_path, indices)),
            "wrist": torch.from_numpy(decode_frames(record.wrist_path, indices)),
            "label": label,
            "episode_index": record.episode_index,
            "task_id": record.task_id,
            "end_exclusive": end_exclusive,
        }


class PandaDenseTrainingWindowDataset(Dataset[dict[str, Any]]):
    """All serving-aligned stride-four windows with temporal success labels."""

    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        window: int = 8,
        min_end_exclusive: int = 64,
        stride: int = 4,
    ) -> None:
        self.window = window
        self.samples: list[tuple[EpisodeRecord, int, int]] = []
        for record in records:
            for end_exclusive in evaluation_window_ends(
                record.length,
                window=window,
                min_end_exclusive=min_end_exclusive,
                stride=stride,
            ):
                label = int(
                    record.is_success
                    and end_exclusive >= record.finish_frame_exclusive
                )
                self.samples.append((record, end_exclusive, label))

    def __len__(self) -> int:
        return len(self.samples)

    def window_spec(self, index: int) -> tuple[EpisodeRecord, int, int]:
        return self.samples[index]

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, end_exclusive, label = self.window_spec(index)
        indices = _clip_indices(end_exclusive, self.window)
        return {
            "front": torch.from_numpy(decode_frames(record.front_path, indices)),
            "wrist": torch.from_numpy(decode_frames(record.wrist_path, indices)),
            "label": label,
            "episode_index": record.episode_index,
            "task_id": record.task_id,
            "end_exclusive": end_exclusive,
        }


def evaluation_window_ends(
    length: int, *, window: int = 8, min_end_exclusive: int = 64, stride: int = 4
) -> list[int]:
    """Return inference window ends, always including the terminal frame."""

    if length < window:
        raise ValueError(f"video length {length} is shorter than window {window}")
    if length < min_end_exclusive:
        raise ValueError(
            f"video length {length} is shorter than min_end_exclusive {min_end_exclusive}"
        )
    if stride <= 0:
        raise ValueError("stride must be positive")
    first = max(window, min_end_exclusive)
    ends = list(range(first, length + 1, stride))
    if not ends or ends[-1] != length:
        ends.append(length)
    return ends


@dataclass(frozen=True)
class _DenseTrainingWindowPair:
    kind: str
    positive_record: EpisodeRecord
    positive_end_exclusive: int
    negative_record: EpisodeRecord
    negative_end_exclusive: int


class PandaDenseSameStateHardTemporalPairDataset(Dataset[dict[str, Any]]):
    """Balanced serving-aligned pairs that remove the init-state shortcut."""

    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        window: int = 8,
        min_end_exclusive: int = 64,
        stride: int = 4,
    ) -> None:
        self.window = window
        self.pairs: list[_DenseTrainingWindowPair] = []
        by_state: dict[tuple[int, int], list[EpisodeRecord]] = {}
        for record in records:
            by_state.setdefault((record.task_id, record.init_state_id), []).append(
                record
            )

        for state in sorted(by_state):
            state_records = sorted(
                by_state[state], key=lambda record: record.episode_index
            )
            if len({record.length for record in state_records}) != 1:
                raise ValueError(
                    f"task/init state {state} has inconsistent episode lengths"
                )
            failures = [record for record in state_records if not record.is_success]
            for success in (
                record for record in state_records if record.is_success
            ):
                ends = evaluation_window_ends(
                    success.length,
                    window=window,
                    min_end_exclusive=min_end_exclusive,
                    stride=stride,
                )
                positive_ends = [
                    end for end in ends if end >= success.finish_frame_exclusive
                ]
                if not positive_ends:
                    raise ValueError(
                        f"successful episode {success.episode_index} has no positive "
                        "serving-aligned window"
                    )

                for positive_end in positive_ends:
                    for failure in failures:
                        self.pairs.append(
                            _DenseTrainingWindowPair(
                                kind="same_state_hard",
                                positive_record=success,
                                positive_end_exclusive=positive_end,
                                negative_record=failure,
                                negative_end_exclusive=positive_end,
                            )
                        )

                first_positive_end = positive_ends[0]
                for negative_end in (
                    end for end in ends if end < success.finish_frame_exclusive
                ):
                    self.pairs.append(
                        _DenseTrainingWindowPair(
                            kind="temporal",
                            positive_record=success,
                            positive_end_exclusive=first_positive_end,
                            negative_record=success,
                            negative_end_exclusive=negative_end,
                        )
                    )

        self.pair_kind_counts = Counter(pair.kind for pair in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def pair_spec(self, index: int) -> _DenseTrainingWindowPair:
        return self.pairs[index]

    def __getitem__(self, index: int) -> dict[str, Any]:
        pair = self.pair_spec(index)
        records_and_ends = (
            (pair.positive_record, pair.positive_end_exclusive),
            (pair.negative_record, pair.negative_end_exclusive),
        )
        front = torch.stack(
            [
                torch.from_numpy(
                    decode_frames(
                        record.front_path, _clip_indices(end_exclusive, self.window)
                    )
                )
                for record, end_exclusive in records_and_ends
            ]
        )
        wrist = torch.stack(
            [
                torch.from_numpy(
                    decode_frames(
                        record.wrist_path, _clip_indices(end_exclusive, self.window)
                    )
                )
                for record, end_exclusive in records_and_ends
            ]
        )
        return {
            "front": front,
            "wrist": wrist,
            "label": torch.tensor([1, 0], dtype=torch.long),
            "episode_index": torch.tensor(
                [record.episode_index for record, _ in records_and_ends]
            ),
            "task_id": torch.tensor(
                [record.task_id for record, _ in records_and_ends]
            ),
            "init_state_id": torch.tensor(
                [record.init_state_id for record, _ in records_and_ends]
            ),
            "end_exclusive": torch.tensor(
                [end_exclusive for _, end_exclusive in records_and_ends]
            ),
            "pair_kind": pair.kind,
        }


class PandaEvaluationWindowDataset(Dataset[dict[str, Any]]):
    """All inference windows needed for episode-level max aggregation."""

    def __init__(
        self,
        records: Sequence[EpisodeRecord],
        *,
        window: int = 8,
        min_end_exclusive: int = 64,
        stride: int = 4,
    ) -> None:
        self.window = window
        self.samples: list[tuple[EpisodeRecord, int]] = []
        for record in records:
            for end in evaluation_window_ends(
                record.length,
                window=window,
                min_end_exclusive=min_end_exclusive,
                stride=stride,
            ):
                self.samples.append((record, end))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record, end_exclusive = self.samples[index]
        indices = _clip_indices(end_exclusive, self.window)
        return {
            "front": torch.from_numpy(decode_frames(record.front_path, indices)),
            "wrist": torch.from_numpy(decode_frames(record.wrist_path, indices)),
            "label": int(record.is_success),
            "episode_index": record.episode_index,
            "task_id": record.task_id,
            "end_exclusive": end_exclusive,
            "window_label": int(
                record.is_success
                and end_exclusive >= record.finish_frame_exclusive
            ),
            "first_success_exclusive": (
                record.finish_frame_exclusive if record.is_success else -1
            ),
        }


class PandaEvaluationEpisodeDataset(Dataset[dict[str, Any]]):
    """Decode each episode once for CPU-efficient sliding-window scoring."""

    def __init__(self, records: Sequence[EpisodeRecord]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        return {
            "front": torch.from_numpy(
                decode_video_exact(record.front_path, expected_length=record.length)
            ),
            "wrist": torch.from_numpy(
                decode_video_exact(record.wrist_path, expected_length=record.length)
            ),
            "label": int(record.is_success),
            "episode_index": record.episode_index,
            "task_id": record.task_id,
            "length": record.length,
            "first_success_exclusive": (
                record.finish_frame_exclusive if record.is_success else -1
            ),
        }
