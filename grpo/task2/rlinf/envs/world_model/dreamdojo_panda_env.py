# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Minimal DreamDojo world-model environment for Panda N2 rollouts."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch

from rlinf.envs.world_model.base_world_env import BaseWorldEnv
from rlinf.envs.world_model.dreamdojo_checkpoint import (
    single_file_checkpoint_contract,
)

_FRONT_VIDEO_KEY = "observation.images.image"
_WRIST_VIDEO_KEY = "observation.images.wrist_image"
_HEIGHT = 256
_VIEW_WIDTH = 256
_JOINED_WIDTH = 512
_ACTION_CHUNK = 16
_RAW_ACTION_DIM = 7
_ENCODED_ACTION_DIM = 384
_MODEL_FRAMES = 17
_RM_TRAJECTORY_FRAMES = 240
_SEED_MASK = 0x7FFFFFFF
_NUM_TASKS = 10
_STATES_PER_TASK = 50
_RESET_STATE_COUNT = _NUM_TASKS * _STATES_PER_TASK

logger = logging.getLogger(__name__)

def _normalize_task_id_filter(value: Any | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("task_id_filter must be a non-empty sequence of integers")
    try:
        task_ids = tuple(value)
    except TypeError as error:
        raise ValueError(
            "task_id_filter must be a non-empty sequence of integers"
        ) from error
    if not task_ids:
        raise ValueError("task_id_filter must not be empty")
    if any(type(task_id) is not int for task_id in task_ids):
        raise ValueError("task_id_filter must contain integers")
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("task_id_filter must not contain duplicates")
    if any(not 0 <= task_id < _NUM_TASKS for task_id in task_ids):
        raise ValueError("task_id_filter contains an out-of-range task ID")
    return tuple(sorted(task_ids))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_reset_split_manifest(
    root: Path,
    *,
    episode_start: int,
    episode_end: int,
    expected_sha256: str | None,
) -> int | None:
    if expected_sha256 is None:
        return None
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError("reset split manifest SHA256 is invalid")
    manifest_path = root / "meta" / "val_init_states_manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"reset split manifest must be a regular file: {manifest_path}"
        )
    actual_sha256 = _sha256_file(manifest_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"reset split manifest SHA256 {actual_sha256} != {expected_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_episodes = episode_end - episode_start
    if manifest.get("episodes") != expected_episodes:
        raise ValueError(
            "reset split manifest episode count does not match the configured range"
        )
    episode_repeat = manifest.get("episode_repeat")
    if type(episode_repeat) is not int or episode_repeat < 0:
        raise ValueError("reset split manifest episode_repeat is invalid")
    if manifest.get("mapping_file") != "meta/val_init_states.jsonl":
        raise ValueError("reset split manifest mapping_file is not val init states")
    mapping_sha256 = manifest.get("mapping_file_sha256")
    mapping_path = root / "meta" / "val_init_states.jsonl"
    if (
        not isinstance(mapping_sha256, str)
        or mapping_path.is_symlink()
        or not mapping_path.is_file()
        or _sha256_file(mapping_path) != mapping_sha256
    ):
        raise ValueError("reset split mapping SHA256 does not match its manifest")
    return episode_repeat


def _validate_post_action_split_manifest(
    root: Path,
    *,
    episode_start: int,
    episode_end: int,
    expected_sha256: str | None,
) -> tuple[dict[int, dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    if expected_sha256 is None:
        raise ValueError("post-action reset split manifest requires a SHA256")
    if (
        not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
    ):
        raise ValueError("reset split manifest SHA256 is invalid")
    manifest_path = root / "meta" / "replica_split.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"post-action reset split manifest must be a regular file: {manifest_path}"
        )
    actual_sha256 = _sha256_file(manifest_path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"reset split manifest SHA256 {actual_sha256} != {expected_sha256}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_fields = {
        "episodes",
        "format_version",
        "identity_fields",
        "strategy",
        "train_episode_indices",
        "validation_episode_indices",
        "validation_replica_id",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_fields:
        raise ValueError("post-action reset split manifest fields differ")
    if (
        manifest["format_version"] != 1
        or manifest["identity_fields"] != ["task_id", "init_state_id", "replica_id"]
        or manifest["strategy"] != "replica_heldout"
    ):
        raise ValueError("post-action reset split manifest contract differs")
    validation_replica_id = manifest["validation_replica_id"]
    if type(validation_replica_id) is not int or validation_replica_id < 0:
        raise ValueError("post-action validation replica ID is invalid")

    expected_validation_indices = list(range(episode_start, episode_end))
    if manifest["validation_episode_indices"] != expected_validation_indices:
        raise ValueError("post-action validation episode indices differ")
    train_indices = manifest["train_episode_indices"]
    if (
        not isinstance(train_indices, list)
        or any(type(index) is not int or index < 0 for index in train_indices)
        or len(set(train_indices)) != len(train_indices)
        or set(train_indices) & set(expected_validation_indices)
    ):
        raise ValueError("post-action train episode indices are invalid")

    episode_rows = manifest["episodes"]
    if not isinstance(episode_rows, list):
        raise ValueError("post-action reset split episodes must be a list")
    rows_by_episode: dict[int, dict[str, Any]] = {}
    rows_by_identity: dict[tuple[int, int], list[dict[str, Any]]] = {}
    expected_row_fields = {
        "episode_index",
        "fold",
        "init_state_id",
        "replica_id",
        "task_id",
    }
    for raw in episode_rows:
        if not isinstance(raw, dict) or set(raw) != expected_row_fields:
            raise ValueError("post-action reset split episode fields differ")
        row = dict(raw)
        for field in ("episode_index", "init_state_id", "replica_id", "task_id"):
            if type(row[field]) is not int or row[field] < 0:
                raise ValueError(f"post-action reset split episode {field} is invalid")
        if row["fold"] not in {"train", "val"}:
            raise ValueError("post-action reset split episode fold is invalid")
        episode_index = row["episode_index"]
        identity = (row["task_id"], row["init_state_id"])
        if episode_index in rows_by_episode:
            raise ValueError("post-action reset split episode is duplicated")
        if any(
            previous["replica_id"] == row["replica_id"]
            for previous in rows_by_identity.get(identity, ())
        ):
            raise ValueError("post-action reset split replica identity is duplicated")
        rows_by_episode[episode_index] = row
        rows_by_identity.setdefault(identity, []).append(row)

    indexed_episodes = set(train_indices) | set(expected_validation_indices)
    if set(rows_by_episode) != indexed_episodes:
        raise ValueError("post-action reset split episode inventory differs")
    selected: dict[int, dict[str, Any]] = {}
    references: dict[tuple[int, int], dict[str, Any]] = {}
    for episode_index in expected_validation_indices:
        row = rows_by_episode[episode_index]
        if row["fold"] != "val" or row["replica_id"] != validation_replica_id:
            raise ValueError("post-action validation episode identity differs")
        selected[episode_index] = row
    for identity, rows in rows_by_identity.items():
        candidates = [
            row for row in rows if row["fold"] == "train" and row["replica_id"] == 0
        ]
        if len(candidates) != 1:
            raise ValueError(
                "post-action reset split requires one replica-0 pixel reference"
            )
        references[identity] = candidates[0]
    return selected, references


def _wm_forward_seed(
    global_seed: int,
    stream_id: str,
    episode_id: int,
    start_frame: int,
    chunk_index: int,
) -> int:
    """Match the established rollout WM seed protocol without importing it."""
    payload = {
        "chunk_index": int(chunk_index),
        "episode_id": int(episode_id),
        "global_seed": int(global_seed),
        "role": "wm",
        "start_frame": int(start_frame),
        "stream_id": str(stream_id),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.blake2b(encoded, digest_size=8).digest()
    return int.from_bytes(digest, "big") & _SEED_MASK


def _offline_val_forward_seed(
    base_seed: int,
    episode_id: int,
    episode_start: int,
    chunk_index: int,
) -> int:
    """Match DreamDojo's exact-validation seed schedule."""
    val_position = int(episode_id) - int(episode_start)
    if val_position < 0:
        raise ValueError("offline validation episode precedes reset_episode_start")
    if not 0 <= int(chunk_index) < _RM_TRAJECTORY_FRAMES // _ACTION_CHUNK:
        raise ValueError("offline validation chunk_index is outside 0..14")
    return (
        int(base_seed)
        + val_position * (_RM_TRAJECTORY_FRAMES // _ACTION_CHUNK)
        + int(chunk_index)
    )


def _video_path(root: Path, episode_index: int, key: str) -> Path:
    return (
        root
        / "videos"
        / f"chunk-{episode_index // 1000:03d}"
        / key
        / f"episode_{episode_index:06d}.mp4"
    )


def _decode_first_rgb(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        frame = next(container.decode(video=0), None)
    if frame is None:
        raise ValueError(f"video has no frames: {path}")
    image = frame.to_ndarray(format="rgb24")
    if image.shape != (_HEIGHT, _VIEW_WIDTH, 3):
        raise ValueError(
            f"initial image has shape {image.shape}, expected "
            f"{(_HEIGHT, _VIEW_WIDTH, 3)}"
        )
    return image


class _PandaResetDataset:
    """Read only the metadata and first front/wrist frame needed by reset()."""

    def __init__(
        self,
        root: str | Path,
        episode_start: int,
        episode_end: int,
        split_manifest_sha256: str | None = None,
    ):
        self.root = Path(root).resolve()
        info_path = self.root / "meta" / "info.json"
        if info_path.is_symlink() or not info_path.is_file():
            raise FileNotFoundError(
                f"reset dataset info must be a regular file: {info_path}"
            )
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if not isinstance(info, dict):
            raise ValueError("reset dataset info must be a JSON object")
        frame_alignment = info.get("video_frame_alignment")
        self._post_action = frame_alignment == "post_action"
        if self._post_action:
            if (
                info.get("paired_capture_schema_version") != 1
                or info.get("paired_capture_path")
                != "paired_capture/episode_{episode_index:06d}.npz"
                or info.get("replica_split_path") != "meta/replica_split.json"
                or type(info.get("paired_capture_policy_version")) is not int
                or info["paired_capture_policy_version"] < 0
            ):
                raise ValueError("post-action paired-capture dataset contract differs")
            split_rows, reference_rows = _validate_post_action_split_manifest(
                self.root,
                episode_start=episode_start,
                episode_end=episode_end,
                expected_sha256=split_manifest_sha256,
            )
            split_episode_repeat = None
            self._paired_capture_policy_version = int(
                info["paired_capture_policy_version"]
            )
        else:
            if frame_alignment is not None:
                raise ValueError(
                    f"unsupported reset dataset video_frame_alignment: {frame_alignment}"
                )
            split_episode_repeat = _validate_reset_split_manifest(
                self.root,
                episode_start=episode_start,
                episode_end=episode_end,
                expected_sha256=split_manifest_sha256,
            )
            split_rows = {}
            reference_rows = {}
            self._paired_capture_policy_version = None
        prompts: dict[int, str] = {}
        for line in (self.root / "meta" / "episodes.jsonl").read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            tasks = row.get("tasks") or []
            if len(tasks) != 1:
                raise ValueError(
                    f"episode {row.get('episode_index')} must have one task prompt"
                )
            prompts[int(row["episode_index"])] = str(tasks[0])

        records: dict[int, dict[str, Any]] = {}
        canonical_episodes: dict[int, tuple[int, int]] = {}
        manifest_path = self.root / "meta" / "dreamdojo_manifest.jsonl"
        for line in manifest_path.read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            if not episode_start <= episode_index < episode_end:
                continue
            if (
                split_episode_repeat is not None
                and int(row["episode_repeat"]) != split_episode_repeat
            ):
                raise ValueError(
                    f"episode {episode_index} does not belong to the pinned reset split"
                )
            task_id = int(row["task_id"])
            init_state_id = int(row["init_state_id"])
            episode_repeat = int(row["episode_repeat"])
            paths: dict[str, Path] = {}
            if self._post_action:
                split_row = split_rows.get(episode_index)
                if split_row is None or (
                    split_row["task_id"],
                    split_row["init_state_id"],
                    split_row["replica_id"],
                ) != (task_id, init_state_id, episode_repeat):
                    raise ValueError(
                        f"episode {episode_index} post-action split identity differs"
                    )
                reference_row = reference_rows.get((task_id, init_state_id))
                if reference_row is None:
                    raise ValueError(
                        f"episode {episode_index} has no replica-0 pixel reference"
                    )
                paths = {
                    "paired_capture_path": self.root
                    / "paired_capture"
                    / f"episode_{episode_index:06d}.npz",
                    "reference_paired_capture_path": self.root
                    / "paired_capture"
                    / f"episode_{reference_row['episode_index']:06d}.npz",
                }
                for path in paths.values():
                    if path.is_symlink() or not path.is_file():
                        raise FileNotFoundError(
                            f"paired capture must be a regular file: {path}"
                        )
            else:
                front_path = _video_path(self.root, episode_index, _FRONT_VIDEO_KEY)
                wrist_path = _video_path(self.root, episode_index, _WRIST_VIDEO_KEY)
                if not front_path.is_file() or not wrist_path.is_file():
                    raise FileNotFoundError(
                        front_path if not front_path.is_file() else wrist_path
                    )
                paths = {"front_path": front_path, "wrist_path": wrist_path}
            records[episode_index] = {
                "episode_index": episode_index,
                "task_id": task_id,
                "init_state_id": init_state_id,
                "episode_repeat": episode_repeat,
                "prompt": prompts[episode_index],
                **paths,
            }
            if (
                not 0 <= task_id < _NUM_TASKS
                or not 0 <= init_state_id < _STATES_PER_TASK
            ):
                raise ValueError(
                    f"episode {episode_index} has invalid task/init identity "
                    f"{task_id}/{init_state_id}"
                )
            global_reset_state_id = task_id * _STATES_PER_TASK + init_state_id
            candidate = (int(row["episode_repeat"]), episode_index)
            previous = canonical_episodes.get(global_reset_state_id)
            if previous is None or candidate < previous:
                canonical_episodes[global_reset_state_id] = candidate

        expected = episode_end - episode_start
        if len(records) != expected:
            raise ValueError(f"expected {expected} reset episodes, got {len(records)}")
        if len(canonical_episodes) != _RESET_STATE_COUNT:
            raise ValueError(
                "DreamDojo reset dataset must cover exactly 10 tasks x 50 states, "
                f"got {len(canonical_episodes)} identities"
            )
        self.records = records
        self.episode_ids = np.asarray(sorted(records), dtype=np.int64)
        self.canonical_episode_ids = np.asarray(
            [canonical_episodes[index][1] for index in range(_RESET_STATE_COUNT)],
            dtype=np.int64,
        )
        self._capture_cache: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
        self._verified_x0_paths: set[Path] = set()

    def __len__(self) -> int:
        return len(self.records)

    def load(self, episode_index: int) -> dict[str, Any]:
        record = self.records[int(episode_index)]
        if self._post_action:
            front, wrist = self._load_post_action_x0(record)
        else:
            front = _decode_first_rgb(record["front_path"])
            wrist = _decode_first_rgb(record["wrist_path"])
        return {
            **record,
            "front": front,
            "wrist": wrist,
        }

    def _load_capture(
        self, path: Path, *, record: Mapping[str, Any], replica: int
    ) -> tuple[np.ndarray, np.ndarray]:
        cached = self._capture_cache.get(path)
        if cached is not None:
            return cached
        with np.load(path, allow_pickle=False) as capture:
            required = {
                "episode_repeat",
                "fifo_entry",
                "init_state_id",
                "policy_version",
                "replica",
                "reset_state_id",
                "schema_version",
                "task_id",
                "task_name",
                "video_frame_alignment",
                "x0_front",
                "x0_wrist",
            }
            if not required.issubset(capture.files):
                raise ValueError(f"paired capture fields differ: {path}")

            def integer(name: str) -> int:
                value = np.asarray(capture[name])
                if value.shape != () or not np.issubdtype(value.dtype, np.integer):
                    raise ValueError(f"paired capture {name} is not an integer scalar")
                return int(value.item())

            def string(name: str) -> str:
                value = np.asarray(capture[name])
                if value.shape != () or value.dtype.kind not in {"U", "S"}:
                    raise ValueError(f"paired capture {name} is not a string scalar")
                return str(value.item())

            reset_state_id = int(record["task_id"]) * _STATES_PER_TASK + int(
                record["init_state_id"]
            )
            expected = {
                "episode_repeat": replica,
                "fifo_entry": reset_state_id,
                "init_state_id": int(record["init_state_id"]),
                "policy_version": self._paired_capture_policy_version,
                "replica": replica,
                "reset_state_id": reset_state_id,
                "schema_version": 1,
                "task_id": int(record["task_id"]),
            }
            for name, expected_value in expected.items():
                if integer(name) != expected_value:
                    raise ValueError(f"paired capture {name} identity differs: {path}")
            if string("task_name") != str(record["prompt"]):
                raise ValueError(f"paired capture task_name identity differs: {path}")
            if string("video_frame_alignment") != "post_action":
                raise ValueError(
                    f"paired capture video_frame_alignment differs: {path}"
                )
            front = np.asarray(capture["x0_front"])
            wrist = np.asarray(capture["x0_wrist"])
            for name, value in (("x0_front", front), ("x0_wrist", wrist)):
                if value.shape != (_HEIGHT, _VIEW_WIDTH, 3):
                    raise ValueError(
                        f"paired capture {name} shape {value.shape} is invalid"
                    )
                if value.dtype != np.uint8:
                    raise ValueError(
                        f"paired capture {name} dtype {value.dtype} is invalid"
                    )
            result = (front.copy(), wrist.copy())
        self._capture_cache[path] = result
        return result

    def _load_post_action_x0(
        self, record: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        selected = self._load_capture(
            record["paired_capture_path"],
            record=record,
            replica=int(record["episode_repeat"]),
        )
        if record["paired_capture_path"] in self._verified_x0_paths:
            return selected
        reference = self._load_capture(
            record["reference_paired_capture_path"],
            record=record,
            replica=0,
        )
        if not all(
            np.array_equal(selected_view, reference_view)
            for selected_view, reference_view in zip(selected, reference)
        ):
            raise ValueError("paired capture x0 pixels differ across replicas")
        self._capture_cache.pop(record["reference_paired_capture_path"], None)
        self._verified_x0_paths.add(record["paired_capture_path"])
        return selected

    def load_identity(self, episode_index: int) -> dict[str, Any]:
        """Load reset identity/prompt without decoding either reset video."""

        return dict(self.records[int(episode_index)])

    def episode_for_reset_state(self, reset_state_id: int) -> int:
        if not 0 <= int(reset_state_id) < _RESET_STATE_COUNT:
            raise ValueError(f"reset state ID is out of range: {reset_state_id}")
        return int(self.canonical_episode_ids[int(reset_state_id)])


class DreamDojoPandaEnv(BaseWorldEnv):
    """Own one DreamDojo inference pipeline inside an RLinf ``EnvWorker``."""

    def __init__(
        self,
        cfg,
        num_envs,
        seed_offset,
        total_num_processes,
        worker_info=None,
        record_metrics=True,
    ):
        self._active_task_ids = _normalize_task_id_filter(
            cfg.get("task_id_filter", None)
        )
        self._active_reset_state_ids = (
            None
            if self._active_task_ids is None
            else np.concatenate(
                [
                    np.arange(
                        task_id * _STATES_PER_TASK,
                        (task_id + 1) * _STATES_PER_TASK,
                        dtype=np.int64,
                    )
                    for task_id in self._active_task_ids
                ]
            )
        )
        if float(cfg.fps) != 20.0:
            raise ValueError("DreamDojo Panda requires fixed 20 fps")
        if int(cfg.action_chunk) != _ACTION_CHUNK:
            raise ValueError("DreamDojo Panda requires 16-action chunks")
        if str(cfg.policy_state_mode) != "masked_zero_8d":
            raise ValueError("DreamDojo Panda requires masked_zero_8d policy state")
        if bool(cfg.auto_reset):
            raise ValueError("DreamDojo Panda requires auto_reset=false")
        self.group_size = int(cfg.group_size)
        if int(num_envs) % self.group_size:
            raise ValueError("num_envs must be divisible by group_size")
        self.seed_offset = int(seed_offset)
        self._generator = np.random.default_rng(int(cfg.seed) + self.seed_offset)
        self.max_action_transitions = int(cfg.max_action_transitions)
        episode_lengths = {
            "max_action_transitions": self.max_action_transitions,
            "max_episode_steps": int(cfg.max_episode_steps),
            "max_steps_per_rollout_epoch": int(cfg.max_steps_per_rollout_epoch),
        }
        if any(value != _RM_TRAJECTORY_FRAMES for value in episode_lengths.values()):
            raise ValueError(
                "DreamDojo Panda requires one complete x1..x240 trajectory: "
                f"{episode_lengths}"
            )

        super().__init__(
            cfg,
            int(num_envs),
            self.seed_offset,
            int(total_num_processes),
            worker_info,
            record_metrics,
        )
        self.pipeline = self._build_pipeline()
        self._validate_pipeline_contract()
        self._is_offloaded = False
        self.current_composite: np.ndarray | None = None
        self.current_state = np.zeros((self.num_envs, 8), dtype=np.float32)
        self.task_descriptions = [""] * self.num_envs
        self.task_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.init_state_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.reset_state_ids = np.empty(self.num_envs, dtype=np.int64)
        self.reset_episode_ids = np.empty(self.num_envs, dtype=np.int64)
        self.routed_reset_identity_verified = np.zeros(self.num_envs, dtype=bool)
        self.routed_reset_identity_reset_state_ids = np.full(
            self.num_envs, -1, dtype=np.int64
        )
        self._rm_front_trajectory: np.ndarray | None = None
        self._rm_wrist_trajectory: np.ndarray | None = None
        self._rm_initial_front: np.ndarray | None = None
        self._rm_initial_wrist: np.ndarray | None = None
        self._rm_actions: np.ndarray | None = None
        self._rm_frame_count = 0
        self._chunk_index = 0
        self._action_rng_episode_indices = np.full(self.num_envs, -1, dtype=np.int64)
        self.update_reset_state_ids()

    def _build_dataset(self, cfg):
        return _PandaResetDataset(
            cfg.dataset_root,
            int(cfg.reset_episode_start),
            int(cfg.reset_episode_end),
            cfg.get("reset_split_manifest_sha256"),
        )

    def _build_pipeline(self):
        import _cfg_zero_shortcut
        import _yam_stats_path
        import cosmos_predict2
        import groot_dreams.data.panda_action as panda_action
        from _cfg_zero_shortcut import apply_cfg_zero_shortcut
        from _yam_stats_path import export_config_name
        from cosmos_predict2._src.predict2.inference.video2world import (
            Video2WorldInference,
        )

        source_root = Path(cosmos_predict2.__file__).resolve().parent.parent
        marker_path = source_root / ".dreamrl_source_commit"
        expected_commit = str(self.cfg.dreamdojo_expected_commit)
        if not marker_path.is_file():
            raise RuntimeError(
                f"DreamDojo source commit marker is missing: {marker_path}"
            )
        actual_commit = marker_path.read_text(encoding="utf-8").strip()
        if actual_commit != expected_commit:
            raise RuntimeError(
                f"DreamDojo source commit {actual_commit!r} != {expected_commit!r}"
            )
        imported_modules = {
            "_cfg_zero_shortcut": _cfg_zero_shortcut,
            "_yam_stats_path": _yam_stats_path,
            "cosmos_predict2": cosmos_predict2,
            "groot_dreams.data.panda_action": panda_action,
        }
        for name, module in imported_modules.items():
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(source_root):
                raise RuntimeError(
                    f"DreamDojo import {name} resolved to {path}, outside {source_root}"
                )
        logger.info(
            "DREAMDOJO_IMPORT_PROVENANCE root=%s commit=%s modules=%d",
            source_root,
            actual_commit,
            len(imported_modules),
        )

        experiment = str(self.cfg.experiment)
        checkpoint_path = str(self.cfg.checkpoint_path)
        single_file = single_file_checkpoint_contract(checkpoint_path)
        export_config_name(experiment)
        pipeline_kwargs = {
            "experiment_name": experiment,
            "ckpt_path": checkpoint_path,
            "s3_credential_path": str(self.cfg.get("s3_credential_path", "")),
            "context_parallel_size": 1,
            "config_file": str(self.cfg.config_file),
            "experiment_opts": list(self.cfg.get("experiment_opts", [])),
        }
        if single_file is not None:
            pipeline_kwargs["skip_load_model"] = True
        pipeline = Video2WorldInference(
            **pipeline_kwargs,
        )
        if single_file is not None:
            from cosmos_predict2._src.predict2.utils.model_loader import (
                load_model_state_dict_from_single_file,
            )

            load_model_state_dict_from_single_file(
                pipeline.model,
                checkpoint_path,
                **single_file,
            )
            logger.info(
                "DREAMDOJO_CHECKPOINT_PROVENANCE loader=single_file step=%d "
                "source=%s path=%s",
                single_file["step"],
                single_file["source_checkpoint_uri"],
                checkpoint_path,
            )
        apply_cfg_zero_shortcut(pipeline)
        return pipeline

    def _validate_pipeline_contract(self) -> None:
        model_cfg = self.pipeline.config.model.config
        net_cfg = model_cfg.net
        actual = {
            "action_dim": int(net_cfg.action_dim),
            "action_injection_mode": str(net_cfg.action_injection_mode),
            "num_action_per_chunk": int(net_cfg.num_action_per_chunk),
            "min_num_conditional_frames": int(model_cfg.min_num_conditional_frames),
        }
        expected = {
            "action_dim": _ENCODED_ACTION_DIM,
            "action_injection_mode": "adaln",
            "num_action_per_chunk": _ACTION_CHUNK,
            "min_num_conditional_frames": 1,
        }
        if actual != expected:
            raise ValueError(
                f"DreamDojo checkpoint/config contract mismatch: {actual} != {expected}"
            )
        if bool(self.cfg.get("require_cudnn_deterministic", False)):
            cudnn = {
                "benchmark": bool(torch.backends.cudnn.benchmark),
                "deterministic": bool(torch.backends.cudnn.deterministic),
            }
            if cudnn != {"benchmark": False, "deterministic": True}:
                raise RuntimeError(
                    "DreamDojo pipeline reset the required cuDNN runtime flags: "
                    f"{cudnn}"
                )

    @property
    def info_logging_keys(self):
        return ["return", "success_once", "episode_len"]

    def update_reset_state_ids(self):
        num_groups = self.num_envs // self.group_size
        if self._active_reset_state_ids is None:
            reset_state_ids = self._generator.integers(
                low=0,
                high=_RESET_STATE_COUNT,
                size=num_groups,
            )
        else:
            reset_state_ids = self._generator.choice(
                self._active_reset_state_ids,
                size=num_groups,
            )
        self.reset_state_ids = np.repeat(
            reset_state_ids,
            self.group_size,
        )
        self.reset_episode_ids = np.asarray(
            [
                self.dataset.episode_for_reset_state(int(reset_state_id))
                for reset_state_id in self.reset_state_ids
            ],
            dtype=np.int64,
        )
        self.routed_reset_identity_verified.fill(False)
        self.routed_reset_identity_reset_state_ids.fill(-1)

    def set_rollout_reset_state_id(self, reset_state_id: int) -> dict[str, int]:
        if type(reset_state_id) is not int:
            raise ValueError("rollout reset-state ID must be an integer")
        if not 0 <= reset_state_id < _RESET_STATE_COUNT:
            raise ValueError(
                f"rollout reset-state ID {reset_state_id} is not in "
                f"[0, {_RESET_STATE_COUNT})"
            )
        if (
            self._active_task_ids is not None
            and reset_state_id // _STATES_PER_TASK not in self._active_task_ids
        ):
            raise ValueError(
                f"rollout reset-state ID {reset_state_id} is outside task_id_filter"
            )
        if not bool(self.cfg.get("use_fixed_reset_state_ids", False)):
            raise RuntimeError("rollout reset-state routing requires fixed reset IDs")
        episode_index = self.dataset.episode_for_reset_state(reset_state_id)
        self.reset_state_ids.fill(reset_state_id)
        self.reset_episode_ids.fill(episode_index)
        self.routed_reset_identity_verified.fill(False)
        self.routed_reset_identity_reset_state_ids.fill(-1)
        return {
            "reset_state_id": reset_state_id,
            "task_id": reset_state_id // _STATES_PER_TASK,
            "trajectory_count": self.num_envs,
        }

    def _policy_obs(self) -> dict[str, Any]:
        if self.current_composite is None:
            raise RuntimeError("DreamDojo environment must be reset before use")
        obs = {
            "main_images": torch.from_numpy(
                self.current_composite[:, :, :_VIEW_WIDTH].copy()
            ),
            "wrist_images": torch.from_numpy(
                self.current_composite[:, :, _VIEW_WIDTH:].copy()
            ),
            "states": torch.from_numpy(self.current_state.copy()),
            "task_descriptions": list(self.task_descriptions),
        }
        obs.update(self._action_rng_identity_obs())
        return obs

    def _action_rng_identity_obs(self) -> dict[str, torch.Tensor]:
        if not bool(self.cfg.get("emit_policy_rng_identity", False)):
            return {}
        if np.any(self._action_rng_episode_indices < 0):
            raise RuntimeError("N2 action RNG identity requires a completed reset")
        trajectory_slots = self.seed_offset * self.num_envs + np.arange(
            self.num_envs, dtype=np.int64
        )
        return {
            "__n2_action_rng_task_id": torch.from_numpy(self.task_ids.copy()),
            "__n2_action_rng_init_state_id": torch.from_numpy(
                self.init_state_ids.copy()
            ),
            "__n2_action_rng_chunk_index": torch.full(
                (self.num_envs,), self._chunk_index, dtype=torch.int64
            ),
            "__n2_action_rng_trajectory_slot": torch.from_numpy(trajectory_slots),
            "__n2_action_rng_episode_index": torch.from_numpy(
                self._action_rng_episode_indices.copy()
            ),
        }

    def reset(
        self,
        *,
        seed: Optional[Union[int, list[int]]] = None,
        options: Optional[dict] = None,
        reset_state_ids=None,
    ):
        initial_composites: np.ndarray | None = None
        if options is not None:
            if not isinstance(options, Mapping):
                raise TypeError("DreamDojo reset options must be a mapping")
            if not bool(self.cfg.get("use_fixed_reset_state_ids", False)):
                raise RuntimeError(
                    "lossless paired reset requires fixed reset-state IDs"
                )
            if set(options) != {"initial_front", "initial_wrist"}:
                raise ValueError(
                    "DreamDojo reset options must contain exactly "
                    "initial_front and initial_wrist"
                )
            initial_front = np.asarray(options["initial_front"])
            initial_wrist = np.asarray(options["initial_wrist"])
            expected_shape = (self.num_envs, _HEIGHT, _VIEW_WIDTH, 3)
            for name, image in (
                ("initial_front", initial_front),
                ("initial_wrist", initial_wrist),
            ):
                if image.shape != expected_shape or image.dtype != np.uint8:
                    raise ValueError(
                        f"DreamDojo {name} must be uint8 with shape {expected_shape}"
                    )
            initial_composites = np.concatenate(
                (initial_front, initial_wrist), axis=2
            ).copy(order="C")
        self.onload()
        if seed is not None:
            selected_seed = seed[0] if isinstance(seed, list) else seed
            self._generator = np.random.default_rng(int(selected_seed))
        if reset_state_ids is not None:
            selected = np.asarray(reset_state_ids, dtype=np.int64)
            if selected.shape != (self.num_envs,):
                raise ValueError("reset_state_ids must have one ID per environment")
            if ((selected < 0) | (selected >= _RESET_STATE_COUNT)).any():
                raise ValueError("reset_state_ids contain an out-of-range ID")
            if self._active_task_ids is not None and not np.isin(
                selected // _STATES_PER_TASK,
                self._active_task_ids,
            ).all():
                raise ValueError("reset_state_ids contain an ID outside task_id_filter")
            self.reset_state_ids = selected
            self.reset_episode_ids = np.asarray(
                [
                    self.dataset.episode_for_reset_state(int(reset_state_id))
                    for reset_state_id in selected
                ],
                dtype=np.int64,
            )

        composites = []
        for lane, episode_index in enumerate(self.reset_episode_ids):
            if initial_composites is None:
                sample = self.dataset.load(int(episode_index))
            else:
                load_identity = getattr(self.dataset, "load_identity", None)
                if not callable(load_identity):
                    raise TypeError(
                        "lossless paired reset requires dataset.load_identity"
                    )
                sample = load_identity(int(episode_index))
            reset_state_id = int(self.reset_state_ids[lane])
            expected_task_id = reset_state_id // _STATES_PER_TASK
            expected_init_state_id = reset_state_id % _STATES_PER_TASK
            if (
                int(sample["task_id"]) != expected_task_id
                or int(sample["init_state_id"]) != expected_init_state_id
            ):
                raise RuntimeError(
                    "routed DreamDojo reset identity mismatch: "
                    f"reset_state_id={reset_state_id} episode={episode_index} "
                    f"observed={sample['task_id']}/{sample['init_state_id']}"
                )
            if initial_composites is None:
                composite = np.concatenate([sample["front"], sample["wrist"]], axis=1)
            else:
                composite = initial_composites[lane]
            composites.append(composite)
            self.task_descriptions[lane] = sample["prompt"]
            self.task_ids[lane] = sample["task_id"]
            self.init_state_ids[lane] = sample["init_state_id"]
            self.routed_reset_identity_verified[lane] = True
            self.routed_reset_identity_reset_state_ids[lane] = reset_state_id
        self.current_composite = np.stack(composites).astype(np.uint8, copy=False)
        self.current_state.fill(0)
        self._rm_initial_front = self.current_composite[:, :, :_VIEW_WIDTH].copy()
        self._rm_initial_wrist = self.current_composite[:, :, _VIEW_WIDTH:].copy()
        trajectory_shape = (
            self.num_envs,
            _RM_TRAJECTORY_FRAMES,
            _HEIGHT,
            _VIEW_WIDTH,
            3,
        )
        action_shape = (self.num_envs, _RM_TRAJECTORY_FRAMES, _RAW_ACTION_DIM)
        self._rm_front_trajectory = np.empty(trajectory_shape, dtype=np.uint8)
        self._rm_wrist_trajectory = np.empty_like(self._rm_front_trajectory)
        self._rm_actions = (
            np.zeros(action_shape, dtype=np.float32)
            if initial_composites is not None
            else np.empty(action_shape, dtype=np.float32)
        )
        self._rm_frame_count = 0
        self._chunk_index = 0
        if bool(self.cfg.get("emit_policy_rng_identity", False)):
            self._action_rng_episode_indices += 1
        self._reset_metrics()
        self._is_start = False
        return self._policy_obs(), self._infos()

    def _infos(self) -> dict[str, Any]:
        return {
            "episode": {
                "return": torch.zeros(self.num_envs, dtype=torch.float32),
                "success_once": torch.zeros(self.num_envs, dtype=torch.bool),
                "episode_len": torch.full(
                    (self.num_envs,), int(self.elapsed_steps), dtype=torch.int64
                ),
            },
            "reset_state_id": torch.from_numpy(self.reset_state_ids.copy()),
            "task_id": torch.from_numpy(self.task_ids.copy()),
            "init_state_id": torch.from_numpy(self.init_state_ids.copy()),
        }

    @staticmethod
    def _encode_actions(raw_actions: np.ndarray, valid_count: int) -> np.ndarray:
        from groot_dreams.data.panda_action import (
            PANDA_ACTION_CONTRACT_VERSION,
            PANDA_ACTION_DIM,
            PANDA_ACTION_SLICE,
            encode_panda_actions,
        )

        if PANDA_ACTION_CONTRACT_VERSION != "n2-libero-sim-osc-command-v1":
            raise RuntimeError(
                f"unexpected Panda action contract: {PANDA_ACTION_CONTRACT_VERSION}"
            )
        if PANDA_ACTION_DIM != _ENCODED_ACTION_DIM or PANDA_ACTION_SLICE != slice(
            169, 176
        ):
            raise RuntimeError("unexpected Panda 7D-to-384D action layout")

        encoded = np.zeros((_ACTION_CHUNK, _ENCODED_ACTION_DIM), dtype=np.float32)
        valid_encoded = encode_panda_actions(raw_actions[:valid_count])
        if (
            valid_encoded.shape != (valid_count, _ENCODED_ACTION_DIM)
            or valid_encoded.dtype != np.float32
            or not np.isfinite(valid_encoded).all()
        ):
            raise RuntimeError("Panda action encoder returned an invalid tensor")
        encoded[:valid_count] = valid_encoded
        return encoded

    def _generate_lane(
        self, lane: int, raw_actions: np.ndarray, valid_count: int
    ) -> np.ndarray:
        assert self.current_composite is not None
        video_input = torch.zeros(
            (1, 3, _MODEL_FRAMES, _HEIGHT, _JOINED_WIDTH), dtype=torch.uint8
        )
        video_input[0, :, 0] = torch.from_numpy(
            self.current_composite[lane].copy()
        ).permute(2, 0, 1)
        episode_id = int(self.reset_episode_ids[lane])
        start_frame = 0
        seed_schedule = str(self.cfg.get("wm_seed_schedule", "identity_hash"))
        if seed_schedule == "identity_hash":
            seed = _wm_forward_seed(
                int(self.cfg.seed),
                f"ep{episode_id:06d}_sf{start_frame:06d}",
                episode_id,
                start_frame,
                self._chunk_index,
            )
        elif seed_schedule == "offline_val_position":
            seed = _offline_val_forward_seed(
                int(self.cfg.wm_seed_base),
                episode_id,
                int(self.cfg.reset_episode_start),
                self._chunk_index,
            )
        else:
            raise ValueError(f"unsupported DreamDojo WM seed schedule: {seed_schedule}")
        with torch.inference_mode():
            generated = self.pipeline.generate_vid2world(
                prompt="",
                negative_prompt="",
                input_path=video_input,
                action=torch.from_numpy(self._encode_actions(raw_actions, valid_count)),
                guidance=0,
                num_video_frames=_MODEL_FRAMES,
                num_latent_conditional_frames=1,
                resolution="none",
                seed=seed,
                num_steps=int(self.cfg.num_sampling_steps),
                fps=float(self.cfg.fps),
            )
        if isinstance(generated, tuple):
            raise TypeError("action-only DreamDojo unexpectedly returned state")
        if tuple(generated.shape) != (1, 3, _MODEL_FRAMES, _HEIGHT, _JOINED_WIDTH):
            raise ValueError(
                f"unexpected DreamDojo output shape: {tuple(generated.shape)}"
            )
        if (
            not torch.is_floating_point(generated)
            or not torch.isfinite(generated).all()
        ):
            raise ValueError("DreamDojo output must be finite floating-point video")
        frames = (
            ((generated[0].float() + 1.0) / 2.0)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .to(torch.uint8)
            .permute(1, 2, 3, 0)
            .cpu()
            .numpy()
        )
        return np.ascontiguousarray(frames[1:])

    def _reward_payload(self, predictions: np.ndarray, valid_count: int):
        if self._rm_front_trajectory is None or self._rm_wrist_trajectory is None:
            raise RuntimeError("DreamDojo environment must be reset before stepping")
        old_count = self._rm_frame_count
        new_count = old_count + valid_count
        if new_count > _RM_TRAJECTORY_FRAMES:
            raise RuntimeError(
                f"RM trajectory overflow: {new_count} > {_RM_TRAJECTORY_FRAMES}"
            )
        valid_predictions = predictions[:, :valid_count]
        expected_shape = (
            self.num_envs,
            valid_count,
            _HEIGHT,
            _JOINED_WIDTH,
            3,
        )
        if valid_predictions.shape != expected_shape:
            raise RuntimeError(
                f"invalid DreamDojo predictions: {valid_predictions.shape} != "
                f"{expected_shape}"
            )
        self._rm_front_trajectory[:, old_count:new_count] = valid_predictions[
            :, :, :, :_VIEW_WIDTH
        ]
        self._rm_wrist_trajectory[:, old_count:new_count] = valid_predictions[
            :, :, :, _VIEW_WIDTH:
        ]
        self._rm_frame_count = new_count
        replicas = np.arange(self.num_envs, dtype=np.int64)
        tokens = (
            np.int64(self.seed_offset) * np.int64(1 << 40)
            + self.reset_state_ids.astype(np.int64) * np.int64(1 << 8)
            + replicas
        )
        payload = {
            "rm_episode_token": torch.from_numpy(tokens),
            "rm_task_id": torch.from_numpy(self.task_ids.copy()),
            "rm_init_state_id": torch.from_numpy(self.init_state_ids.copy()),
            "rm_reset_state_id": torch.from_numpy(self.reset_state_ids.copy()),
            "rm_reset_episode_id": torch.from_numpy(self.reset_episode_ids.copy()),
            "rm_env_worker_rank": torch.full(
                (self.num_envs,), self.seed_offset, dtype=torch.int64
            ),
            "rm_replica": torch.from_numpy(replicas),
            "rm_trajectory_complete": torch.full(
                (self.num_envs,), new_count == _RM_TRAJECTORY_FRAMES, dtype=torch.bool
            ),
        }
        if new_count == _RM_TRAJECTORY_FRAMES:
            if (
                self._rm_initial_front is None
                or self._rm_initial_wrist is None
                or self._rm_actions is None
            ):
                raise RuntimeError("DreamDojo artifact trajectory state is incomplete")
            payload.update(
                {
                    "rm_initial_front": torch.from_numpy(self._rm_initial_front),
                    "rm_initial_wrist": torch.from_numpy(self._rm_initial_wrist),
                    "rm_front_trajectory": torch.from_numpy(self._rm_front_trajectory),
                    "rm_wrist_trajectory": torch.from_numpy(self._rm_wrist_trajectory),
                    "rm_actions": torch.from_numpy(self._rm_actions),
                }
            )
        return payload

    def chunk_step(self, actions):
        raw = (
            actions.detach().cpu().numpy()
            if isinstance(actions, torch.Tensor)
            else np.asarray(actions)
        )
        expected_shape = (self.num_envs, _ACTION_CHUNK, _RAW_ACTION_DIM)
        if raw.shape != expected_shape:
            raise ValueError(
                f"DreamDojo actions must have shape {expected_shape}, got {raw.shape}"
            )
        if not np.isfinite(raw).all():
            raise ValueError("DreamDojo actions must be finite")
        raw = raw.astype(np.float32, copy=False)
        remaining = self.max_action_transitions - int(self.elapsed_steps)
        valid_count = min(_ACTION_CHUNK, remaining)
        if valid_count <= 0:
            raise RuntimeError("DreamDojo episode has no action transitions left")
        if self._rm_actions is None:
            raise RuntimeError("DreamDojo environment must be reset before stepping")
        action_start = int(self.elapsed_steps)
        self._rm_actions[:, action_start : action_start + valid_count] = raw[
            :, :valid_count
        ]

        predictions = np.stack(
            [
                self._generate_lane(lane, raw[lane], valid_count)
                for lane in range(self.num_envs)
            ]
        )
        assert self.current_composite is not None
        self.current_composite = predictions[:, valid_count - 1].copy()
        reward_payload = self._reward_payload(predictions, valid_count)
        self.elapsed_steps = int(self.elapsed_steps) + valid_count
        self._chunk_index += 1

        rewards = torch.zeros((self.num_envs, _ACTION_CHUNK), dtype=torch.float32)
        terminations = torch.zeros((self.num_envs, _ACTION_CHUNK), dtype=torch.bool)
        truncations = torch.zeros_like(terminations)
        if int(self.elapsed_steps) >= self.max_action_transitions:
            truncations[:, valid_count - 1] = True

        obs = self._policy_obs()
        obs.update(reward_payload)
        infos = self._infos()
        return [obs], rewards, terminations, truncations, [infos]

    def step(self, actions):
        raise NotImplementedError("DreamDojoPandaEnv supports chunk_step only")

    def offload(self):
        """Move the DreamDojo model and fixed prompt embedding to CPU once."""
        if self._is_offloaded:
            return
        self.pipeline.model.to("cpu")
        text_encoder = getattr(self.pipeline.model, "text_encoder", None)
        embedding = getattr(text_encoder, "embedding", None)
        if isinstance(embedding, torch.Tensor):
            text_encoder.embedding = embedding.to("cpu")
        self._clear_accelerator_cache()
        self._is_offloaded = True
        allocated, reserved = self._cuda_memory_bytes()
        logger.info(
            "DREAMDOJO_RESIDENCY state=cpu allocated_bytes=%d reserved_bytes=%d",
            allocated,
            reserved,
        )

    def onload(self):
        """Move the DreamDojo model and fixed prompt embedding to the worker GPU."""
        if not self._is_offloaded:
            return
        self.pipeline.model.to(self.device)
        text_encoder = getattr(self.pipeline.model, "text_encoder", None)
        embedding = getattr(text_encoder, "embedding", None)
        if isinstance(embedding, torch.Tensor):
            text_encoder.embedding = embedding.to(self.device)
        self._is_offloaded = False
        allocated, reserved = self._cuda_memory_bytes()
        logger.info(
            "DREAMDOJO_RESIDENCY state=gpu allocated_bytes=%d reserved_bytes=%d",
            allocated,
            reserved,
        )

    def _cuda_memory_bytes(self) -> tuple[int, int]:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return 0, 0
        return (
            int(torch.cuda.memory_allocated(self.device)),
            int(torch.cuda.memory_reserved(self.device)),
        )

    def close(self):
        cleanup = getattr(self.pipeline, "cleanup", None)
        if callable(cleanup):
            cleanup()
