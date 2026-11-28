# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""YAM state-free N2 rollouts inside a local DreamDojo world model."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np
import torch

from rlinf.envs.world_model.base_world_env import BaseWorldEnv
from rlinf.envs.world_model.dreamdojo_checkpoint import (
    single_file_checkpoint_contract,
)
from rlinf.envs.world_model.yam_state_free_rollout import (
    YAM_ACTION_DIM,
    YAM_ACTION_HISTORY_LENGTH,
    YAM_ACTION_ORDER,
    YAM_COMMITTED_ACTIONS,
    YAM_DOJO_CONDITION_OFFSETS,
    YAM_DOJO_FUTURE_ACTIONS,
    YAM_DOJO_INTERVAL,
    YAM_DOJO_PREDICTION_OFFSETS,
    YAM_MAX_NATIVE_FRAME,
    YAM_N2_VISUAL_OFFSETS,
    YAM_POLICY_PLAN_LENGTH,
    YamStateFreeRollout,
    compose_yam_views,
)

logger = logging.getLogger(__name__)

_SOURCE_ANCHOR = 24
_FRAME_HEIGHT = 240
_FRAME_WIDTH = 320
_COMPOSITE_HEIGHT = 480
_COMPOSITE_WIDTH = 640
_NATIVE_FPS = 30
_RM_NATIVE_FRAME_INTERVAL = 4
_RM_TRAJECTORY_FRAMES = YAM_MAX_NATIVE_FRAME // _RM_NATIVE_FRAME_INTERVAL + 1
_ACTION_SLICES = ((32, 33), (33, 34), (34, 40), (40, 46))
_CAMERA_KEYS = {
    "top": "observation.images.top_camera-images-rgb_320_240",
    "right": "observation.images.right_camera-images-rgb_320_240",
    "left": "observation.images.left_camera-images-rgb_320_240",
    "bottom": "observation.images.bottom_camera-images-rgb_320_240",
}
_REQUIRED_HISTORY_OFFSETS = tuple(
    sorted(set(YAM_N2_VISUAL_OFFSETS) | set(YAM_DOJO_CONDITION_OFFSETS))
)


@contextmanager
def _working_directory(path: Path):
    """Temporarily satisfy DreamDojo's repository-relative metadata paths."""
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _generate_with_empty_negative_prompt(generate, *args, **kwargs):
    """Keep fixed-empty-text YAM checkpoints on their trained CFG prompt."""
    kwargs["negative_prompt"] = ""
    return generate(*args, **kwargs)


@contextmanager
def _skip_initial_checkpoint_load(video2world_module):
    """Construct DreamDojo normally while deferring weight installation."""
    original = video2world_module.load_model_from_checkpoint

    def load_without_weights(*args, **kwargs):
        kwargs["skip_load_model"] = True
        return original(*args, **kwargs)

    video2world_module.load_model_from_checkpoint = load_without_weights
    try:
        yield
    finally:
        video2world_module.load_model_from_checkpoint = original


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read YAM metadata: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"YAM metadata must contain one object: {path}")
    return payload


def _json_lines(path: Path) -> list[dict[str, Any]]:
    records = []
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(
                        f"YAM JSONL row {line_number} is not an object: {path}"
                    )
                records.append(payload)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"could not read YAM JSONL metadata: {path}") from error
    return records


def _decode_video_frames(
    path: Path, frame_indices: tuple[int, ...]
) -> dict[int, np.ndarray]:
    """Decode selected frame indices from one H264 LeRobot video."""
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required to decode YAM reset history") from error

    wanted = set(frame_indices)
    decoded: dict[int, np.ndarray] = {}
    try:
        with av.open(str(path)) as container:
            if len(container.streams.video) != 1:
                raise ValueError(f"YAM reset video must have one video stream: {path}")
            stream = container.streams.video[0]
            codec_name = str(stream.codec_context.name).lower()
            if codec_name not in {"h264", "avc1"}:
                raise ValueError(f"YAM reset video must use H264, got {codec_name}")
            rate = stream.average_rate
            if rate is None or abs(float(rate) - _NATIVE_FPS) > 1e-6:
                raise ValueError(f"YAM reset video must be 30 FPS: {path}")
            for index, frame in enumerate(container.decode(video=0)):
                if index in wanted:
                    pixels = frame.to_ndarray(format="rgb24")
                    expected_shape = (_FRAME_HEIGHT, _FRAME_WIDTH, 3)
                    if pixels.shape != expected_shape or pixels.dtype != np.uint8:
                        raise ValueError(
                            "YAM reset frame has invalid pixels "
                            f"{pixels.shape}/{pixels.dtype}"
                        )
                    decoded[index] = pixels
                if len(decoded) == len(wanted):
                    break
    except OSError as error:
        raise ValueError(f"could not decode YAM reset video: {path}") from error
    missing = sorted(wanted - set(decoded))
    if missing:
        raise ValueError(f"YAM reset video is missing frame indices {missing}: {path}")
    return decoded


@dataclass(frozen=True)
class YamTrainHistory:
    """One real dataset history rebased so its source anchor is rollout zero."""

    episode_index: int
    task_id: int
    task_description: str
    source_anchor: int
    frame_history: Mapping[int, np.ndarray]
    action_history: np.ndarray
    source_split_index: int = 0


class YamTrainHistoryDataset:
    """Read exact early-frame histories from one fixed YAM LeRobot split."""

    def __init__(
        self,
        root: str | Path,
        episode_start: int,
        episode_end: int,
        expected_manifest_sha256: str,
        *,
        cache_size: int = 2,
    ) -> None:
        self.root = Path(root).resolve()
        self.meta_root = self.root / "meta"
        episodes_path = self.meta_root / "episodes.jsonl"
        observed_sha256 = _sha256_file(episodes_path)
        if observed_sha256 != str(expected_manifest_sha256):
            raise ValueError(
                "YAM dataset split manifest SHA256 mismatch: "
                f"{observed_sha256} != {expected_manifest_sha256}"
            )

        self.info = _json_object(self.meta_root / "info.json")
        if (
            self.info.get("codebase_version") != "v2.1"
            or int(self.info.get("chunks_size", 0)) != 1000
            or float(self.info.get("fps", 0)) != _NATIVE_FPS
        ):
            raise ValueError("YAM dataset split must be LeRobot v2.1 at 30 FPS")
        self._validate_modality(_json_object(self.meta_root / "modality.json"))

        episodes = _json_lines(episodes_path)
        episode_ids = [int(record.get("episode_index", -1)) for record in episodes]
        if (
            any(episode_index < 0 for episode_index in episode_ids)
            or episode_ids != sorted(set(episode_ids))
        ):
            raise ValueError("YAM dataset episode IDs must be unique and ordered")
        start = int(episode_start)
        end = int(episode_end)
        if not 0 <= start < end <= len(episodes):
            raise ValueError("YAM reset episode range is outside the dataset split")
        if any(
            int(record.get("length", 0)) <= _SOURCE_ANCHOR
            for record in episodes[start:end]
        ):
            raise ValueError(
                "YAM reset episodes must contain the complete real history"
            )
        self.episodes = {
            episode_index: record
            for episode_index, record in zip(episode_ids, episodes, strict=True)
        }
        self.episode_ids = tuple(episode_ids[start:end])
        self._selected_episode_ids = set(self.episode_ids)
        self.episode_start = start
        self.episode_end = end

        task_records = _json_lines(self.meta_root / "tasks.jsonl")
        self.task_ids = {
            str(record["task"]): int(record["task_index"])
            for record in task_records
            if str(record.get("task", ""))
        }
        self.cache_size = int(cache_size)
        if self.cache_size < 0:
            raise ValueError("YAM reset cache_size must be non-negative")
        self._cache: OrderedDict[int, YamTrainHistory] = OrderedDict()

    @staticmethod
    def _validate_modality(modality: Mapping[str, Any]) -> None:
        expected = {
            "gripper_pos_action_left": (32, 33),
            "gripper_pos_action_right": (33, 34),
            "joint_pos_action_left": (34, 40),
            "joint_pos_action_right": (40, 46),
        }
        action = modality.get("action", {})
        actual = {
            key: (int(action[key]["start"]), int(action[key]["end"]))
            for key in expected
            if key in action
        }
        if actual != expected:
            raise ValueError(
                f"YAM action modality slices differ: {actual} != {expected}"
            )
        video_keys = {
            value.get("original_key")
            for value in modality.get("video", {}).values()
            if isinstance(value, Mapping)
        }
        if not set(_CAMERA_KEYS.values()).issubset(video_keys):
            raise ValueError("YAM dataset split is missing canonical 320x240 views")

    def __len__(self) -> int:
        return len(self.episode_ids)

    def load(self, episode_index: int) -> YamTrainHistory:
        """Load one source-anchor history with real frames and real actions."""
        episode_index = int(episode_index)
        if episode_index not in self._selected_episode_ids:
            raise ValueError(
                f"YAM reset episode is outside configured range: {episode_index}"
            )
        cached = self._cache.pop(episode_index, None)
        if cached is not None:
            self._cache[episode_index] = cached
            return cached

        record = self.episodes[episode_index]
        tasks = record.get("tasks")
        if (
            not isinstance(tasks, list)
            or len(tasks) != 1
            or str(tasks[0]) not in self.task_ids
        ):
            raise ValueError(
                f"YAM reset episode has invalid task identity: {episode_index}"
            )
        task_description = str(tasks[0])

        absolute_indices = tuple(
            _SOURCE_ANCHOR + offset for offset in _REQUIRED_HISTORY_OFFSETS
        )
        chunk = episode_index // int(self.info["chunks_size"])
        views = {}
        for view_name, video_key in _CAMERA_KEYS.items():
            video_path = (
                self.root
                / "videos"
                / f"chunk-{chunk:03d}"
                / video_key
                / f"episode_{episode_index:06d}.mp4"
            )
            views[view_name] = _decode_video_frames(video_path, absolute_indices)

        frame_history = {
            offset: compose_yam_views(
                views["top"][_SOURCE_ANCHOR + offset],
                views["right"][_SOURCE_ANCHOR + offset],
                views["left"][_SOURCE_ANCHOR + offset],
                views["bottom"][_SOURCE_ANCHOR + offset],
            )
            for offset in _REQUIRED_HISTORY_OFFSETS
        }
        action_history = self._load_action_history(episode_index, chunk)
        sample = YamTrainHistory(
            episode_index=episode_index,
            task_id=self.task_ids[task_description],
            task_description=task_description,
            source_anchor=_SOURCE_ANCHOR,
            frame_history=frame_history,
            action_history=action_history,
        )
        if self.cache_size:
            self._cache[episode_index] = sample
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return sample

    def _load_action_history(self, episode_index: int, chunk: int) -> np.ndarray:
        try:
            import pyarrow.parquet as pq
        except ImportError as error:
            raise RuntimeError(
                "pyarrow is required to read YAM reset actions"
            ) from error
        data_path = (
            self.root
            / "data"
            / f"chunk-{chunk:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )
        table = pq.read_table(data_path, columns=["action", "frame_index"])
        frame_indices = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
        expected = np.arange(len(frame_indices), dtype=np.int64)
        if not np.array_equal(frame_indices, expected):
            raise ValueError(
                f"YAM parquet frame indices are not contiguous: {data_path}"
            )
        rows = table["action"].to_pylist()
        start = _SOURCE_ANCHOR - YAM_ACTION_HISTORY_LENGTH + 1
        selected = np.asarray(rows[start : _SOURCE_ANCHOR + 1], dtype=np.float64)
        if selected.ndim != 2 or selected.shape[1] < _ACTION_SLICES[-1][1]:
            raise ValueError(
                f"YAM action column has an invalid shape: {selected.shape}"
            )
        history = np.concatenate(
            [selected[:, start:end] for start, end in _ACTION_SLICES], axis=1
        ).astype(np.float32)
        if history.shape != (YAM_ACTION_HISTORY_LENGTH, YAM_ACTION_DIM):
            raise ValueError(
                f"YAM reset action history has invalid shape {history.shape}"
            )
        if not np.isfinite(history).all():
            raise ValueError("YAM reset action history contains non-finite values")
        return history


class YamTrainHistoryPool:
    """Give multiple immutable dataset splits one collision-free reset ID space."""

    def __init__(
        self,
        sources: list[tuple[str, YamTrainHistoryDataset]],
    ) -> None:
        if not sources:
            raise ValueError("YAM reset pool must contain at least one dataset split")
        names = [str(name) for name, _ in sources]
        if any(not name for name in names) or len(set(names)) != len(names):
            raise ValueError("YAM reset pool split names must be non-empty and unique")

        expected_tasks = sources[0][1].task_ids
        if any(dataset.task_ids != expected_tasks for _, dataset in sources[1:]):
            raise ValueError("YAM reset pool task identities differ across splits")

        self.source_names = tuple(names)
        self._entries = tuple(
            (split_index, dataset, episode_index)
            for split_index, (_, dataset) in enumerate(sources)
            for episode_index in dataset.episode_ids
        )
        self.episode_ids = tuple(range(len(self._entries)))
        logger.info(
            "YAM_RESET_POOL size=%d sources=%s",
            len(self._entries),
            ",".join(
                f"{name}:{len(dataset)}" for name, dataset in sources
            ),
        )

    def __len__(self) -> int:
        return len(self._entries)

    def load(self, reset_pool_index: int) -> YamTrainHistory:
        reset_pool_index = int(reset_pool_index)
        if not 0 <= reset_pool_index < len(self._entries):
            raise ValueError(
                f"YAM reset pool index is out of range: {reset_pool_index}"
            )
        split_index, dataset, episode_index = self._entries[reset_pool_index]
        return replace(
            dataset.load(episode_index),
            source_split_index=split_index,
        )


class DreamDojoYamEnv(BaseWorldEnv):
    """Own one YAM DreamDojo pipeline and the exact 48/24/20 timeline."""

    def __init__(
        self,
        cfg,
        num_envs: int,
        seed_offset: int,
        total_num_processes: int,
        worker_info=None,
        record_metrics: bool = True,
    ) -> None:
        self.seed_offset = int(seed_offset)
        self.max_native_frame = int(cfg.max_native_frame)
        self._validate_env_config(cfg)
        self.group_size = int(cfg.get("group_size", 1))
        if self.group_size <= 0 or int(num_envs) % self.group_size:
            raise ValueError(
                "YAM DreamDojo num_envs must be divisible by a positive group_size"
            )
        self.num_group = int(num_envs) // self.group_size
        self._reset_round = -1
        self._is_offloaded = False
        super().__init__(
            cfg,
            int(num_envs),
            self.seed_offset,
            int(total_num_processes),
            worker_info,
            record_metrics,
        )
        self.api = self._build_api()
        self._validate_api_contract()
        self.rollouts: list[YamStateFreeRollout] = []
        self._video_frames: np.ndarray | None = None
        self._rm_mosaic_trajectory: np.ndarray | None = None
        self._rm_frame_count = 0
        self.task_descriptions = [""] * self.num_envs
        self.task_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.reset_episode_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.source_episode_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.source_split_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.source_anchors = np.full(self.num_envs, _SOURCE_ANCHOR, dtype=np.int64)
        self._chunk_index = 0
        self._batch_inference_logged = False
        self.update_reset_state_ids()

    @staticmethod
    def _validate_env_config(cfg) -> None:
        expected = {
            "fps": _NATIVE_FPS,
            "policy_plan_horizon": YAM_POLICY_PLAN_LENGTH,
            "wm_control_horizon": YAM_DOJO_FUTURE_ACTIONS,
            "execution_horizon": YAM_COMMITTED_ACTIONS,
            "source_anchor": _SOURCE_ANCHOR,
        }
        actual = {key: int(cfg.get(key)) for key in expected}
        if actual != expected:
            raise ValueError(
                f"YAM DreamDojo env contract differs: {actual} != {expected}"
            )
        if bool(cfg.auto_reset):
            raise ValueError("YAM DreamDojo requires auto_reset=false")
        reward_source = str(cfg.reward_source)
        if reward_source not in {
            "deterministic_random_placeholder",
            "yam_pickpen_max_window_probability_v3",
        }:
            raise ValueError(f"unsupported YAM DreamDojo reward source: {reward_source}")
        max_native_frame = int(cfg.max_native_frame)
        if max_native_frame not in {60, 600}:
            raise ValueError("YAM DreamDojo max_native_frame must be 60 or 600")
        if (
            reward_source == "yam_pickpen_max_window_probability_v3"
            and max_native_frame != YAM_MAX_NATIVE_FRAME
        ):
            raise ValueError("YAM v3 reward requires the complete 600-frame rollout")
        replans = max_native_frame // YAM_COMMITTED_ACTIONS
        allocated_steps = replans * YAM_POLICY_PLAN_LENGTH
        for key in ("max_episode_steps", "max_steps_per_rollout_epoch"):
            if int(cfg.get(key)) != allocated_steps:
                raise ValueError(f"YAM DreamDojo {key} must be {allocated_steps}")

    def _build_dataset(
        self, cfg
    ) -> YamTrainHistoryDataset | YamTrainHistoryPool:
        cache_size = int(cfg.get("reset_cache_size", 2))
        reset_sources = cfg.get("reset_sources", None)
        if reset_sources is None:
            dataset: YamTrainHistoryDataset | YamTrainHistoryPool = (
                YamTrainHistoryDataset(
                    cfg.dataset_root,
                    int(cfg.reset_episode_start),
                    int(cfg.reset_episode_end),
                    str(cfg.reset_split_manifest_sha256),
                    cache_size=cache_size,
                )
            )
        else:
            dataset = YamTrainHistoryPool(
                [
                    (
                        str(source.name),
                        YamTrainHistoryDataset(
                            source.dataset_root,
                            int(source.episode_start),
                            int(source.episode_end),
                            str(source.manifest_sha256),
                            cache_size=cache_size,
                        ),
                    )
                    for source in reset_sources
                ]
            )
        expected_size = cfg.get("reset_pool_size", None)
        if expected_size is not None and len(dataset) != int(expected_size):
            raise ValueError(
                f"YAM reset pool size {len(dataset)} != {int(expected_size)}"
            )
        return dataset

    def _build_api(self):
        import api as dreamdojo_api

        source_root = Path(dreamdojo_api.__file__).resolve().parent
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
        logger.info(
            "DREAMDOJO_YAM_IMPORT_PROVENANCE root=%s commit=%s",
            source_root,
            actual_commit,
        )
        stats_path = self.cfg.get("stats_path", None)
        if stats_path is None:
            stats_path = source_root / "shared_meta/YAM_umi_stats.json"
        checkpoint_path = str(self.cfg.checkpoint_path)
        single_file = single_file_checkpoint_contract(checkpoint_path)
        with _working_directory(source_root):
            api_kwargs = {
                "experiment_name": str(self.cfg.experiment),
                "ckpt_path": checkpoint_path,
                "config_file": str(self.cfg.config_file),
                "stats_path": stats_path,
                "num_sampling_step": int(self.cfg.num_sampling_steps),
                "timestep_interval": YAM_DOJO_INTERVAL,
            }
            if single_file is None:
                api = dreamdojo_api.DreamDojoAPI(**api_kwargs)
            else:
                from cosmos_predict2._src.predict2.inference import video2world

                with _skip_initial_checkpoint_load(video2world):
                    api = dreamdojo_api.DreamDojoAPI(**api_kwargs)
                from cosmos_predict2._src.predict2.utils.model_loader import (
                    load_model_state_dict_from_single_file,
                )

                load_model_state_dict_from_single_file(
                    api.video2world.model,
                    checkpoint_path,
                    **single_file,
                )
                logger.info(
                    "DREAMDOJO_YAM_CHECKPOINT_PROVENANCE loader=single_file "
                    "step=%d source=%s path=%s",
                    single_file["step"],
                    single_file["source_checkpoint_uri"],
                    checkpoint_path,
                )
        api.video2world.generate_vid2world = partial(
            _generate_with_empty_negative_prompt,
            api.video2world.generate_vid2world,
        )
        return api

    def _validate_api_contract(self) -> None:
        net_cfg = self.api.video2world.config.model.config.net
        actual = {
            "action_dim": int(self.api.action_dim),
            "action_order": tuple(YAM_ACTION_ORDER),
            "timestep_interval": int(self.api.timestep_interval),
            "temporal_compression_ratio": int(self.api.tcr),
            "num_latent_conditional_frames": int(self.api.num_lcf),
            "num_pixel_conditional_frames": int(self.api.num_cond_pixel_frames),
            "num_action_per_chunk": int(self.api.chunk_size),
            "future_native_actions": int(
                self.api.new_frames_per_chunk * self.api.timestep_interval
            ),
            "prediction_offsets": tuple(YAM_DOJO_PREDICTION_OFFSETS),
            "state_output": "present" if bool(self.api.has_state_model) else "none",
            "views": ("top", "right", "left", "bottom"),
            "packed_resolution": (_COMPOSITE_HEIGHT, _COMPOSITE_WIDTH),
            "action_injection_mode": str(net_cfg.action_injection_mode),
        }
        expected = {
            "action_dim": YAM_ACTION_DIM,
            "action_order": tuple(str(value) for value in self.cfg.action_order),
            "timestep_interval": YAM_DOJO_INTERVAL,
            "temporal_compression_ratio": 4,
            "num_latent_conditional_frames": 2,
            "num_pixel_conditional_frames": 5,
            "num_action_per_chunk": 16,
            "future_native_actions": YAM_DOJO_FUTURE_ACTIONS,
            "prediction_offsets": tuple(YAM_DOJO_PREDICTION_OFFSETS),
            "state_output": "none",
            "views": ("top", "right", "left", "bottom"),
            "packed_resolution": (_COMPOSITE_HEIGHT, _COMPOSITE_WIDTH),
            "action_injection_mode": str(self.cfg.action_injection_mode),
        }
        if actual != expected:
            raise ValueError(
                f"YAM DreamDojo API contract differs: {actual} != {expected}"
            )
        if int(self.api.action_history_rows) != YAM_ACTION_HISTORY_LENGTH:
            raise ValueError("YAM DreamDojo API must consume 11 history actions")

    @property
    def info_logging_keys(self) -> list[str]:
        return ["return", "success_once", "episode_len"]

    @property
    def reset_state_ids(self) -> np.ndarray:
        """Expose YAM reset-pool indices through the shared rollout contract."""
        return self.reset_episode_ids

    def update_reset_state_ids(self) -> None:
        self._reset_round += 1
        episode_count = len(self.dataset)
        logical_base = (
            self._reset_round * self.total_num_processes + self.seed_offset
        ) * self.num_group
        group_episode_ids = np.asarray(
            [
                self.dataset.episode_ids[(logical_base + group) % episode_count]
                for group in range(self.num_group)
            ],
            dtype=np.int64,
        )
        self.reset_episode_ids = np.repeat(group_episode_ids, self.group_size)

    def _policy_obs(self, *, allow_complete: bool = False) -> dict[str, Any]:
        if len(self.rollouts) != self.num_envs:
            raise RuntimeError("YAM DreamDojo environment must be reset before use")
        policy_inputs = [
            rollout.n2_policy_input(allow_complete=allow_complete)
            for rollout in self.rollouts
        ]
        views = [policy_input.views for policy_input in policy_inputs]
        obs: dict[str, Any] = {
            "top_images": torch.from_numpy(np.stack([view["top"] for view in views])),
            "left_images": torch.from_numpy(np.stack([view["left"] for view in views])),
            "right_images": torch.from_numpy(
                np.stack([view["right"] for view in views])
            ),
            "bottom_images": torch.from_numpy(
                np.stack([view["bottom"] for view in views])
            ),
            "states": torch.from_numpy(
                np.stack(
                    [value.decode_reference_action for value in policy_inputs]
                ).astype(np.float32, copy=False)
            ),
            "task_descriptions": list(self.task_descriptions),
        }
        if bool(self.cfg.get("emit_policy_rng_identity", True)):
            trajectory_slots = self.seed_offset * self.num_envs + np.arange(
                self.num_envs, dtype=np.int64
            )
            obs.update(
                {
                    "__n2_action_rng_task_id": torch.from_numpy(self.task_ids.copy()),
                    "__n2_action_rng_init_state_id": torch.from_numpy(
                        self.reset_episode_ids.copy()
                    ),
                    "__n2_action_rng_chunk_index": torch.full(
                        (self.num_envs,), self._chunk_index, dtype=torch.int64
                    ),
                    "__n2_action_rng_trajectory_slot": torch.from_numpy(
                        trajectory_slots
                    ),
                    "__n2_action_rng_episode_index": torch.full(
                        (self.num_envs,), self._reset_round, dtype=torch.int64
                    ),
                }
            )
        return obs

    def reset(
        self,
        *,
        seed: Optional[Union[int, list[int]]] = None,
        options: Optional[dict] = None,
        reset_state_ids=None,
    ):
        """Reset every lane from real early dataset frames and actions."""
        if options is not None or reset_state_ids is not None:
            raise ValueError("YAM DreamDojo reset overrides are not supported")
        if seed is not None:
            selected_seed = seed[0] if isinstance(seed, list) else seed
            self.seed = int(selected_seed) + self.seed_offset
        self.onload()
        self.rollouts = []
        for lane, episode_index in enumerate(self.reset_episode_ids):
            sample = self.dataset.load(int(episode_index))
            self.rollouts.append(
                YamStateFreeRollout(
                    frame_history=sample.frame_history,
                    action_history=sample.action_history,
                    anchor_frame=0,
                    max_native_frame=self.max_native_frame,
                )
            )
            self.task_descriptions[lane] = sample.task_description
            self.task_ids[lane] = sample.task_id
            self.source_episode_ids[lane] = sample.episode_index
            self.source_split_ids[lane] = sample.source_split_index
            self.source_anchors[lane] = sample.source_anchor
        self._chunk_index = 0
        self._reset_metrics()
        self._is_start = False
        if str(self.cfg.reward_source) == "yam_pickpen_max_window_probability_v3":
            self._rm_mosaic_trajectory = np.empty(
                (
                    self.num_envs,
                    _RM_TRAJECTORY_FRAMES,
                    _COMPOSITE_HEIGHT,
                    _COMPOSITE_WIDTH,
                    3,
                ),
                dtype=np.uint8,
            )
            self._rm_mosaic_trajectory[:, 0] = np.stack(
                [rollout.n2_policy_input().frames[-1] for rollout in self.rollouts]
            )
            self._rm_frame_count = 1
        else:
            self._rm_mosaic_trajectory = None
            self._rm_frame_count = 0
        if bool(self.video_cfg.get("save_video", False)):
            self._video_frames = np.stack(
                [rollout.n2_policy_input().frames[-1] for rollout in self.rollouts]
            )
        return self._policy_obs(), self._base_infos()

    def capture_image(self) -> np.ndarray | None:
        """Return the latest committed composite frames for video recording."""
        return self._video_frames

    def _base_infos(self) -> dict[str, Any]:
        wm_control_mask = torch.zeros(
            (self.num_envs, YAM_POLICY_PLAN_LENGTH), dtype=torch.bool
        )
        executed_mask = torch.zeros_like(wm_control_mask)
        wm_control_mask[:, :YAM_DOJO_FUTURE_ACTIONS] = True
        executed_mask[:, :YAM_COMMITTED_ACTIONS] = True
        return {
            "wm_control_mask": wm_control_mask,
            "executed_mask": executed_mask,
            "speculative_wm_control_mask": wm_control_mask & ~executed_mask,
            "ignored_mask": ~wm_control_mask,
            "reset_pool_index": torch.from_numpy(self.reset_episode_ids.copy()),
            "source_episode_index": torch.from_numpy(
                self.source_episode_ids.copy()
            ),
            "source_split_index": torch.from_numpy(self.source_split_ids.copy()),
            "source_anchor": torch.from_numpy(self.source_anchors.copy()),
            "reward_source": str(self.cfg.reward_source),
        }

    def _append_reward_frames(
        self, committed_chunks: list[Any]
    ) -> None:
        if self._rm_mosaic_trajectory is None:
            return
        selected_by_lane = []
        selected_timestamps: tuple[int, ...] | None = None
        for chunk in committed_chunks:
            selected = [
                frame
                for timestamp, frame in zip(
                    chunk.frame_timestamps, chunk.frames, strict=True
                )
                if timestamp % _RM_NATIVE_FRAME_INTERVAL == 0
            ]
            timestamps = tuple(
                timestamp
                for timestamp in chunk.frame_timestamps
                if timestamp % _RM_NATIVE_FRAME_INTERVAL == 0
            )
            if selected_timestamps is None:
                selected_timestamps = timestamps
            elif timestamps != selected_timestamps:
                raise RuntimeError("YAM RM timestamp selection differs across lanes")
            selected_by_lane.append(np.stack(selected))
        if selected_timestamps is None:
            raise RuntimeError("YAM RM received no committed chunks")
        expected = tuple(
            range(
                self._rm_frame_count * _RM_NATIVE_FRAME_INTERVAL,
                (self._rm_frame_count + len(selected_timestamps))
                * _RM_NATIVE_FRAME_INTERVAL,
                _RM_NATIVE_FRAME_INTERVAL,
            )
        )
        if selected_timestamps != expected:
            raise RuntimeError(
                f"YAM RM timestamps {selected_timestamps} != expected {expected}"
            )
        stop = self._rm_frame_count + len(selected_timestamps)
        if stop > _RM_TRAJECTORY_FRAMES:
            raise RuntimeError("YAM RM trajectory buffer overflow")
        self._rm_mosaic_trajectory[:, self._rm_frame_count : stop] = np.stack(
            selected_by_lane
        )
        self._rm_frame_count = stop

    def _reward_payload(self) -> dict[str, Any]:
        if self._rm_mosaic_trajectory is None:
            raise RuntimeError("YAM RM trajectory was not initialized")
        complete = self._rm_frame_count == _RM_TRAJECTORY_FRAMES
        if not complete:
            raise RuntimeError(
                "YAM terminal RM trajectory is incomplete: "
                f"{self._rm_frame_count} != {_RM_TRAJECTORY_FRAMES}"
            )
        lanes = np.arange(self.num_envs, dtype=np.int64)
        episode_tokens = (
            np.int64(self.seed_offset) * np.int64(1 << 40)
            + np.int64(self._reset_round) * np.int64(1 << 20)
            + lanes
        )
        return {
            "rm_episode_token": torch.from_numpy(episode_tokens),
            "rm_env_worker_rank": torch.full(
                (self.num_envs,), self.seed_offset, dtype=torch.int64
            ),
            "rm_env_seed": torch.full(
                (self.num_envs,), int(self.seed), dtype=torch.int64
            ),
            "rm_video_ordinal": torch.full(
                (self.num_envs,), self._reset_round, dtype=torch.int64
            ),
            "rm_reset_pool_index": torch.from_numpy(
                self.reset_episode_ids.copy()
            ),
            "rm_source_episode_index": torch.from_numpy(
                self.source_episode_ids.copy()
            ),
            "rm_source_split_index": torch.from_numpy(
                self.source_split_ids.copy()
            ),
            "rm_source_anchor": torch.from_numpy(self.source_anchors.copy()),
            "rm_task_descriptions": list(self.task_descriptions),
            "rm_trajectory_complete": torch.full(
                (self.num_envs,), True, dtype=torch.bool
            ),
            "rm_mosaic_trajectory": torch.from_numpy(
                self._rm_mosaic_trajectory.copy()
            ),
            "rm_trajectory_native_timestamps": torch.arange(
                0,
                YAM_MAX_NATIVE_FRAME + 1,
                _RM_NATIVE_FRAME_INTERVAL,
                dtype=torch.int64,
            ).repeat(self.num_envs, 1),
        }

    def _wm_batch_seed(self) -> int:
        sequence = np.random.SeedSequence(
            [
                int(self.seed),
                int(self._reset_round),
                int(self._chunk_index),
                int(self.seed_offset),
                int(self.num_envs),
                *(int(value) for value in self.reset_episode_ids),
            ]
        )
        return int(sequence.generate_state(1, dtype=np.uint32)[0] % (2**31 - 1))

    def _terminal_reward(self, lane: int) -> float:
        sequence = np.random.SeedSequence(
            [
                int(self.cfg.random_reward_seed),
                int(self._reset_round),
                int(self.reset_episode_ids[lane]),
                int(lane),
            ]
        )
        return float(np.random.default_rng(sequence).random())

    def chunk_step(self, actions):
        """Generate one 24-control WM window and commit its first 20 actions."""
        plans = np.asarray(actions, dtype=np.float32)
        expected_shape = (self.num_envs, YAM_POLICY_PLAN_LENGTH, YAM_ACTION_DIM)
        if plans.shape != expected_shape:
            raise ValueError(f"YAM policy plans must have shape {expected_shape}")
        if not np.isfinite(plans).all():
            raise ValueError("YAM policy plans must contain only finite values")
        if len(self.rollouts) != self.num_envs or any(
            rollout.is_complete for rollout in self.rollouts
        ):
            raise RuntimeError("YAM DreamDojo chunk_step requires an active rollout")

        requests = [
            rollout.prepare_dojo_request(plan)
            for rollout, plan in zip(self.rollouts, plans, strict=True)
        ]
        context_obs = torch.from_numpy(
            np.stack([request.context_obs for request in requests])
        )
        history_actions = torch.from_numpy(
            np.stack([request.history_actions for request in requests])
        )
        action_chunk = torch.from_numpy(
            np.stack([request.action_chunk for request in requests])
        )
        if not self._batch_inference_logged:
            logger.info(
                "DREAMDOJO_YAM_BATCH_INFERENCE batch_size=%d "
                "context_shape=%s history_shape=%s action_shape=%s",
                self.num_envs,
                tuple(context_obs.shape),
                tuple(history_actions.shape),
                tuple(action_chunk.shape),
            )
            self._batch_inference_logged = True
        predicted_obs, predicted_state = self.api.forward(
            context_obs=context_obs,
            history_actions=history_actions,
            action_chunk=action_chunk,
            single_chunk=True,
            upsample_temporal=False,
            seed=self._wm_batch_seed(),
        )
        if predicted_state is not None:
            raise RuntimeError("state-free YAM DreamDojo returned state predictions")
        if isinstance(predicted_obs, torch.Tensor):
            predicted_obs = predicted_obs.detach().cpu().numpy()
        prediction_array = np.asarray(predicted_obs)
        if prediction_array.shape[0] != self.num_envs:
            raise ValueError(
                "YAM DreamDojo batch size differs: "
                f"{prediction_array.shape[0]} != {self.num_envs}"
            )
        committed_chunks = [
            rollout.advance(request, prediction_array[lane])
            for lane, (rollout, request) in enumerate(
                zip(self.rollouts, requests, strict=True)
            )
        ]

        self._append_reward_frames(committed_chunks)

        if bool(self.video_cfg.get("save_video", False)):
            self._video_frames = np.stack(
                [chunk.frames for chunk in committed_chunks]
            )

        self._chunk_index += 1
        self.elapsed_steps += YAM_COMMITTED_ACTIONS
        completed = np.asarray(
            [rollout.is_complete for rollout in self.rollouts], dtype=bool
        )
        rewards = torch.zeros(
            (self.num_envs, YAM_DOJO_FUTURE_ACTIONS), dtype=torch.float32
        )
        terminations = torch.zeros_like(rewards, dtype=torch.bool)
        truncations = torch.zeros_like(rewards, dtype=torch.bool)
        if completed.any():
            for lane in np.flatnonzero(completed):
                if str(self.cfg.reward_source) == "deterministic_random_placeholder":
                    rewards[lane, -1] = self._terminal_reward(int(lane))
                truncations[lane, -1] = True

        obs = self._policy_obs(allow_complete=bool(completed.any()))
        if completed.any() and str(self.cfg.reward_source) == (
            "yam_pickpen_max_window_probability_v3"
        ):
            obs.update(self._reward_payload())
        infos = self._base_infos()
        if completed.any():
            infos["final_observation"] = obs
            infos["episode"] = {
                "return": rewards.sum(dim=1),
                "success_once": torch.zeros(self.num_envs, dtype=torch.bool),
                "episode_len": torch.full(
                    (self.num_envs,), self.elapsed_steps, dtype=torch.int64
                ),
            }
        return [obs], rewards, terminations, truncations, [infos]

    def step(self, actions):
        raise NotImplementedError("DreamDojoYamEnv supports chunk_step only")

    def offload(self) -> None:
        """Move the DreamDojo model and fixed embedding to CPU."""
        if self._is_offloaded:
            return
        model = self.api.video2world.model
        model.to("cpu")
        text_encoder = getattr(model, "text_encoder", None)
        embedding = getattr(text_encoder, "embedding", None)
        if isinstance(embedding, torch.Tensor):
            text_encoder.embedding = embedding.to("cpu")
        self._clear_accelerator_cache()
        self._is_offloaded = True

    def onload(self) -> None:
        """Move the DreamDojo model and fixed embedding to the worker device."""
        if not self._is_offloaded:
            return
        model = self.api.video2world.model
        model.to(self.device)
        text_encoder = getattr(model, "text_encoder", None)
        embedding = getattr(text_encoder, "embedding", None)
        if isinstance(embedding, torch.Tensor):
            text_encoder.embedding = embedding.to(self.device)
        self._is_offloaded = False

    def close(self) -> None:
        cleanup = getattr(self.api.video2world, "cleanup", None)
        if callable(cleanup):
            cleanup()
