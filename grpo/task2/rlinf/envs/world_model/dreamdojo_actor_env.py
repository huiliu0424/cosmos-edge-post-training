# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Actor-backed Panda DreamDojo environment for P4 action-only PPO."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch


def _call_actor(actor, method: str, *args, timeout_s: float, **kwargs):
    import ray

    return ray.get(
        getattr(actor, method).remote(*args, **kwargs),
        timeout=timeout_s,
    )


def _resolve_actor(name: str, namespace: str):
    import ray

    return ray.get_actor(name, namespace=namespace)


def _select_local_actor_name(
    names: list[str],
    *,
    seed_offset: int,
    worker_info: Any,
    service_cluster_node_ranks: list[int],
    label: str,
) -> str:
    if not names:
        raise ValueError(f"explicit {label} actor names are required")
    if not service_cluster_node_ranks:
        return str(names[seed_offset % len(names)])
    ranks = [int(rank) for rank in service_cluster_node_ranks]
    if len(set(ranks)) != len(ranks):
        raise ValueError("service_cluster_node_ranks must be distinct")
    if worker_info is None or not hasattr(worker_info, "cluster_node_rank"):
        raise ValueError("local service routing requires worker cluster_node_rank")
    cluster_node_rank = int(worker_info.cluster_node_rank)
    if cluster_node_rank not in ranks:
        raise ValueError(
            f"environment node rank {cluster_node_rank} is not a service node"
        )
    local_slot = ranks.index(cluster_node_rank)
    local_names = names[local_slot:: len(ranks)]
    if not local_names:
        raise ValueError(f"service node has no local {label} actor")
    return str(local_names[seed_offset % len(local_names)])


def _world_model_types():
    from groot.vla.eval.sim.rollout_service.world_model_server import (
        WorldModelWorkItem,
        materialize_world_model_result,
    )

    return WorldModelWorkItem, materialize_world_model_result


def _video_path(dataset_root: Path, episode_index: int, key: str) -> Path:
    return (
        dataset_root
        / "videos"
        / f"chunk-{episode_index // 1000:03d}"
        / key
        / f"episode_{episode_index:06d}.mp4"
    )


def _data_path(dataset_root: Path, episode_index: int) -> Path:
    return (
        dataset_root
        / "data"
        / f"chunk-{episode_index // 1000:03d}"
        / f"episode_{episode_index:06d}.parquet"
    )


def _decode_first_rgb(path: Path) -> np.ndarray:
    import av

    container = av.open(str(path))
    try:
        frame = next(container.decode(video=0), None)
    finally:
        container.close()
    if frame is None:
        raise ValueError(f"video has no frames: {path}")
    image = frame.to_ndarray(format="rgb24")
    if image.shape != (256, 256, 3):
        raise ValueError(f"initial image has shape {image.shape}, expected 256x256x3")
    return image


@dataclass(frozen=True)
class _ResetRecord:
    episode_index: int
    task_id: int
    init_state_id: int
    reference_success: bool
    prompt: str
    front_path: Path
    wrist_path: Path
    data_path: Path


class _PandaResetDataset:
    def __init__(
        self,
        dataset_root: str | Path,
        *,
        episode_start: int,
        episode_end: int,
        task_id_filter: Any | None = None,
    ) -> None:
        self.root = Path(dataset_root).resolve()
        prompt_by_episode = {}
        for line in (self.root / "meta" / "episodes.jsonl").read_text().splitlines():
            if line:
                row = json.loads(line)
                tasks = row.get("tasks") or []
                if len(tasks) != 1:
                    raise ValueError(
                        f"episode {row.get('episode_index')} must have exactly one task prompt"
                    )
                prompt_by_episode[int(row["episode_index"])] = str(tasks[0])
        records = []
        for line in (
            self.root / "meta" / "dreamdojo_manifest.jsonl"
        ).read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            episode_index = int(row["episode_index"])
            if not episode_start <= episode_index < episode_end:
                continue
            records.append(
                _ResetRecord(
                    episode_index=episode_index,
                    task_id=int(row["task_id"]),
                    init_state_id=int(row["init_state_id"]),
                    reference_success=bool(row["is_success"]),
                    prompt=prompt_by_episode[episode_index],
                    front_path=_video_path(
                        self.root, episode_index, "observation.images.image"
                    ),
                    wrist_path=_video_path(
                        self.root,
                        episode_index,
                        "observation.images.wrist_image",
                    ),
                    data_path=_data_path(self.root, episode_index),
                )
            )
        records.sort(key=lambda record: record.episode_index)
        if len(records) != episode_end - episode_start:
            raise ValueError(
                f"expected {episode_end - episode_start} reset episodes, got {len(records)}"
            )
        for record in records:
            for path in (record.front_path, record.wrist_path, record.data_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
        if task_id_filter is not None:
            if isinstance(task_id_filter, (str, bytes)):
                raise ValueError("task_id_filter must be a non-empty sequence of ints")
            try:
                task_ids = list(task_id_filter)
            except TypeError as error:
                raise ValueError(
                    "task_id_filter must be a non-empty sequence of ints"
                ) from error
            if not task_ids:
                raise ValueError("task_id_filter must not be empty")
            if any(type(task_id) is not int or task_id < 0 for task_id in task_ids):
                raise ValueError("task_id_filter must contain nonnegative ints")
            if len(set(task_ids)) != len(task_ids):
                raise ValueError("task_id_filter must not contain duplicates")
            present_task_ids = {record.task_id for record in records}
            missing_task_ids = sorted(set(task_ids) - present_task_ids)
            if missing_task_ids:
                raise ValueError(
                    "task_id_filter has no reset episodes for task IDs "
                    f"{missing_task_ids}"
                )
            selected_task_ids = set(task_ids)
            records = [
                record for record in records if record.task_id in selected_task_ids
            ]
        self.records = records
        self.by_episode = {record.episode_index: record for record in records}

    def __len__(self) -> int:
        return len(self.records)

    def episode_ids(self) -> np.ndarray:
        return np.asarray(
            [record.episode_index for record in self.records], dtype=np.int64
        )

    def load(self, episode_index: int) -> dict[str, Any]:
        import pyarrow.parquet as pq

        record = self.by_episode[int(episode_index)]
        table = pq.read_table(
            record.data_path,
            columns=["observation.state", "task_id", "init_state_id"],
        ).slice(0, 1)
        values = table.to_pydict()
        if (
            int(values["task_id"][0]) != record.task_id
            or int(values["init_state_id"][0]) != record.init_state_id
        ):
            raise ValueError(f"reset metadata mismatch for episode {episode_index}")
        state = np.asarray(values["observation.state"][0], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError(f"invalid Panda reset state for episode {episode_index}")
        return {
            "episode_index": record.episode_index,
            "task_id": record.task_id,
            "init_state_id": record.init_state_id,
            "reference_success": record.reference_success,
            "prompt": record.prompt,
            "front": _decode_first_rgb(record.front_path),
            "wrist": _decode_first_rgb(record.wrist_path),
            "state": state,
        }


def _validate_contract(actual: dict[str, Any], required: dict[str, Any], label: str):
    for key, expected in required.items():
        if actual.get(key) != expected:
            raise ValueError(
                f"{label} contract {key}={actual.get(key)!r}, expected {expected!r}"
            )


def _require_sha256(value: Any, label: str) -> str:
    value = str(value)
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


class DreamDojoActorEnv:
    """Use named DreamDojo and Panda RM actors as an RLinf vector environment."""

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.seed_offset = int(seed_offset)
        self.total_num_processes = int(total_num_processes)
        self.worker_info = worker_info
        if not 0 <= self.seed_offset < self.total_num_processes:
            raise ValueError("seed_offset must identify one environment process")
        self.seed = int(cfg.seed) + self.seed_offset
        self.group_size = int(cfg.group_size)
        self.is_eval = bool(cfg.get("is_eval", False))
        self.use_ordered_reset_state_ids = bool(
            cfg.get("use_ordered_reset_state_ids", False)
        )
        if self.num_envs % self.group_size:
            raise ValueError("num_envs must be divisible by group_size")
        if int(cfg.max_episode_steps) != 240:
            raise ValueError("Panda DreamDojo rollout allocation must be 240 slots")
        if str(cfg.policy_state_mode) != "masked_zero_8d":
            raise ValueError("Panda DreamDojo requires masked_zero_8d policy state")
        self.reference_video_frames = 240
        # Frame zero is the reset observation.  A 240-frame episode therefore
        # has exactly 239 action transitions; the final slot in the 15th
        # 16-action chunk is padding and must be masked after done.
        self.max_episode_steps = self.reference_video_frames - 1
        self.reward_coef = float(cfg.get("reward_coef", 1.0))
        if not math.isfinite(self.reward_coef) or self.reward_coef <= 0:
            raise ValueError("DreamDojo reward_coef must be finite and positive")
        self.auto_reset = bool(cfg.auto_reset)
        if self.auto_reset:
            raise ValueError("DreamDojoActorEnv requires auto_reset=false")
        self.ignore_terminations = bool(cfg.ignore_terminations)
        if self.ignore_terminations:
            raise ValueError("DreamDojoActorEnv cannot ignore success terminations")
        self.video_cfg = cfg.video_cfg
        self.actor_timeout_s = float(cfg.get("actor_timeout_s", 600.0))
        self._generator = np.random.default_rng(self.seed)
        self._reset_round = 0
        self._completed_episode_records: list[dict[str, Any]] = []
        dataset_kwargs: dict[str, Any] = {
            "episode_start": int(cfg.reset_episode_start),
            "episode_end": int(cfg.reset_episode_end),
        }
        task_id_filter = cfg.get("task_id_filter")
        if task_id_filter is not None:
            dataset_kwargs["task_id_filter"] = task_id_filter
        self.dataset = _PandaResetDataset(cfg.dataset_root, **dataset_kwargs)
        namespace = str(cfg.actor_namespace)
        wm_names = list(cfg.world_model_actor_names)
        rm_names = list(cfg.reward_model_actor_names)
        service_node_ranks = list(cfg.get("service_cluster_node_ranks", []))
        self.world_model_actor_name = _select_local_actor_name(
            wm_names,
            seed_offset=self.seed_offset,
            worker_info=self.worker_info,
            service_cluster_node_ranks=service_node_ranks,
            label="world-model",
        )
        self.reward_model_actor_name = _select_local_actor_name(
            rm_names,
            seed_offset=self.seed_offset,
            worker_info=self.worker_info,
            service_cluster_node_ranks=service_node_ranks,
            label="reward-model",
        )
        self.world_model_actor = _resolve_actor(self.world_model_actor_name, namespace)
        self.reward_model_actor = _resolve_actor(self.reward_model_actor_name, namespace)
        for actor, label in (
            (self.world_model_actor, "world model"),
            (self.reward_model_actor, "reward model"),
        ):
            if _call_actor(
                actor, "ping", timeout_s=self.actor_timeout_s
            ) != "pong":
                raise RuntimeError(f"{label} actor ping failed")
        self.world_model_config = _call_actor(
            self.world_model_actor,
            "model_config",
            timeout_s=self.actor_timeout_s,
        )
        self.reward_model_config = _call_actor(
            self.reward_model_actor,
            "model_config",
            timeout_s=self.actor_timeout_s,
        )
        _validate_contract(
            self.world_model_config.get("contract", {}),
            {
                "action_input": "raw_panda_7d",
                "action_encoded_dim": 384,
                "context_frames": 1,
                "prediction_frames": 16,
                "fps": 20,
                "height": 256,
                "width": 512,
                "temporal_upsample": False,
                "action_contract": "n2-libero-sim-osc-command-v1",
                "state_output": "none",
                "tail_padding": "zeros_in_encoded_384d_space",
            },
            "world model",
        )
        expected_wm_checkpoint = str(cfg.expected_world_model_checkpoint_identity)
        if self.world_model_config.get("checkpoint_identity") != expected_wm_checkpoint:
            raise ValueError("world-model actor checkpoint identity does not match config")
        reward_contract = self.reward_model_config.get("contract", {})
        _validate_contract(
            reward_contract,
            {
                "input_views": ["front", "wrist"],
                "fps": 20,
                "num_frames": 8,
                "window_stride": 4,
                "min_end_exclusive": 64,
                "reward_delivery_stride": 16,
                "episode_aggregation": (
                    "running_top_k_mean_window_probability"
                ),
                "sparse_reward_event": (
                    "first_running_top_k_mean_threshold_crossing_latched_once"
                ),
                "online_episode_aggregator": "running_top_k_mean",
                "online_episode_aggregator_k": 2,
                "online_episode_aggregator_min_observations": 2,
                "online_episode_state": [
                    "observed_window_count",
                    "top_k_scores",
                    "latched",
                ],
                "online_future_information": False,
            },
            "reward model",
        )
        self.reward_top_k = int(reward_contract["online_episode_aggregator_k"])
        self.reward_threshold = float(reward_contract["threshold"])
        if not math.isfinite(self.reward_threshold) or not (
            0.0 <= self.reward_threshold <= 1.0
        ):
            raise ValueError("reward threshold must be finite and in [0, 1]")
        reward_provenance = self.reward_model_config.get("provenance", {})
        if reward_provenance.get("s3_output_uri") != str(
            cfg.expected_reward_model_s3_output_uri
        ).rstrip("/"):
            raise ValueError("reward-model actor S3 identity does not match config")
        self.reward_checkpoint_sha256 = _require_sha256(
            reward_provenance.get("checkpoint_sha256"),
            "reward-model checkpoint identity",
        )
        empty_windows = np.empty((0, 8, 256, 256, 3), dtype=np.uint8)
        transport_probe = _call_actor(
            self.reward_model_actor,
            "score_windows",
            request={
                "schema_version": 1,
                "front": empty_windows,
                "wrist": empty_windows,
            },
            timeout_s=self.actor_timeout_s,
        )
        if (
            not isinstance(transport_probe, dict)
            or transport_probe.get("scores") != []
            or transport_probe.get("threshold") != self.reward_threshold
            or transport_probe.get("checkpoint_sha256")
            != self.reward_checkpoint_sha256
        ):
            raise RuntimeError("reward-model named-actor transport probe failed")
        self._is_start = True
        self.reset_state_ids = np.empty(self.num_envs, dtype=np.int64)
        self.update_reset_state_ids()
        self._initialize_runtime_arrays()

    def _initialize_runtime_arrays(self) -> None:
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._needs_reset = np.ones(self.num_envs, dtype=bool)
        self._reward_fired = np.zeros(self.num_envs, dtype=bool)
        self._returns = np.zeros(self.num_envs, dtype=np.float32)
        self._first_fire_end = np.full(self.num_envs, -1, dtype=np.int32)
        self._first_fire_score = np.full(self.num_envs, np.nan, dtype=np.float32)
        self._reward_observed_windows = np.zeros(self.num_envs, dtype=np.int32)
        self._reward_top_scores = np.full(
            (self.num_envs, self.reward_top_k),
            -np.inf,
            dtype=np.float32,
        )
        self._chunk_index = np.zeros(self.num_envs, dtype=np.int32)
        self._rm_frame_count = np.zeros(self.num_envs, dtype=np.int32)
        self._rm_tail: list[np.ndarray] = [
            np.empty((0, 256, 512, 3), dtype=np.uint8)
            for _ in range(self.num_envs)
        ]
        self._current_composite = np.zeros(
            (self.num_envs, 256, 512, 3), dtype=np.uint8
        )
        self._current_state = np.zeros((self.num_envs, 8), dtype=np.float32)
        self.task_descriptions = [""] * self.num_envs
        self.task_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.init_state_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self.episode_indices = np.full(self.num_envs, -1, dtype=np.int64)
        self.reference_success = np.zeros(self.num_envs, dtype=bool)
        self._recorded = np.zeros(self.num_envs, dtype=bool)

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = bool(value)

    @property
    def info_logging_keys(self):
        return ["return", "success_once", "episode_len"]

    def update_reset_state_ids(self):
        pool = self.dataset.episode_ids()
        num_groups = self.num_envs // self.group_size
        total_groups = self.total_num_processes * num_groups
        if self.is_eval or self.use_ordered_reset_state_ids:
            rollout_epoch = int(self.cfg.get("rollout_epoch", 1))
            if rollout_epoch <= 0:
                raise ValueError("rollout_epoch must be positive")
            wave = self._reset_round % rollout_epoch
            linear_positions = wave * total_groups + np.arange(total_groups)
            positions = linear_positions % len(pool)
            assignments = pool[positions].reshape(
                self.total_num_processes, num_groups
            )
            padding = (linear_positions >= len(pool)).reshape(
                self.total_num_processes, num_groups
            )
        else:
            generator = np.random.default_rng(int(self.cfg.seed) + self._reset_round)
            repeats = math.ceil(total_groups / len(pool))
            assignments = np.concatenate(
                [generator.permutation(pool) for _ in range(repeats)]
            )[:total_groups].reshape(self.total_num_processes, num_groups)
            padding = np.zeros_like(assignments, dtype=bool)
        selected = assignments[self.seed_offset]
        self.reset_state_ids = np.repeat(selected, self.group_size)
        self.reset_state_padding = np.repeat(
            padding[self.seed_offset], self.group_size
        )
        self._reset_round += 1

    def advance_eval_reset_state_ids(self) -> None:
        if not (self.is_eval or self.use_ordered_reset_state_ids):
            raise RuntimeError("ordered eval reset advancement requires eval mode")
        self.update_reset_state_ids()

    def _wrap_obs(self) -> dict[str, Any]:
        return {
            "main_images": torch.from_numpy(
                self._current_composite[:, :, :256].copy()
            ),
            "wrist_images": torch.from_numpy(
                self._current_composite[:, :, 256:].copy()
            ),
            "states": torch.from_numpy(self._current_state.copy()),
            "task_descriptions": list(self.task_descriptions),
        }

    def reset(
        self,
        *,
        seed: Optional[Union[int, list[int]]] = None,
        options: Optional[dict] = None,
        reset_state_ids=None,
    ):
        del options
        if seed is not None:
            selected_seed = seed[0] if isinstance(seed, list) else seed
            self._generator = np.random.default_rng(int(selected_seed))
        if reset_state_ids is not None:
            reset_ids = np.asarray(reset_state_ids, dtype=np.int64)
            if reset_ids.shape != (self.num_envs,):
                raise ValueError("reset_state_ids must have one ID per environment")
            self.reset_state_ids = reset_ids
            self.reset_state_padding = np.zeros(self.num_envs, dtype=bool)
        for lane, episode_index in enumerate(self.reset_state_ids):
            sample = self.dataset.load(int(episode_index))
            composite = np.concatenate([sample["front"], sample["wrist"]], axis=1)
            self._current_composite[lane] = composite
            # The source trajectories were collected with mask_policy_state=true,
            # and this action-only world model has no state head. Keep that exact
            # policy-observation contract instead of leaking reference states.
            self._current_state[lane].fill(0)
            self.task_descriptions[lane] = sample["prompt"]
            self.task_ids[lane] = sample["task_id"]
            self.init_state_ids[lane] = sample["init_state_id"]
            self.episode_indices[lane] = sample["episode_index"]
            self.reference_success[lane] = sample["reference_success"]
            self._rm_tail[lane] = composite[None].copy()
        self._elapsed_steps.fill(0)
        self._needs_reset.fill(False)
        self._reward_fired.fill(False)
        self._returns.fill(0)
        self._first_fire_end.fill(-1)
        self._first_fire_score.fill(np.nan)
        self._reward_observed_windows.fill(0)
        self._reward_top_scores.fill(-np.inf)
        self._chunk_index.fill(0)
        self._rm_frame_count.fill(1)
        self._recorded.fill(False)
        self._is_start = False
        return self._wrap_obs(), self._infos()

    def _infos(self) -> dict[str, Any]:
        return {
            "episode": {
                "return": torch.from_numpy(self._returns.copy()),
                "success_once": torch.from_numpy(self._reward_fired.copy()),
                "episode_len": torch.from_numpy(self._elapsed_steps.copy()),
            },
            "reset_state_id": torch.from_numpy(self.reset_state_ids.copy()),
            "episode_index": torch.from_numpy(self.episode_indices.copy()),
            "task_id": torch.from_numpy(self.task_ids.copy()),
            "init_state_id": torch.from_numpy(self.init_state_ids.copy()),
            "evaluation_padding": torch.from_numpy(
                self.reset_state_padding.copy()
            ),
            "first_fire_end_exclusive": torch.from_numpy(
                self._first_fire_end.copy()
            ),
            "first_fire_score": torch.from_numpy(self._first_fire_score.copy()),
        }

    def _record_completed_episode(self, lane: int) -> None:
        if not self.is_eval or self._recorded[lane]:
            return
        score = self._first_fire_score[lane]
        self._completed_episode_records.append(
            {
                "episode_index": int(self.episode_indices[lane]),
                "task_id": int(self.task_ids[lane]),
                "init_state_id": int(self.init_state_ids[lane]),
                "reference_success": bool(self.reference_success[lane]),
                "predicted_success": bool(self._reward_fired[lane]),
                "return": float(self._returns[lane]),
                "episode_len": int(self._elapsed_steps[lane]),
                "first_fire_end_exclusive": (
                    int(self._first_fire_end[lane])
                    if self._first_fire_end[lane] >= 0
                    else None
                ),
                "first_fire_score": float(score) if np.isfinite(score) else None,
                "evaluation_padding": bool(self.reset_state_padding[lane]),
                "world_model_checkpoint": str(
                    self.world_model_config["checkpoint_identity"]
                ),
                "reward_model_checkpoint_sha256": self.reward_checkpoint_sha256,
            }
        )
        self._recorded[lane] = True

    def get_completed_episode_records(self) -> list[dict[str, Any]]:
        return [dict(record) for record in self._completed_episode_records]

    def clear_completed_episode_records(self) -> None:
        self._completed_episode_records = []

    def _wm_items(
        self,
        active_lanes: np.ndarray,
        actions: np.ndarray,
        valid_action_counts: dict[int, int],
    ):
        WorkItem, _ = _world_model_types()
        return [
            WorkItem(
                stream_id=f"rlinf-{self.seed_offset}-{int(lane)}",
                context_obs=self._current_composite[lane][None],
                action_chunk=actions[lane],
                request_id=f"rlinf-{self.seed_offset}",
                chunk_index=int(self._chunk_index[lane]),
                committed_frames=int(self._elapsed_steps[lane]),
                seed=self.seed + int(lane) * 1009 + int(self._chunk_index[lane]),
                valid_action_count=valid_action_counts[int(lane)],
            )
            for lane in active_lanes
        ]

    def _score_new_windows(
        self, active_lanes: np.ndarray, predictions: dict[int, np.ndarray]
    ) -> tuple[list[tuple[int, int]], np.ndarray]:
        clips = []
        identities = []
        for lane in active_lanes:
            old_count = int(self._rm_frame_count[lane])
            remaining = self.reference_video_frames - old_count
            accepted = predictions[int(lane)][: max(0, min(remaining, 16))]
            combined = np.concatenate([self._rm_tail[lane], accepted], axis=0)
            combined_start = old_count - len(self._rm_tail[lane])
            new_count = old_count + len(accepted)
            for end in range(64, new_count + 1, 4):
                if end <= old_count:
                    continue
                start = end - 8 - combined_start
                clip = combined[start : start + 8]
                if clip.shape != (8, 256, 512, 3):
                    raise RuntimeError(f"invalid online RM clip for lane {int(lane)}")
                clips.append(clip)
                identities.append((int(lane), end))
            self._rm_tail[lane] = combined[-7:].copy()
            self._rm_frame_count[lane] = new_count
        if not clips:
            return identities, np.empty((0,), dtype=np.float32)
        clip_array = np.stack(clips)
        response = _call_actor(
            self.reward_model_actor,
            "score_windows",
            request={
                "schema_version": 1,
                "front": clip_array[:, :, :, :256],
                "wrist": clip_array[:, :, :, 256:],
            },
            timeout_s=self.actor_timeout_s,
        )
        scores = np.asarray(response["scores"], dtype=np.float32)
        if scores.shape != (len(identities),) or not np.isfinite(scores).all():
            raise RuntimeError("reward actor returned invalid scores")
        if response.get("threshold") != self.reward_threshold:
            raise RuntimeError("reward actor threshold changed after environment startup")
        if response.get("checkpoint_sha256") != self.reward_checkpoint_sha256:
            raise RuntimeError("reward actor checkpoint changed after environment startup")
        return identities, scores

    def chunk_step(self, chunk_actions):
        actions = (
            chunk_actions.detach().cpu().numpy()
            if isinstance(chunk_actions, torch.Tensor)
            else np.asarray(chunk_actions)
        )
        if actions.shape != (self.num_envs, 16, 7):
            raise ValueError(
                f"DreamDojo action chunks must be {(self.num_envs, 16, 7)}, "
                f"got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("DreamDojo action chunks must be finite")
        actions = actions.astype(np.float32, copy=False)
        active_lanes = np.flatnonzero(~self._needs_reset)
        valid_action_counts = {
            int(lane): min(
                16,
                self.max_episode_steps - int(self._elapsed_steps[lane]),
            )
            for lane in active_lanes
        }
        if any(count <= 0 for count in valid_action_counts.values()):
            raise RuntimeError("active DreamDojo lane has no action transitions left")
        rewards = np.zeros((self.num_envs, 16), dtype=np.float32)
        terminations = np.zeros((self.num_envs, 16), dtype=bool)
        truncations = np.zeros((self.num_envs, 16), dtype=bool)
        if len(active_lanes):
            items = self._wm_items(active_lanes, actions, valid_action_counts)
            raw_results = _call_actor(
                self.world_model_actor,
                "run_batch",
                items,
                timeout_s=self.actor_timeout_s,
            )
            _, materialize = _world_model_types()
            results = [materialize(result) for result in raw_results]
            expected_streams = {
                f"rlinf-{self.seed_offset}-{int(lane)}" for lane in active_lanes
            }
            returned_streams = [result.stream_id for result in results]
            if (
                len(results) != len(active_lanes)
                or len(set(returned_streams)) != len(returned_streams)
                or set(returned_streams) != expected_streams
            ):
                raise RuntimeError("world model returned the wrong stream identity set")
            by_stream = {result.stream_id: result for result in results}
            predictions = {}
            for lane in active_lanes:
                stream_id = f"rlinf-{self.seed_offset}-{int(lane)}"
                if stream_id not in by_stream:
                    raise RuntimeError(f"world model omitted stream {stream_id}")
                result = by_stream[stream_id]
                frames = np.asarray(result.predict_obs)
                if frames.shape != (16, 256, 512, 3) or frames.dtype != np.uint8:
                    raise RuntimeError(
                        f"world model output for {stream_id} has invalid "
                        f"shape/dtype {frames.shape}/{frames.dtype}"
                    )
                predictions[int(lane)] = frames
                self._current_composite[lane] = frames[
                    valid_action_counts[int(lane)] - 1
                ]
                if result.predict_state is not None:
                    raise RuntimeError("action-only Panda world model returned state output")
                self._current_state[lane].fill(0)
            identities, scores = self._score_new_windows(active_lanes, predictions)
            first_crossing: dict[int, tuple[int, float]] = {}
            for identity, score in zip(identities, scores, strict=True):
                lane, end = identity
                observed = int(self._reward_observed_windows[lane]) + 1
                candidates = np.append(
                    self._reward_top_scores[lane], np.float32(score)
                )
                self._reward_top_scores[lane] = np.sort(candidates)[
                    -self.reward_top_k :
                ][::-1]
                self._reward_observed_windows[lane] = observed
                aggregate_score = (
                    float(self._reward_top_scores[lane].mean())
                    if observed >= self.reward_top_k
                    else None
                )
                if (
                    not self._reward_fired[lane]
                    and aggregate_score is not None
                    and aggregate_score >= self.reward_threshold
                    and lane not in first_crossing
                ):
                    first_crossing[lane] = (end, aggregate_score)
            for lane in active_lanes:
                self._elapsed_steps[lane] += valid_action_counts[int(lane)]
            self._chunk_index[active_lanes] += 1
            for lane, (end, score) in first_crossing.items():
                self._reward_fired[lane] = True
                self._first_fire_end[lane] = end
                self._first_fire_score[lane] = score
                self._returns[lane] = self.reward_coef
                final_action = valid_action_counts[lane] - 1
                rewards[lane, final_action] = self.reward_coef
                terminations[lane, final_action] = True
                self._needs_reset[lane] = True
                self._record_completed_episode(int(lane))
            horizon_lanes = active_lanes[
                self._elapsed_steps[active_lanes] >= self.max_episode_steps
            ]
            for lane in horizon_lanes:
                if not self._needs_reset[lane]:
                    truncations[lane, valid_action_counts[int(lane)] - 1] = True
                    self._needs_reset[lane] = True
                    self._record_completed_episode(int(lane))
        infos = self._infos()
        return (
            [self._wrap_obs()],
            torch.from_numpy(rewards),
            torch.from_numpy(terminations),
            torch.from_numpy(truncations),
            [infos],
        )

    def step(self, actions):
        raise NotImplementedError("DreamDojoActorEnv supports 16-action chunk_step only")

    def offload(self):
        return None

    def onload(self):
        return None

    def close(self):
        return None
