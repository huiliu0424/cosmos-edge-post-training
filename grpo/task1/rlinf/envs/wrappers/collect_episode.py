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

from __future__ import annotations

import atexit
import copy
import json
import os
import pickle
import re
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch

from rlinf.utils.logging import get_logger

_VALID_FORMATS = ("pickle", "lerobot")
_VALID_LEROBOT_FRAME_ALIGNMENTS = ("pre_action", "post_action")


_ID_DIR_RE = re.compile(r"^id_(\d+)$")


def _scan_existing_lerobot_shards(save_dir: str, rank: int) -> tuple[int, int]:
    """Return ``(total_episodes, next_shard_id)`` for resume.

    ``next_shard_id`` is ``max(existing_id_numbers) + 1`` over every
    ``id_<int>/`` directory (regardless of whether ``meta/info.json`` is
    finalized) so a crashed session's partial shard is never overwritten.
    Shards with unparseable ``info.json`` contribute 0 to ``total_episodes``.
    """
    rank_dir = os.path.join(save_dir, f"rank_{rank}")
    if not os.path.isdir(rank_dir):
        return 0, 0

    total = 0
    max_id = -1
    for entry in os.listdir(rank_dir):
        m = _ID_DIR_RE.match(entry)
        if m is None:
            continue
        if not os.path.isdir(os.path.join(rank_dir, entry)):
            continue
        max_id = max(max_id, int(m.group(1)))

        info_path = os.path.join(rank_dir, entry, "meta", "info.json")
        try:
            with open(info_path) as f:
                meta = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        count = meta.get("total_episodes")
        if isinstance(count, int) and count > 0:
            total += count
    next_shard_id = max_id + 1 if max_id >= 0 else 0
    return total, next_shard_id


class CollectEpisode(gym.Wrapper):
    """Wrapper for collecting rollout data episode by episode.

    Records observations, actions, rewards, termination flags, and info dicts
    at each step. Completed episodes are asynchronously saved to disk in either
    pickle or LeRobot format.

    Supports both single and vectorized environments. When used with
    auto-resetting environments (those that embed ``final_observation`` in
    ``info``), the pre-reset observation is correctly attributed to the finished
    episode, and the post-reset observation is carried over to the next episode.

    Args:
        env: The gymnasium environment to wrap.
        save_dir: Directory for saving collected episode data.
        rank: Worker rank for file naming in distributed settings. Defaults to 0.
        num_envs: Number of parallel environments. Defaults to 1.
        show_goal_site: Whether to show goal visualization in renders.
            Defaults to True.
        export_format: Episode export format, ``"pickle"`` or ``"lerobot"``.
            Defaults to ``"pickle"``.
        robot_type: Robot type for LeRobot metadata. Defaults to ``"panda"``.
        fps: FPS for LeRobot metadata. Defaults to 10.
        only_success: Whether to save only successful episodes. Defaults to False.
        finalize_interval: Call ``writer.finalize()`` every this many completed
            episodes to flush ``info.json`` and ``stats.json`` as a checkpoint.
            ``0`` disables periodic flushing (lerobot only). Defaults to 100.
        resume: If True and ``export_format == "lerobot"``, reuse ``save_dir``
            across sessions — new episodes land in a fresh ``id_{N}`` shard
            (N = sum of episodes across pre-existing shards) so the in-progress
            write never touches previously-finalized data. Ignored for pickle.
            Defaults to False.
        lerobot_use_videos: Encode camera streams as episode MP4 files.
        lerobot_standard_keys: Use standard LeRobot feature names.
        include_transition_metadata: Store reward, termination, success, and
            LIBERO reset identity fields on every frame.
        require_complete_frames: Fail instead of dropping incomplete frames.
        expected_episode_steps: Exact number of action-aligned frames required
            in every saved episode.
        lerobot_frame_alignment: Select whether LeRobot video/state frames are
            the observation immediately before or after each action.
        save_paired_capture: Save one lossless NPZ sidecar per episode with x0,
            actions, identity, and real success metadata. Requires complete
            post-action LeRobot frames.
        policy_version: Explicit policy version recorded in paired capture
            sidecars. Required when ``save_paired_capture`` is true.
    """

    def __init__(
        self,
        env: gym.Env,
        save_dir: str,
        rank: int = 0,
        num_envs: int = 1,
        show_goal_site: bool = True,
        export_format: str = "pickle",
        robot_type: str = "panda",
        fps: int = 10,
        only_success: bool = False,
        finalize_interval: int = 100,
        resume: bool = False,
        lerobot_use_videos: bool = False,
        lerobot_standard_keys: bool = False,
        include_transition_metadata: bool = False,
        require_complete_frames: bool = False,
        expected_episode_steps: Optional[int] = None,
        lerobot_frame_alignment: str = "pre_action",
        save_paired_capture: bool = False,
        policy_version: Optional[int] = None,
    ):
        if isinstance(env, gym.Env):
            super().__init__(env)
        else:
            self.env = env

        if export_format not in _VALID_FORMATS:
            raise ValueError(
                f"Unsupported export_format={export_format!r}, "
                f"expected one of {_VALID_FORMATS}"
            )

        self.save_dir = save_dir
        self.rank = rank
        self.num_envs = num_envs
        self.show_goal_site = show_goal_site
        self.export_format = export_format
        self.robot_type = robot_type
        self.fps = fps
        self.only_success = only_success
        self.finalize_interval = finalize_interval
        self.lerobot_use_videos = lerobot_use_videos
        self.lerobot_standard_keys = lerobot_standard_keys
        self.include_transition_metadata = include_transition_metadata
        self.require_complete_frames = require_complete_frames
        self.expected_episode_steps = expected_episode_steps
        if lerobot_frame_alignment not in _VALID_LEROBOT_FRAME_ALIGNMENTS:
            raise ValueError(
                "unsupported lerobot_frame_alignment="
                f"{lerobot_frame_alignment!r}; expected one of "
                f"{_VALID_LEROBOT_FRAME_ALIGNMENTS}"
            )
        self.lerobot_frame_alignment = lerobot_frame_alignment
        self.save_paired_capture = save_paired_capture
        if policy_version is not None and (
            type(policy_version) is not int or policy_version < 0
        ):
            raise ValueError("policy_version must be a non-negative integer")
        self.policy_version = policy_version
        if expected_episode_steps is not None and expected_episode_steps <= 0:
            raise ValueError("expected_episode_steps must be positive")
        if save_paired_capture and (
            export_format != "lerobot"
            or not lerobot_use_videos
            or not include_transition_metadata
            or not require_complete_frames
            or expected_episode_steps is None
            or lerobot_frame_alignment != "post_action"
        ):
            raise ValueError(
                "save_paired_capture requires complete post_action LeRobot video "
                "collection with transition metadata and expected_episode_steps"
            )
        if save_paired_capture and policy_version is None:
            raise ValueError(
                "save_paired_capture requires an explicit non-negative policy_version"
            )
        self._identity_occurrences: dict[tuple[int, int], int] = {}
        if require_complete_frames:
            current = env
            seen = set()
            while current is not None and id(current) not in seen:
                seen.add(id(current))
                if getattr(current, "child_side_chunk_step", False) or getattr(
                    current, "render_chunk_boundary_only", False
                ):
                    raise ValueError(
                        "complete frame collection requires per-action rendering"
                    )
                current = getattr(current, "env", None)

        self._preexisting_episode_count = 0
        self._next_shard_id = 0
        if export_format == "lerobot":
            self._lerobot_writer: Optional[Any] = None
            self._lerobot_lock = Lock()
            if resume:
                (
                    self._preexisting_episode_count,
                    self._next_shard_id,
                ) = _scan_existing_lerobot_shards(save_dir, rank)
            self._episodes_written = (
                self._preexisting_episode_count
            )  # guarded by _lerobot_lock
            self._active_lerobot_root: Optional[Path] = None
            self._active_shard_episode_count = 0

        # Single-worker executor keeps write ordering deterministic.
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"collect_episode_export_rank_{self.rank}",
        )
        self._futures: list[Future] = []

        # Per-environment episode state.
        self._episode_ids = [0] * num_envs
        self._episode_success = [False] * num_envs
        self._segment_ids: list[int] = [0] * num_envs
        self._global_step = 0
        # Holds the post-reset obs for auto-reset envs to prepend to next episode.
        self._pending_obs: list[Any] = [None] * num_envs
        self._pending_info: list[Any] = [None] * num_envs
        self._buffers: list[dict[str, Any]] = [
            self._new_buffer() for _ in range(num_envs)
        ]

        self._closed = False
        self.logger = get_logger()

        os.makedirs(self.save_dir, exist_ok=True)
        atexit.register(self._finalize_on_exit)

    @property
    def preexisting_episode_count(self) -> int:
        """Number of episodes on disk at construction time (resume mode only)."""
        return self._preexisting_episode_count

    @property
    def is_start(self):
        return getattr(self.env, "is_start")

    @is_start.setter
    def is_start(self, value):
        setattr(self.env, "is_start", value)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ):
        """Reset the environment and initialise episode buffers.

        Args:
            seed: Optional random seed for environment reset.
            options: Optional dictionary of reset options.

        Returns:
            Tuple of (observation, info) from the underlying environment.
        """
        self._buffers = [self._new_buffer() for _ in range(self.num_envs)]
        self._episode_success = [False] * self.num_envs
        self._pending_obs = [None] * self.num_envs
        self._pending_info = [None] * self.num_envs

        try:
            obs, info = self.env.reset(seed=seed, options=options)
        except TypeError:
            obs, info = self.env.reset()

        self._show_goal_site_visual()
        self._record_reset_obs(obs)
        self._record_reset_identities()
        return obs, info

    def step(self, action, **kwargs):
        """Execute a step and record the transition.

        Args:
            action: Action to execute in the environment.
            **kwargs: Additional arguments forwarded to the underlying step.

        Returns:
            Tuple of (obs, reward, terminated, truncated, info).
        """
        obs, reward, terminated, truncated, info = self.env.step(action, **kwargs)
        self._record_step(action, obs, reward, terminated, truncated, info)
        self._maybe_flush(terminated, truncated)
        return obs, reward, terminated, truncated, info

    def chunk_step(self, chunk_actions):
        """Execute a chunk of actions, recording each sub-step individually.

        Both pickle and lerobot formats receive step-level records for maximum
        data fidelity.

        Args:
            chunk_actions: Action chunk, typically a tensor of shape
                ``[num_envs, chunk_size, action_dim]``.

        Returns:
            Tuple of (obs_list, rewards, terminations, truncations, infos_list).
        """
        obs_list, rewards, terminations, truncations, infos_list = self.env.chunk_step(
            chunk_actions
        )

        chunk_size = len(obs_list) if isinstance(obs_list, (list, tuple)) else 1
        for step_idx in range(chunk_size):
            step_action = (
                chunk_actions[:, step_idx]
                if isinstance(chunk_actions, (torch.Tensor, np.ndarray))
                and chunk_actions.ndim > 1
                else chunk_actions
            )
            step_obs = (
                obs_list[step_idx] if isinstance(obs_list, (list, tuple)) else obs_list
            )
            step_reward = (
                rewards[:, step_idx] if getattr(rewards, "ndim", 1) > 1 else rewards
            )
            step_term = (
                terminations[:, step_idx]
                if getattr(terminations, "ndim", 1) > 1
                else terminations
            )
            step_trunc = (
                truncations[:, step_idx]
                if getattr(truncations, "ndim", 1) > 1
                else truncations
            )
            step_info = (
                copy.deepcopy(infos_list[step_idx])
                if isinstance(infos_list, (list, tuple))
                else infos_list
            )
            self._record_step(
                step_action, step_obs, step_reward, step_term, step_trunc, step_info
            )
            self._maybe_flush(step_term, step_trunc)

        return obs_list, rewards, terminations, truncations, infos_list

    def close(self):
        if self._closed:
            return None
        self._closed = True
        self._finalize_lerobot()
        self._wait_futures()
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        if hasattr(self.env, "close"):
            return self.env.close()
        return None

    def _new_buffer(self) -> dict[str, Any]:
        return {
            "observations": [],
            "actions": [],
            "rewards": [],
            "terminated": [],
            "truncated": [],
            "infos": [],
            "segment_ids": [],
            "identity": None,
        }

    def _seed_reset_frame(self, env_idx: int, env_obs: Any) -> None:
        """Seed a fresh buffer with the post-reset state-aligned entry.

        State-aligned fields (observations / rewards / terminated / truncated /
        infos) get a leading reset entry; action-aligned fields (actions,
        segment_ids) stay empty and fill on the first regular step.
        """
        buf = self._buffers[env_idx]
        buf["observations"].append(env_obs)
        buf["rewards"].append(0.0)
        buf["terminated"].append(False)
        buf["truncated"].append(False)
        buf["infos"].append({})

    def _record_reset_obs(self, obs) -> None:
        """Record the initial observation from reset into every env's buffer."""
        for env_idx in range(self.num_envs):
            self._seed_reset_frame(env_idx, self._slice_copy(obs, env_idx))

    def _record_reset_identities(self) -> None:
        for env_idx in range(self.num_envs):
            self._record_reset_identity(env_idx)

    def _record_reset_identity(self, env_idx: int) -> None:
        identity = {
            "task_id": self._env_identity_value("task_ids", env_idx),
            "init_state_id": self._env_identity_value("trial_ids", env_idx),
            "reset_state_id": self._env_identity_value("reset_state_ids", env_idx),
        }
        key = (identity["task_id"], identity["init_state_id"])
        repeat = self._identity_occurrences.get(key, 0)
        self._identity_occurrences[key] = repeat + 1
        identity["episode_repeat"] = repeat
        policy_rng_replica_id = self._env_identity_value(
            "_action_rng_replica_ids", env_idx
        )
        if policy_rng_replica_id >= 0:
            identity["policy_rng_replica_id"] = policy_rng_replica_id
        self._buffers[env_idx]["identity"] = identity

    def _env_identity_value(self, name: str, env_idx: int) -> int:
        current = self.env
        seen = set()
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            if hasattr(current, name):
                value = self._slice_data(getattr(current, name), env_idx)
                array = np.asarray(self._to_numpy(value)).reshape(-1)
                if array.size == 1:
                    return int(array[0])
            current = getattr(current, "env", None)
        return -1

    @staticmethod
    def _bool_from_env_info(env_info: Any, key: str) -> bool:
        """Read a per-env bool flag (scalar / 0-d / size-1 array all OK)."""
        if not isinstance(env_info, dict) or env_info.get(key) is None:
            return False
        return bool(np.asarray(env_info[key]).any())

    def _record_step(self, action, obs, reward, terminated, truncated, info) -> None:
        """Record one transition into every env's buffer."""
        self._global_step += 1

        has_final_obs = isinstance(info, dict) and "final_observation" in info
        if has_final_obs:
            final_observation = info["final_observation"]
            final_info_batch = info["final_info"]
            info_no_reset = copy.deepcopy(info)
            info_no_reset.pop("final_observation")
            info_no_reset.pop("final_info")

        for env_idx in range(self.num_envs):
            # Auto-reset envs store the pre-reset obs in info["final_observation"];
            # the current `obs` is the post-reset obs for the *next* episode.
            # Only use final_observation for envs that are actually done this step.
            env_done = self._scalar_flag(terminated, env_idx) or self._scalar_flag(
                truncated, env_idx
            )
            if has_final_obs and env_done:
                env_obs = self._slice_copy(final_observation, env_idx)
                env_info = self._slice_copy(final_info_batch, env_idx)
                self._pending_obs[env_idx] = self._slice_copy(obs, env_idx)
                self._pending_info[env_idx] = self._slice_copy(info_no_reset, env_idx)
                if "intervene_action" in env_info:
                    env_info["intervene_action"] = env_info["intervene_action"][-1]
                    env_info["intervene_flag"] = env_info["intervene_flag"][-1]
            else:
                env_obs = self._slice_copy(obs, env_idx)
                env_info = self._slice_copy(info, env_idx)
                if "final_observation" in env_info:
                    env_info.pop("final_observation")
                    env_info.pop("final_info")

            record_reset = self._bool_from_env_info(env_info, "record_reset")
            pre_record = self._bool_from_env_info(env_info, "pre_record")

            if record_reset:
                self._buffers[env_idx] = self._new_buffer()
                self._episode_success[env_idx] = False
                self._segment_ids[env_idx] = 0
                self._seed_reset_frame(env_idx, env_obs)
                continue

            if pre_record:
                continue

            if self._bool_from_env_info(env_info, "segment_advance"):
                self._segment_ids[env_idx] += 1

            buf = self._buffers[env_idx]
            buf["observations"].append(env_obs)
            buf["actions"].append(self._slice_copy(action, env_idx))
            buf["rewards"].append(self._slice_copy(reward, env_idx))
            buf["terminated"].append(self._slice_copy(terminated, env_idx))
            buf["truncated"].append(self._slice_copy(truncated, env_idx))
            buf["infos"].append(env_info)
            buf["segment_ids"].append(int(self._segment_ids[env_idx]))

            self._update_success(env_idx, self._slice_data(env_info, env_idx))

    def _reset_env_buffer(self, env_idx: int) -> None:
        """Advance episode counter, clear the buffer, and carry over pending obs."""
        self._episode_ids[env_idx] += 1
        self._buffers[env_idx] = self._new_buffer()
        self._episode_success[env_idx] = False
        self._segment_ids[env_idx] = 0
        self._record_reset_identity(env_idx)

        if self._pending_obs[env_idx] is not None:
            self._buffers[env_idx]["observations"].append(self._pending_obs[env_idx])
            self._pending_obs[env_idx] = None

            if self._pending_info[env_idx] is not None:
                self._buffers[env_idx]["infos"].append(self._pending_info[env_idx])
                self._pending_info[env_idx] = None
            else:
                self._buffers[env_idx]["infos"].append({})

            self._buffers[env_idx]["rewards"].append(0.0)
            self._buffers[env_idx]["terminated"].append(False)
            self._buffers[env_idx]["truncated"].append(False)

    def _maybe_flush(self, terminated, truncated) -> None:
        """Save finished episodes and reset their buffers."""
        for env_idx in range(self.num_envs):
            is_success = self._get_episode_success(self._buffers[env_idx], env_idx)
            done_by_term = self._scalar_flag(terminated, env_idx)
            done_by_trunc = self._scalar_flag(truncated, env_idx)
            if self.only_success:
                if is_success and done_by_term:
                    self._flush_episode(env_idx, is_success)
                    self._reset_env_buffer(env_idx)
                else:
                    if done_by_trunc:
                        self._reset_env_buffer(env_idx)
            else:
                if done_by_term or done_by_trunc:
                    self._flush_episode(env_idx, is_success)
                    self._reset_env_buffer(env_idx)

    def _flush_episode(self, env_idx: int, is_success: bool) -> None:
        """Dispatch a completed episode to the appropriate format writer."""
        self.logger.info(f"Flush env {env_idx}")
        buf = self._buffers[env_idx]
        if not buf["actions"]:
            return
        if (
            self.expected_episode_steps is not None
            and len(buf["actions"]) != self.expected_episode_steps
        ):
            raise RuntimeError(
                f"episode has {len(buf['actions'])} actions; expected "
                f"{self.expected_episode_steps}"
            )

        if self.export_format == "lerobot":
            ep_data = self._buffer_to_lerobot_ep(buf, env_idx, is_success)
            if ep_data is not None:
                paired_capture = (
                    self._buffer_to_paired_capture(buf, env_idx, is_success)
                    if self.save_paired_capture
                    else None
                )
                if paired_capture is None:
                    self._submit(self._write_lerobot_episode, ep_data)
                else:
                    self._submit(
                        self._write_lerobot_episode,
                        ep_data,
                        paired_capture,
                    )
        else:
            episode_data = self._copy(
                {
                    "rank": self.rank,
                    "env_idx": env_idx,
                    "episode_id": self._episode_ids[env_idx],
                    "step": self._global_step,
                    "success": is_success,
                    "observations": buf["observations"],
                    "actions": buf["actions"],
                    "rewards": buf["rewards"],
                    "terminated": buf["terminated"],
                    "truncated": buf["truncated"],
                    "infos": buf["infos"],
                }
            )
            label = "success" if is_success else "fail"
            filename = (
                f"rank_{self.rank}_env_{env_idx}_"
                f"episode_{self._episode_ids[env_idx]}_"
                f"step_{self._global_step}_"
                f"{label}.pkl"
            )
            self._submit(
                self._write_pickle, os.path.join(self.save_dir, filename), episode_data
            )

    def _buffer_to_lerobot_ep(
        self, buf: dict, env_idx: int, is_success: bool
    ) -> Optional[list[dict[str, Any]]]:
        """Convert one action-aligned episode buffer into LeRobot frames."""
        actions = buf["actions"]
        rewards = buf["rewards"]
        terminated = buf["terminated"]
        truncated = buf["truncated"]
        infos = buf["infos"]
        obs_steps = buf["observations"]
        seg_ids = buf.get("segment_ids", [])
        if not actions:
            return None
        expected_state_aligned = len(actions) + 1
        if self.require_complete_frames and any(
            len(values) != expected_state_aligned
            for values in (obs_steps, rewards, terminated, truncated, infos)
        ):
            raise RuntimeError(
                "complete LeRobot export requires one reset entry plus one "
                "state-aligned entry per action"
            )
        if self.lerobot_frame_alignment == "post_action":
            frame_observations = obs_steps[1 : len(actions) + 1]
        else:
            frame_observations = obs_steps[: len(actions)]
        task_desc = self._extract_task_description(buf, env_idx)
        identity = buf.get("identity") or {}
        if self.require_complete_frames and self.include_transition_metadata:
            missing_identity = [
                key
                for key in ("task_id", "init_state_id", "reset_state_id")
                if int(identity.get(key, -1)) < 0
            ]
            if missing_identity:
                raise RuntimeError(
                    "complete LeRobot export is missing identity fields: "
                    f"{missing_identity}"
                )

        state_key = "observation.state" if self.lerobot_standard_keys else "state"
        action_key = "action" if self.lerobot_standard_keys else "actions"
        image_key = (
            "observation.images.image" if self.lerobot_standard_keys else "image"
        )
        wrist_key = (
            "observation.images.wrist_image"
            if self.lerobot_standard_keys
            else "wrist_image"
        )
        extra_view_key = (
            "observation.images.extra_view_image"
            if self.lerobot_standard_keys
            else "extra_view_image"
        )
        steps: list[dict[str, Any]] = []
        first_done_step: Optional[int] = None
        for i, action in enumerate(actions):
            obs = frame_observations[i] if i < len(frame_observations) else None
            image, wrist_image, extra_view_image, state = self._extract_obs_image_state(
                obs
            )
            # Overwrite action with intervene action if present.
            np_action = self._to_numpy(action)
            transition_index = i + 1
            raw_info = infos[transition_index]
            if isinstance(raw_info, dict) and "final_info" in raw_info:
                if self.require_complete_frames:
                    raise RuntimeError(
                        f"frame {i} still carries final_info after auto-reset handling"
                    )
                self.logger.warning("collect_episode: dropping frame %d", i)
                continue
            info_with_intervene = copy.deepcopy(raw_info)

            if (
                "intervene_flag" in info_with_intervene
                and "intervene_action" in info_with_intervene
            ):
                if info_with_intervene["intervene_flag"].all():
                    np_action = self._to_numpy(info_with_intervene["intervene_action"])
            missing_required = state is None or np_action is None
            missing_required |= self.require_complete_frames and image is None
            missing_required |= (
                self.require_complete_frames
                and self.lerobot_use_videos
                and wrist_image is None
            )
            if missing_required:
                if self.require_complete_frames:
                    raise RuntimeError(
                        f"complete LeRobot export is missing frame data at action {i}"
                    )
                continue
            intervene_flag = self._intervene_flag_from_info(info_with_intervene)
            seg_id = int(seg_ids[i]) if i < len(seg_ids) else 0
            step_terminated = bool(self._to_bool_scalar(terminated[transition_index]))
            step_truncated = bool(self._to_bool_scalar(truncated[transition_index]))
            frame: dict[str, Any] = {
                state_key: np.asarray(state).astype(np.float32),
                action_key: np.asarray(np_action).astype(np.float32).flatten(),
                "task": task_desc,
                "is_success": np.array([is_success], dtype=bool),
                "done": np.array([step_terminated or step_truncated], dtype=bool),
                "intervene_flag": np.array([intervene_flag], dtype=bool),
                "segment_id": np.array([seg_id], dtype=np.uint8),
            }
            if self.include_transition_metadata:
                reward = np.asarray(
                    self._to_numpy(rewards[transition_index]), dtype=np.float32
                ).reshape(-1)
                success_once = self._extract_success_from_info(info_with_intervene)
                frame.update(
                    {
                        "reward": np.array(
                            [float(reward[0]) if reward.size else 0.0],
                            dtype=np.float32,
                        ),
                        "terminated": np.array([step_terminated], dtype=bool),
                        "truncated": np.array([step_truncated], dtype=bool),
                        "success_once": np.array(
                            [bool(success_once) if success_once is not None else False],
                            dtype=bool,
                        ),
                        "task_id": np.array(
                            [int(identity.get("task_id", -1))], dtype=np.int64
                        ),
                        "init_state_id": np.array(
                            [int(identity.get("init_state_id", -1))], dtype=np.int64
                        ),
                        "reset_state_id": np.array(
                            [int(identity.get("reset_state_id", -1))], dtype=np.int64
                        ),
                        "episode_repeat": np.array(
                            [int(identity.get("episode_repeat", -1))], dtype=np.int64
                        ),
                    }
                )
            if image is not None:
                frame[image_key] = self._to_uint8(np.asarray(image))
            for key, img in self._expand_multi_view_images(
                wrist_key, wrist_image
            ).items():
                frame[key] = self._to_uint8(np.asarray(img))
            for key, img in self._expand_multi_view_images(
                extra_view_key, extra_view_image
            ).items():
                frame[key] = self._to_uint8(np.asarray(img))
            steps.append(frame)
            if (step_terminated or step_truncated) and first_done_step is None:
                first_done_step = len(steps)
        if not steps:
            return None
        if not self.save_paired_capture:
            end = first_done_step if first_done_step is not None else len(steps)
            steps = steps[:end]
        steps[-1]["done"] = np.array([True], dtype=bool)
        if (
            self.expected_episode_steps is not None
            and len(steps) != self.expected_episode_steps
        ):
            raise RuntimeError(
                f"LeRobot episode has {len(steps)} complete frames; expected "
                f"{self.expected_episode_steps}"
            )
        return steps

    def _buffer_to_paired_capture(
        self,
        buf: dict[str, Any],
        env_idx: int,
        is_success: bool,
    ) -> dict[str, np.ndarray]:
        """Build the lossless x0/action sidecar for a paired real/WM replay."""
        actions = np.stack(
            [
                np.asarray(self._to_numpy(action), dtype=np.float32).reshape(-1)
                for action in buf["actions"]
            ]
        )
        if actions.shape != (self.expected_episode_steps, 7):
            raise RuntimeError(
                f"paired capture actions have shape {actions.shape}; expected "
                f"({self.expected_episode_steps}, 7)"
            )
        if not np.isfinite(actions).all():
            raise RuntimeError("paired capture actions contain non-finite values")

        observations = buf["observations"]
        if len(observations) != len(actions) + 1:
            raise RuntimeError(
                "paired capture requires x0 plus one post-action observation per action"
            )
        x0_front, x0_wrist, _extra, _state = self._extract_obs_image_state(
            observations[0]
        )
        if x0_front is None or x0_wrist is None:
            raise RuntimeError("paired capture x0 is missing front or wrist pixels")
        x0_front = self._to_uint8(np.asarray(x0_front))
        x0_wrist = self._to_uint8(np.asarray(x0_wrist))
        expected_image_shape = (256, 256, 3)
        if (
            x0_front.shape != expected_image_shape
            or x0_wrist.shape != expected_image_shape
        ):
            raise RuntimeError(
                "paired capture x0 front/wrist must both have shape "
                f"{expected_image_shape}"
            )

        infos = buf["infos"]
        if len(infos) != len(actions) + 1:
            raise RuntimeError(
                "paired capture requires one transition info entry per action"
            )
        first_success_step = next(
            (
                action_index
                for action_index, info in enumerate(infos[1:], start=1)
                if isinstance(info, dict)
                and self._extract_success_from_info(info) is True
            ),
            None,
        )
        if is_success != (first_success_step is not None):
            raise RuntimeError(
                "paired capture success disagrees with the first successful action"
            )

        identity = buf.get("identity") or {}
        identity_values = {
            key: int(identity.get(key, -1))
            for key in (
                "task_id",
                "init_state_id",
                "reset_state_id",
                "episode_repeat",
            )
        }
        if any(value < 0 for value in identity_values.values()):
            raise RuntimeError(
                f"paired capture has incomplete identity: {identity_values}"
            )
        if self.policy_version is None:
            raise RuntimeError("paired capture has no policy_version")

        policy_rng_replica_id = identity.get("policy_rng_replica_id")
        policy_rng_identity = (
            {}
            if policy_rng_replica_id is None
            else {
                "policy_rng_replica_id": np.array(
                    int(policy_rng_replica_id), dtype=np.int64
                )
            }
        )

        return {
            "schema_version": np.array(1, dtype=np.int64),
            "video_frame_alignment": np.array("post_action"),
            "task_name": np.array(self._extract_task_description(buf, env_idx)),
            **{
                key: np.array(value, dtype=np.int64)
                for key, value in identity_values.items()
            },
            "fifo_entry": np.array(identity_values["reset_state_id"], dtype=np.int64),
            "replica": np.array(identity_values["episode_repeat"], dtype=np.int64),
            **policy_rng_identity,
            "policy_version": np.array(self.policy_version, dtype=np.int64),
            "real_success": np.array(is_success, dtype=bool),
            "first_success_step": np.array(
                first_success_step if first_success_step is not None else -1,
                dtype=np.int64,
            ),
            "x0_front": x0_front,
            "x0_wrist": x0_wrist,
            "actions": actions,
        }

    def _ensure_lerobot_writer(self, ep_data: dict):
        """Get-or-create the LeRobot writer. Must be called under ``_lerobot_lock``."""
        from rlinf.data.lerobot_writer import LeRobotDatasetWriter

        if self._lerobot_writer is None:
            self._lerobot_writer = LeRobotDatasetWriter()
        shard_id = self._next_shard_id

        if self._lerobot_writer.dataset is None:
            first = ep_data[0]
            state_key = "observation.state" if self.lerobot_standard_keys else "state"
            action_key = "action" if self.lerobot_standard_keys else "actions"
            image_key = (
                "observation.images.image" if self.lerobot_standard_keys else "image"
            )
            wrist_key = (
                "observation.images.wrist_image"
                if self.lerobot_standard_keys
                else "wrist_image"
            )
            extra_view_key = (
                "observation.images.extra_view_image"
                if self.lerobot_standard_keys
                else "extra_view_image"
            )
            wrist_image_keys = self._collect_image_keys(first, wrist_key)
            extra_view_image_keys = self._collect_image_keys(first, extra_view_key)
            dataset_root = Path(
                self.save_dir,
                f"rank_{self.rank}",
                f"id_{shard_id}",
            )
            self._lerobot_writer.create(
                repo_id=str(dataset_root),
                robot_type=self.robot_type,
                fps=self.fps,
                image_shape=first[image_key].shape if image_key in first else None,
                state_dim=int(first[state_key].shape[-1]),
                action_dim=int(first[action_key].shape[-1]),
                has_image=image_key in first,
                wrist_image_keys=wrist_image_keys,
                extra_view_image_keys=extra_view_image_keys,
                has_intervene_flag="intervene_flag" in first,
                has_segment_id="segment_id" in first,
                use_videos=self.lerobot_use_videos,
                standard_feature_keys=self.lerobot_standard_keys,
                include_transition_metadata=self.include_transition_metadata,
            )
            self._active_lerobot_root = dataset_root
            self._active_shard_episode_count = 0
            self._next_shard_id = shard_id + 1
        return self._lerobot_writer

    @staticmethod
    def _collect_image_keys(
        frame: dict[str, Any],
        prefix: str,
    ) -> dict[str, tuple[int, ...]]:
        """Return ``{key: (H, W, C)}`` for all frame keys matching *prefix*.

        Matches both the bare ``prefix`` (e.g. ``wrist_image``) and indexed
        variants (``wrist_image/0``, ``wrist_image/1``, …).
        """
        return {
            k: tuple(frame[k].shape)
            for k in frame
            if (k == prefix or k.startswith(f"{prefix}-"))
            and isinstance(frame[k], np.ndarray)
            and frame[k].ndim == 3
        }

    def _write_lerobot_episode(
        self,
        ep_data: list[dict[str, Any]],
        paired_capture: Optional[dict[str, np.ndarray]] = None,
    ) -> None:
        with self._lerobot_lock:
            writer = self._ensure_lerobot_writer(ep_data)
            writer.add_episode(ep_data)
            if paired_capture is not None:
                if self._active_lerobot_root is None:
                    raise RuntimeError("paired capture has no active LeRobot shard")
                self._write_paired_capture(
                    self._active_lerobot_root,
                    self._active_shard_episode_count,
                    paired_capture,
                )
                self._active_shard_episode_count += 1
            self._episodes_written += 1
            count = self._episodes_written
            if self.finalize_interval > 0 and count % self.finalize_interval == 0:
                writer.finalize()

    @staticmethod
    def _write_paired_capture(
        dataset_root: Path,
        episode_index: int,
        capture: dict[str, np.ndarray],
    ) -> None:
        capture_dir = dataset_root / "paired_capture"
        capture_dir.mkdir(parents=True, exist_ok=True)
        destination = capture_dir / f"episode_{episode_index:06d}.npz"
        partial = capture_dir / f".{destination.name}.partial-{os.getpid()}"
        if destination.exists() or partial.exists():
            raise FileExistsError(destination if destination.exists() else partial)
        try:
            with partial.open("xb") as stream:
                np.savez_compressed(stream, **capture)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(partial, destination)
        finally:
            partial.unlink(missing_ok=True)

    def _patch_paired_capture_info(self) -> None:
        if not self.save_paired_capture:
            return
        if self._active_lerobot_root is None:
            raise RuntimeError("paired capture has no finalized LeRobot shard")
        root = self._active_lerobot_root
        captures = sorted((root / "paired_capture").glob("episode_*.npz"))
        if len(captures) != self._active_shard_episode_count:
            raise RuntimeError(
                f"paired capture has {len(captures)} sidecars; expected "
                f"{self._active_shard_episode_count}"
            )
        info_path = root / "meta" / "info.json"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if int(info.get("total_episodes", -1)) != len(captures):
            raise RuntimeError("paired capture sidecars do not match info.json")
        info.update(
            {
                "paired_capture_path": (
                    "paired_capture/episode_{episode_index:06d}.npz"
                ),
                "paired_capture_schema_version": 1,
                "paired_capture_policy_version": self.policy_version,
                "video_frame_alignment": "post_action",
            }
        )
        partial = info_path.with_name(f".{info_path.name}.partial-{os.getpid()}")
        if partial.exists():
            raise FileExistsError(partial)
        try:
            with partial.open("x", encoding="utf-8") as stream:
                json.dump(info, stream, indent=4, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(partial, info_path)
        finally:
            partial.unlink(missing_ok=True)

    def _finalize_lerobot(self) -> None:
        """Drain pending futures then write the LeRobot dataset metadata."""
        if self.export_format != "lerobot":
            return
        self._wait_futures()
        with self._lerobot_lock:
            if self._lerobot_writer is not None:
                self._lerobot_writer.finalize()
                self._patch_paired_capture_info()
                self._lerobot_writer = None

    def _write_pickle(self, save_path: str, episode_data: dict) -> None:
        with open(save_path, "wb") as f:
            pickle.dump(episode_data, f)

    def _submit(self, fn, *args) -> None:
        if self._executor is None:
            return
        self._futures.append(self._executor.submit(fn, *args))
        self.logger.info(f"Futures queue length: {len(self._futures)}")
        self._drain_futures()

    def _drain_futures(self) -> None:
        remaining = []
        for f in self._futures:
            if f.done():
                f.result()
            else:
                remaining.append(f)
        self._futures = remaining

    def _wait_futures(self) -> None:
        for f in self._futures:
            f.result()
        self._futures = []

    def _finalize_on_exit(self) -> None:
        self.close()

    def _update_success(self, env_idx: int, env_info) -> None:
        """Update the per-env success flag from a single-env info dict."""
        if not isinstance(env_info, dict):
            return

        success = self._extract_success_from_info(env_info)
        if success is not None:
            # Keep success sticky during an episode.
            self._episode_success[env_idx] = self._episode_success[env_idx] or success

    def _get_episode_success(self, buf: dict, env_idx: int) -> bool:
        """Determine final episode success by scanning recorded info dicts.

        Checks (in priority order): ``final_info``, ``episode``, and the root
        info dict, looking for ``success_once``, ``success_at_end``, and
        ``success`` keys. Falls back to the incrementally-updated
        ``_episode_success`` flag.
        """
        if self._episode_success[env_idx]:
            return True

        found_any = False
        is_success = False

        for info in buf["infos"]:
            if not isinstance(info, dict):
                continue
            success = self._extract_success_from_info(info)
            if success is not None:
                found_any = True
                is_success = is_success or success

        if found_any:
            return is_success
        return self._episode_success[env_idx]

    @staticmethod
    def _intervene_flag_from_info(info: Any) -> bool:
        """Whether this timestep used human / expert intervention (per-env info)."""
        if not isinstance(info, dict):
            return False
        val = info.get("intervene_flag")
        if val is None:
            return False
        arr = CollectEpisode._to_numpy(val)
        if arr is None:
            return False
        return bool(np.asarray(arr, dtype=bool).reshape(-1).any())

    @staticmethod
    def _to_bool_scalar(val) -> Optional[bool]:
        if val is None:
            return None
        if isinstance(val, torch.Tensor):
            if val.numel() != 1:
                return None
            return bool(val.item())
        if isinstance(val, np.ndarray):
            if val.size != 1:
                return None
            return bool(val.reshape(-1)[0])
        return bool(val)

    def _extract_success_from_source(self, src) -> Optional[bool]:
        if not isinstance(src, dict):
            return None
        for key in ("success_once", "success_at_end", "success"):
            val = self._to_bool_scalar(src.get(key))
            if val is not None:
                return val
        return None

    def _extract_success_from_info(self, info: dict) -> Optional[bool]:
        """Extract success with episode-level fields taking priority."""
        episode_values: list[bool] = []

        final_info = info.get("final_info", None)
        if isinstance(final_info, dict):
            final_info_success = self._extract_success_from_source(final_info)
            if final_info_success is not None:
                episode_values.append(final_info_success)
            final_episode_success = self._extract_success_from_source(
                final_info.get("episode")
            )
            if final_episode_success is not None:
                episode_values.append(final_episode_success)

        current_episode_success = self._extract_success_from_source(info.get("episode"))
        if current_episode_success is not None:
            episode_values.append(current_episode_success)

        if episode_values:
            return any(episode_values)

        return self._extract_success_from_source(info)

    def _extract_task_description(self, buf: dict, env_idx: int) -> str:
        for obs in reversed(buf["observations"]):
            if not isinstance(obs, dict) or "task_descriptions" not in obs:
                continue
            desc = obs["task_descriptions"]
            if isinstance(desc, (list, tuple)):
                return str(desc[env_idx] if len(desc) == self.num_envs else desc[0])
            return str(desc)
        return "unknown task"

    def _extract_obs_image_state(self, obs):
        """Return ``(image, wrist_image, extra_view_image, state)`` from an obs dict.

        ``wrist_image`` and ``extra_view_image`` are returned as raw numpy
        arrays and may have shape ``[H, W, C]`` *or* ``[N, H, W, C]``.
        Use :meth:`_expand_multi_view_images` to fan them out into
        individually-keyed views before writing.
        """
        if not isinstance(obs, dict):
            return None, None, None, None
        image = obs.get("main_images", obs.get("image", obs.get("full_image")))
        wrist_image = obs.get("wrist_images", obs.get("wrist_image"))
        extra_view_image = obs.get("extra_view_images", obs.get("extra_view_image"))
        state = obs.get("states", obs.get("state"))
        return (
            self._to_numpy(image),
            self._to_numpy(wrist_image),
            self._to_numpy(extra_view_image),
            self._to_numpy(state),
        )

    @staticmethod
    def _expand_multi_view_images(
        base_key: str,
        arr: Optional[np.ndarray],
    ) -> dict[str, np.ndarray]:
        """Expand a potentially batched image array into per-view entries.

        * ``[H, W, C]``           → ``{base_key: img}``
        * ``[1, H, W, C]``        → ``{base_key: img[0]}``
        * ``[N, H, W, C]`` (N>1)  → ``{base_key-0: img[0], …, base_key-N-1: img[N-1]}``
        """
        if arr is None:
            return {}
        if arr.ndim == 3:
            return {base_key: arr}
        if arr.ndim == 4:
            if arr.shape[0] == 1:
                return {base_key: arr[0]}
            return {f"{base_key}-{i}": arr[i] for i in range(arr.shape[0])}
        return {base_key: arr}

    def _slice_data(self, data, env_idx: int):
        """Slice batched data for a single env without copying."""
        if isinstance(data, torch.Tensor):
            return (
                data[env_idx]
                if data.dim() > 0 and data.shape[0] == self.num_envs
                else data
            )
        if isinstance(data, np.ndarray):
            return (
                data[env_idx]
                if data.ndim > 0 and data.shape[0] == self.num_envs
                else data
            )
        if isinstance(data, dict):
            return {k: self._slice_data(v, env_idx) for k, v in data.items()}
        if isinstance(data, list):
            return data[env_idx] if len(data) == self.num_envs else data
        return data

    def _slice_copy(self, data, env_idx: int):
        """Slice batched data for a single env and deep-copy the result."""
        return self._copy(self._slice_data(data, env_idx))

    def _scalar_flag(self, flags, env_idx: int) -> bool:
        """Extract a boolean flag for ``env_idx`` from a batched flag."""
        if isinstance(flags, torch.Tensor):
            if flags.dim() > 1:
                return bool(flags[env_idx, -1].item())
            if flags.dim() == 1 and flags.shape[0] == self.num_envs:
                return bool(flags[env_idx].item())
            return bool(flags.item())
        if isinstance(flags, np.ndarray):
            if flags.ndim > 0 and flags.shape[0] == self.num_envs:
                return bool(flags[env_idx])
            return bool(flags)
        return bool(flags)

    @staticmethod
    def _to_numpy(data) -> Optional[np.ndarray]:
        if data is None:
            return None
        if isinstance(data, np.ndarray):
            return data
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        return np.asarray(data)

    @staticmethod
    def _to_uint8(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr
        return (
            (arr * 255).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        )

    def _copy(self, data):
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().clone()
        if isinstance(data, np.ndarray):
            return data.copy()
        if isinstance(data, dict):
            return {k: self._copy(v) for k, v in data.items()}
        if isinstance(data, list):
            return [self._copy(item) for item in data]
        if isinstance(data, tuple):
            return tuple(self._copy(item) for item in data)
        return data

    def _show_goal_site_visual(self) -> None:
        """Unhide the goal site in environments that support it."""
        if not self.show_goal_site:
            return

        unwrapped = self.env
        while hasattr(unwrapped, "env"):
            unwrapped = unwrapped.env
        if hasattr(unwrapped, "unwrapped"):
            unwrapped = unwrapped.unwrapped

        if not hasattr(unwrapped, "goal_site"):
            return

        goal_site = unwrapped.goal_site
        if hasattr(unwrapped, "_hidden_objects"):
            while goal_site in unwrapped._hidden_objects:
                unwrapped._hidden_objects.remove(goal_site)
        if hasattr(goal_site, "show_visual"):
            goal_site.show_visual()

    def update_reset_state_ids(self):
        if hasattr(self.env, "update_reset_state_ids"):
            self.env.update_reset_state_ids()
