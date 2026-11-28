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

"""Temporal contract for state-free N2 and YAM DreamDojo rollout."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

YAM_ACTION_DIM = 14
YAM_ACTION_ORDER = (
    "gripper_L",
    "gripper_R",
    "joint_L_0",
    "joint_L_1",
    "joint_L_2",
    "joint_L_3",
    "joint_L_4",
    "joint_L_5",
    "joint_R_0",
    "joint_R_1",
    "joint_R_2",
    "joint_R_3",
    "joint_R_4",
    "joint_R_5",
)

YAM_POLICY_PLAN_LENGTH = 48
YAM_DOJO_FUTURE_ACTIONS = 24
YAM_COMMITTED_ACTIONS = 20
YAM_ACTION_HISTORY_LENGTH = 11
YAM_DOJO_INTERVAL = 2
YAM_DOJO_CONDITION_OFFSETS = (-8, -6, -4, -2, 0)
YAM_DOJO_PREDICTION_OFFSETS = tuple(range(2, 25, YAM_DOJO_INTERVAL))
YAM_N2_VISUAL_OFFSETS = (-24, -18, -12, -6, 0)
YAM_MAX_NATIVE_FRAME = 600


def compose_yam_views(
    top: np.ndarray,
    right: np.ndarray,
    left: np.ndarray,
    bottom: np.ndarray,
) -> np.ndarray:
    """Compose four equally sized RGB views as ``top|right / left|bottom``."""
    views = tuple(np.asarray(view) for view in (top, right, left, bottom))
    if any(view.shape != views[0].shape for view in views[1:]):
        raise ValueError("all four YAM views must have the same shape")
    if views[0].ndim < 3 or views[0].shape[-1] != 3:
        raise ValueError("YAM views must end in HWC RGB dimensions")
    upper = np.concatenate((views[0], views[1]), axis=-2)
    lower = np.concatenate((views[2], views[3]), axis=-2)
    return np.concatenate((upper, lower), axis=-3)


def split_yam_views(composite: np.ndarray) -> dict[str, np.ndarray]:
    """Split a ``top|right / left|bottom`` composite into its four views."""
    value = np.asarray(composite)
    if value.ndim < 3 or value.shape[-1] != 3:
        raise ValueError("YAM composite must end in HWC RGB dimensions")
    height, width = value.shape[-3:-1]
    if height % 2 or width % 2:
        raise ValueError("YAM composite height and width must be even")
    half_height = height // 2
    half_width = width // 2
    return {
        "top": value[..., :half_height, :half_width, :],
        "right": value[..., :half_height, half_width:, :],
        "left": value[..., half_height:, :half_width, :],
        "bottom": value[..., half_height:, half_width:, :],
    }


@dataclass(frozen=True)
class YamN2PolicyInput:
    """Five-frame state-free N2 input at one native-frame anchor."""

    anchor_frame: int
    frame_timestamps: tuple[int, ...]
    frames: np.ndarray
    decode_reference_action: np.ndarray

    @property
    def views(self) -> dict[str, np.ndarray]:
        """Return the five-frame composite split into four camera streams."""
        return split_yam_views(self.frames)

    def as_env_obs(self, task_description: str) -> dict[str, object]:
        """Build the raw batched observation accepted by the RLinf N2 bridge."""
        views = self.views
        return {
            "top_images": views["top"][None],
            "left_images": views["left"][None],
            "right_images": views["right"][None],
            "bottom_images": views["bottom"][None],
            "states": self.decode_reference_action[None],
            "task_descriptions": [str(task_description)],
        }


@dataclass(frozen=True)
class YamDojoRequest:
    """One aligned 5-condition/12-prediction DreamDojo request."""

    anchor_frame: int
    condition_timestamps: tuple[int, ...]
    prediction_timestamps: tuple[int, ...]
    action_history_timestamps: tuple[int, ...]
    future_action_timestamps: tuple[int, ...]
    context_obs: np.ndarray
    action_baseline: np.ndarray
    history_actions: np.ndarray
    action_chunk: np.ndarray
    commit_actions: np.ndarray
    valid_commit_action_count: int

    def as_world_model_kwargs(self) -> dict[str, object]:
        """Return fields consumed by the legacy YAM ``WorldModelWorkItem``."""
        return {
            "context_obs": self.context_obs,
            "action_chunk": self.action_chunk,
            "state_baseline": self.action_baseline,
            "history_actions": self.history_actions,
            "committed_frames": self.anchor_frame,
            "valid_action_count": self.valid_commit_action_count,
        }


@dataclass(frozen=True)
class YamCommittedChunk:
    """The non-speculative frames and actions accepted from one request."""

    frame_timestamps: tuple[int, ...]
    frames: np.ndarray
    action_timestamps: tuple[int, ...]
    actions: np.ndarray


@dataclass(frozen=True)
class YamGeneratedRollout:
    """All interval-two frames generated from one complete action sequence."""

    frame_timestamps: tuple[int, ...]
    frames: np.ndarray
    action_timestamps: tuple[int, ...]
    actions: np.ndarray


def normalize_yam_dojo_predictions(predicted_frames: np.ndarray) -> np.ndarray:
    """Return the 12 interval-two endpoint frames from a Dojo response.

    DreamDojo returns 12 model-rate frames when temporal upsampling is off.
    The existing GROOT legacy backend enables temporal upsampling and repeats
    each endpoint twice, yielding 24 native-rate rows.  In that case the last
    row of each two-frame bucket is the frame at ``+2,+4,...,+24``.
    """
    predictions = np.asarray(predicted_frames)
    model_frame_count = len(YAM_DOJO_PREDICTION_OFFSETS)
    if predictions.ndim < 1:
        raise ValueError("predicted_frames must have a temporal dimension")
    if predictions.shape[0] == model_frame_count:
        return predictions
    if predictions.shape[0] == model_frame_count * YAM_DOJO_INTERVAL:
        return predictions[YAM_DOJO_INTERVAL - 1 :: YAM_DOJO_INTERVAL]
    raise ValueError(
        "predicted_frames must contain 12 model-rate or 24 upsampled "
        f"native-rate frames, got {predictions.shape[0]}"
    )


class YamStateFreeRollout:
    """Advance N2 and DreamDojo with exact native-frame timestamp semantics.

    Absolute actions are indexed by their destination frame: action ``t+1``
    drives the transition ``t -> t+1``. DreamDojo receives 24 future native
    actions but only the first 20 are committed. Its interval-two predictions
    at offsets ``+22`` and ``+24`` are therefore speculative and discarded.
    """

    def __init__(
        self,
        *,
        frame_history: Mapping[int, np.ndarray],
        action_history: np.ndarray,
        anchor_frame: int = 0,
        max_native_frame: int = YAM_MAX_NATIVE_FRAME,
    ) -> None:
        self.anchor_frame = int(anchor_frame)
        self.max_native_frame = int(max_native_frame)
        if self.max_native_frame <= self.anchor_frame:
            raise ValueError("max_native_frame must be after anchor_frame")
        if self.max_native_frame > YAM_MAX_NATIVE_FRAME:
            raise ValueError("YAM rollout cannot extend past native frame 600")
        if (self.max_native_frame - self.anchor_frame) % YAM_COMMITTED_ACTIONS:
            raise ValueError("YAM rollout length must be divisible by 20")

        history = np.asarray(action_history, dtype=np.float32)
        expected_action_shape = (YAM_ACTION_HISTORY_LENGTH, YAM_ACTION_DIM)
        if history.shape != expected_action_shape:
            raise ValueError(
                f"action_history must have shape {expected_action_shape}, got {history.shape}"
            )
        if not np.isfinite(history).all():
            raise ValueError("action_history must contain only finite values")
        self._action_history = history.copy()

        self._frames = {
            int(timestamp): self._validate_frame(frame).copy()
            for timestamp, frame in frame_history.items()
        }
        if not self._frames:
            raise ValueError("frame_history must not be empty")
        shapes = {frame.shape for frame in self._frames.values()}
        if len(shapes) != 1:
            raise ValueError("all frame_history entries must have the same shape")
        self._frame_shape = next(iter(shapes))
        self._require_current_frames()

    @classmethod
    def from_initial_frame(
        cls,
        initial_frame: np.ndarray,
        initial_absolute_action: np.ndarray,
        *,
        max_native_frame: int = YAM_MAX_NATIVE_FRAME,
    ) -> YamStateFreeRollout:
        """Bootstrap a rest-state rollout from one image and one 14D action.

        The single image is repeated at all negative visual timestamps, and the
        initial absolute action is repeated for action timestamps ``-10..0``.
        This is the deterministic zero-velocity bootstrap for the one-image API.
        """
        frame = cls._validate_frame(initial_frame)
        action = np.asarray(initial_absolute_action, dtype=np.float32)
        if action.shape != (YAM_ACTION_DIM,) or not np.isfinite(action).all():
            raise ValueError("initial_absolute_action must be finite shape (14,)")
        offsets = set(YAM_DOJO_CONDITION_OFFSETS) | set(YAM_N2_VISUAL_OFFSETS)
        frames = {offset: frame.copy() for offset in offsets}
        actions = np.repeat(action[None], YAM_ACTION_HISTORY_LENGTH, axis=0)
        return cls(
            frame_history=frames,
            action_history=actions,
            max_native_frame=max_native_frame,
        )

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> np.ndarray:
        value = np.asarray(frame)
        if value.ndim != 3 or value.shape[-1] != 3:
            raise ValueError("YAM frames must have HWC RGB shape")
        if value.dtype != np.uint8:
            raise TypeError("YAM frames must use uint8 pixels")
        return value

    @property
    def is_complete(self) -> bool:
        """Whether the rollout has committed through its maximum frame."""
        return self.anchor_frame == self.max_native_frame

    @property
    def action_history_timestamps(self) -> tuple[int, ...]:
        """Absolute timestamps for the retained 11-action history."""
        return tuple(
            range(
                self.anchor_frame - YAM_ACTION_HISTORY_LENGTH + 1,
                self.anchor_frame + 1,
            )
        )

    @property
    def action_history(self) -> np.ndarray:
        """Return a copy of retained absolute actions at ``anchor-10..anchor``."""
        return self._action_history.copy()

    @property
    def retained_frame_timestamps(self) -> tuple[int, ...]:
        """Return timestamps currently retained in the visual ring."""
        return tuple(sorted(self._frames))

    def n2_policy_input(
        self, *, allow_complete: bool = False
    ) -> YamN2PolicyInput:
        """Build the exact five-frame state-free N2 visual history.

        Args:
            allow_complete: Permit reading the final committed history for a
                truncation bootstrap observation. The default keeps completed
                rollouts closed to further policy planning.
        """
        if self.is_complete and not allow_complete:
            raise RuntimeError("YAM rollout is already complete")
        timestamps = tuple(
            self.anchor_frame + offset for offset in YAM_N2_VISUAL_OFFSETS
        )
        return YamN2PolicyInput(
            anchor_frame=self.anchor_frame,
            frame_timestamps=timestamps,
            frames=np.stack([self._frames[timestamp] for timestamp in timestamps]),
            # This action is only a relative-joint decoder reference. It must not
            # be exposed as policy state conditioning in the state-free path.
            decode_reference_action=self._action_history[-1].copy(),
        )

    def prepare_dojo_request(self, policy_plan: np.ndarray) -> YamDojoRequest:
        """Turn one 48x14 absolute N2 plan into an aligned DreamDojo request."""
        if self.is_complete:
            raise RuntimeError("YAM rollout is already complete")
        plan = np.asarray(policy_plan, dtype=np.float32)
        expected_plan_shape = (YAM_POLICY_PLAN_LENGTH, YAM_ACTION_DIM)
        if plan.shape != expected_plan_shape:
            raise ValueError(
                f"policy_plan must have shape {expected_plan_shape}, got {plan.shape}"
            )
        if not np.isfinite(plan).all():
            raise ValueError("policy_plan must contain only finite values")

        remaining = self.max_native_frame - self.anchor_frame
        valid_commit = min(YAM_COMMITTED_ACTIONS, remaining)
        valid_future = min(YAM_DOJO_FUTURE_ACTIONS, remaining)
        action_chunk = plan[:YAM_DOJO_FUTURE_ACTIONS].copy()
        if valid_future < YAM_DOJO_FUTURE_ACTIONS:
            action_chunk[valid_future:] = action_chunk[valid_future - 1]

        condition_timestamps = tuple(
            self.anchor_frame + offset for offset in YAM_DOJO_CONDITION_OFFSETS
        )
        return YamDojoRequest(
            anchor_frame=self.anchor_frame,
            condition_timestamps=condition_timestamps,
            prediction_timestamps=tuple(
                self.anchor_frame + offset
                for offset in YAM_DOJO_PREDICTION_OFFSETS
            ),
            action_history_timestamps=self.action_history_timestamps,
            future_action_timestamps=tuple(
                range(
                    self.anchor_frame + 1,
                    self.anchor_frame + YAM_DOJO_FUTURE_ACTIONS + 1,
                )
            ),
            context_obs=np.stack(
                [self._frames[timestamp] for timestamp in condition_timestamps]
            ),
            action_baseline=self._action_history[0].copy(),
            history_actions=self._action_history.copy(),
            action_chunk=action_chunk,
            commit_actions=plan[:valid_commit].copy(),
            valid_commit_action_count=valid_commit,
        )

    def advance(
        self,
        request: YamDojoRequest,
        predicted_frames: np.ndarray,
    ) -> YamCommittedChunk:
        """Commit one request and discard its speculative ``+22/+24`` tail."""
        self._validate_request_is_current(request)
        predictions = normalize_yam_dojo_predictions(predicted_frames)
        expected_shape = (len(YAM_DOJO_PREDICTION_OFFSETS), *self._frame_shape)
        if predictions.shape != expected_shape:
            raise ValueError(
                f"predicted_frames must have shape {expected_shape}, got {predictions.shape}"
            )
        if predictions.dtype != np.uint8:
            raise TypeError("predicted_frames must use uint8 pixels")

        committed_pairs = [
            (timestamp, frame)
            for timestamp, offset, frame in zip(
                request.prediction_timestamps,
                YAM_DOJO_PREDICTION_OFFSETS,
                predictions,
                strict=True,
            )
            if offset <= request.valid_commit_action_count
        ]
        for timestamp, frame in committed_pairs:
            self._frames[timestamp] = frame.copy()

        old_anchor = self.anchor_frame
        self.anchor_frame += request.valid_commit_action_count
        combined_actions = np.concatenate(
            (self._action_history, request.commit_actions), axis=0
        )
        self._action_history = combined_actions[-YAM_ACTION_HISTORY_LENGTH:].copy()

        oldest_needed = self.anchor_frame + min(YAM_N2_VISUAL_OFFSETS)
        self._frames = {
            timestamp: frame
            for timestamp, frame in self._frames.items()
            if oldest_needed <= timestamp <= self.anchor_frame
        }
        if not self.is_complete:
            self._require_current_frames()

        frame_timestamps = tuple(timestamp for timestamp, _ in committed_pairs)
        committed_frame_array = np.stack([frame for _, frame in committed_pairs])
        return YamCommittedChunk(
            frame_timestamps=frame_timestamps,
            frames=committed_frame_array,
            action_timestamps=tuple(range(old_anchor + 1, self.anchor_frame + 1)),
            actions=request.commit_actions.copy(),
        )

    def _validate_request_is_current(self, request: YamDojoRequest) -> None:
        if request.anchor_frame != self.anchor_frame:
            raise ValueError("DreamDojo request anchor is stale")
        if request.action_history_timestamps != self.action_history_timestamps:
            raise ValueError("DreamDojo request action timestamps are stale")
        if not np.array_equal(request.history_actions, self._action_history):
            raise ValueError("DreamDojo request action history is stale")
        expected_conditions = tuple(
            self.anchor_frame + offset for offset in YAM_DOJO_CONDITION_OFFSETS
        )
        if request.condition_timestamps != expected_conditions:
            raise ValueError("DreamDojo request condition timestamps are stale")

    def _require_current_frames(self) -> None:
        required = {
            self.anchor_frame + offset
            for offset in (*YAM_DOJO_CONDITION_OFFSETS, *YAM_N2_VISUAL_OFFSETS)
        }
        missing = sorted(required - set(self._frames))
        if missing:
            raise ValueError(f"frame_history is missing required timestamps {missing}")


def rollout_yam_actions(
    initial_frame: np.ndarray,
    initial_absolute_action: np.ndarray,
    future_absolute_actions: np.ndarray,
    predict: Callable[[YamDojoRequest], np.ndarray],
) -> YamGeneratedRollout:
    """Generate every interval-two frame from an image and full action sequence.

    ``future_absolute_actions[i]`` is action ``i+1`` and drives native-frame
    transition ``i -> i+1``. The sequence length must be divisible by 20; the
    canonical maximum is 600. The callback receives exact DreamDojo requests
    and must return either 12 model-rate frames at offsets
    ``+2,+4,...,+24`` or the legacy backend's 24 repeated native-rate rows.
    """
    actions = np.asarray(future_absolute_actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != YAM_ACTION_DIM:
        raise ValueError("future_absolute_actions must have shape (frames, 14)")
    if not len(actions) or len(actions) % YAM_COMMITTED_ACTIONS:
        raise ValueError("future action length must be a positive multiple of 20")
    if not np.isfinite(actions).all():
        raise ValueError("future_absolute_actions must contain only finite values")

    rollout = YamStateFreeRollout.from_initial_frame(
        initial_frame,
        initial_absolute_action,
        max_native_frame=len(actions),
    )
    committed_chunks: list[YamCommittedChunk] = []
    while not rollout.is_complete:
        anchor = rollout.anchor_frame
        available = actions[anchor : anchor + YAM_POLICY_PLAN_LENGTH]
        policy_plan = np.empty(
            (YAM_POLICY_PLAN_LENGTH, YAM_ACTION_DIM), dtype=np.float32
        )
        policy_plan[: len(available)] = available
        policy_plan[len(available) :] = available[-1]
        request = rollout.prepare_dojo_request(policy_plan)
        committed_chunks.append(rollout.advance(request, predict(request)))

    return YamGeneratedRollout(
        frame_timestamps=tuple(
            timestamp
            for chunk in committed_chunks
            for timestamp in chunk.frame_timestamps
        ),
        frames=np.concatenate([chunk.frames for chunk in committed_chunks]),
        action_timestamps=tuple(range(1, len(actions) + 1)),
        actions=actions.copy(),
    )


def rollout_yam_n2_policy(
    initial_frame: np.ndarray,
    initial_absolute_action: np.ndarray,
    predict_policy: Callable[[YamN2PolicyInput], np.ndarray],
    predict_dojo: Callable[[YamDojoRequest], np.ndarray],
    *,
    max_native_frame: int = YAM_MAX_NATIVE_FRAME,
) -> YamGeneratedRollout:
    """Recursively couple state-free N2 replanning with DreamDojo prediction.

    ``predict_policy`` receives the exact five-frame N2 history and returns one
    48x14 absolute action plan. ``predict_dojo`` receives the aligned 24-action
    request. Every cycle commits 20 actions and ten interval-two frames.
    """
    rollout = YamStateFreeRollout.from_initial_frame(
        initial_frame,
        initial_absolute_action,
        max_native_frame=max_native_frame,
    )
    committed_chunks: list[YamCommittedChunk] = []
    while not rollout.is_complete:
        policy_plan = predict_policy(rollout.n2_policy_input())
        request = rollout.prepare_dojo_request(policy_plan)
        committed_chunks.append(rollout.advance(request, predict_dojo(request)))

    return YamGeneratedRollout(
        frame_timestamps=tuple(
            timestamp
            for chunk in committed_chunks
            for timestamp in chunk.frame_timestamps
        ),
        frames=np.concatenate([chunk.frames for chunk in committed_chunks]),
        action_timestamps=tuple(
            timestamp
            for chunk in committed_chunks
            for timestamp in chunk.action_timestamps
        ),
        actions=np.concatenate([chunk.actions for chunk in committed_chunks]),
    )
