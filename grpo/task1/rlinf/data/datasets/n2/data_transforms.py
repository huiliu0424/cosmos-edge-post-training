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

"""LIBERO -> GR00T-N2 observation converter.

Converts the RLinf rollout ``env_obs`` dict produced by ``LiberoEnv._wrap_obs``
into the nested ``Gr00tN2Policy``-compatible observation schema consumed by
``groot.core.policy.n2_policy.Gr00tN2Policy.get_action``:

    {
        "video":    {camera_key: np.ndarray(B, T_hist, H, W, C) uint8},
        "state":    {state_key:  np.ndarray(B, T_state, D)       float32},
        "language": {lang_key:   list[list[str]]                  len B, inner len 1},
    }

Camera feature names and history lengths are taken from the N2 processor's
``libero_sim`` modality config registered in
``groot.core.training.configs.data.embodiment_configs``:

    video:
        modality_keys: ["image", "wrist_image"]
        delta_indices: [0]          -> T_hist = 1
    state:
        modality_keys: ["x","y","z","roll","pitch","yaw","gripper"]
        delta_indices: [0]          -> T_state = 1
    language:
        modality_keys: ["annotation.human.action.task_description"]
        delta_indices: [0]          -> 1 string per env per step

NOTE on ``predict_action_batch`` compatibility
----------------------------------------------
``GR00T_N2_ForRLActionPrediction.predict_action_batch`` accepts the RAW LIBERO
rollout ``env_obs`` and owns the obs->processor bridge internally (mirroring the
gr00t N1.x wrapper), so the rollout worker stays model-agnostic. The bridge calls
this converter to build the nested ``Gr00tN2Policy``-compatible *observation*
dict, then runs the attached N2 processor
(:class:`rlinf.models.embodiment.n2.n2_obs_processor.N2RolloutObsProcessor`,
which replicates ``Gr00tN2Policy``'s unbatch -> ``VLAStepData`` -> ``processor``
-> ``collate_fn`` pipeline) to produce the collated encoder inputs
(``images`` / ``text`` / ``state`` / ``embodiment_id`` / ``num_cond_frames`` /
``num_total_frames``) the conditioning path consumes. Keeping the conversion and
the tokenization as two steps lets the observation dict be logged, inspected, and
cached independently of tokenization. The processor expands the monolithic state
vector this converter publishes into the per-DOF ``libero_sim`` modality keys.

Public API
----------
- ``convert_rollout_env_obs(embodiment_tag, env_obs, *, observation_codec="raw",
  diagnostic_codec=None) -> dict``
- ``rollout_obs_layout_for_embodiment(tag) -> RolloutObsLayout``
- ``collect_n2_dataset_keys(data_transform, embodiment_tag) -> tuple``
"""

# Import directly from the sub-module to avoid triggering the dreamzero package
# __init__.py (which pulls in torchdata and other heavy SFT deps not available
# in the local test environment). The base module itself has only numpy/torch deps.
import importlib.util as _importlib_util
import os as _os
import sys as _sys
from typing import Any

import numpy as np

from rlinf.models.embodiment.n2._constants import (
    LIBERO_SIM_STATE_DOF_KEYS,
    YAM_DOJO_EMBODIMENT_TAG,
    YAM_N2_ACTION_KEYS,
    YAM_N2_LANGUAGE_KEY,
    YAM_N2_STATE_KEYS,
    YAM_N2_STATE_WIDTHS,
    YAM_N2_VIDEO_KEYS,
)


def _load_dreamzero_base():
    """Load dreamzero data_transforms.base without executing dreamzero/__init__.py."""
    # Build the file path directly rather than going through the package hierarchy.
    _pkg_root = _os.path.join(_os.path.dirname(__file__), "..", "dreamzero")
    _base_path = _os.path.join(_pkg_root, "data_transforms", "base.py")
    _base_path = _os.path.normpath(_base_path)
    _mod_name = "rlinf.data.datasets.dreamzero.data_transforms.base"
    if _mod_name in _sys.modules:
        return _sys.modules[_mod_name]
    _spec = _importlib_util.spec_from_file_location(_mod_name, _base_path)
    _mod = _importlib_util.module_from_spec(_spec)
    _sys.modules[_mod_name] = _mod
    _spec.loader.exec_module(_mod)
    return _mod

_dreamzero_base = _load_dreamzero_base()
RolloutObsLayout = _dreamzero_base.RolloutObsLayout
_rollout_to_numpy = _dreamzero_base._rollout_to_numpy
_rollout_to_bthwc_uint8 = _dreamzero_base._rollout_to_bthwc_uint8

# ─── N2 modality config constants for libero_sim ──────────────────────────────
# Source: groot.core.training.configs.data.embodiment_configs["libero_sim"]
# These MUST stay in sync with the registered processor config so that the
# camera feature names match what GrootN2Processor._process_images looks up.

_LIBERO_SIM_TAG = "libero_sim"

# Camera keys (video modality): match the GrootN2Processor modality_configs
# for "libero_sim" -> video.modality_keys = ["image", "wrist_image"].
_LIBERO_SIM_MAIN_CAM_KEY = "image"       # exterior / agentview camera
_LIBERO_SIM_WRIST_CAM_KEY = "wrist_image"

# State key: a single concatenated state vector stored under one key.
# The N2 processor merges per-DOF keys ["x","y","z","roll","pitch","yaw","gripper"]
# from the SFT dataset. For RL rollouts we bypass the per-DOF split and provide
# the full state vector directly under a single key "state".
# The processor reads state via ``_process_state`` which iterates
# modality_keys; for RL rollout the rollout worker may need to split the state
# into per-DOF sub-keys before calling the processor. See the concern note in
# the module docstring.
#
# Choice rationale: dreamzero uses "state.state" (one key, full vector). We
# mirror that pattern and use a single key "state" here. A downstream concern
# is logged in the report if the N2 processor cannot handle a monolithic state
# key at inference time.
_LIBERO_SIM_STATE_KEY = "state"

# History lengths: delta_indices=[0] -> single frame
_LIBERO_SIM_T_HIST = 1    # video temporal dimension
_LIBERO_SIM_T_STATE = 1   # state temporal dimension

# Language key: matches the N2 processor's libero_sim language modality key.
_LIBERO_SIM_LANG_KEY = "annotation.human.action.task_description"

# Action keys for SFT (mirrors dreamzero; needed by collect_n2_dataset_keys).
_LIBERO_SIM_ACTION_KEYS = [
    "action.x",
    "action.y",
    "action.z",
    "action.roll",
    "action.pitch",
    "action.yaw",
    "action.gripper",
]

# N2 deployment video transform.

def h264_roundtrip_videos(
    videos: dict[str, np.ndarray], *, fps: int = 20
) -> dict[str, np.ndarray]:
    """Apply the N2 deployment H.264 roundtrip to every BTHWC video key."""
    import io

    import av

    roundtripped: dict[str, np.ndarray] = {}
    for key, value in videos.items():
        arr = np.asarray(value)  # (B, T, H, W, C) uint8
        batch_size = arr.shape[0]
        decoded_batch = []
        for batch_index in range(batch_size):
            stack = arr[batch_index]
            frame_count, height, width, _channels = stack.shape
            buffer = io.BytesIO()
            with av.open(buffer, mode="w", format="mp4") as container:
                stream = container.add_stream("h264", rate=fps)
                stream.width = width
                stream.height = height
                stream.pix_fmt = "yuv420p"
                stream.options = {"crf": "22"}
                for frame_index in range(frame_count):
                    frame = av.VideoFrame.from_ndarray(
                        stack[frame_index], format="rgb24"
                    )
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)

            buffer.seek(0)
            decoded_frames = []
            with av.open(buffer) as container:
                for frame in container.decode(video=0):
                    decoded_frames.append(frame.to_ndarray(format="rgb24"))
            decoded_batch.append(np.stack(decoded_frames, axis=0))
        roundtripped[key] = np.stack(decoded_batch, axis=0).astype(np.uint8)
    return roundtripped


# ─── Per-embodiment registry ───────────────────────────────────────────────────

_SUPPORTED_TAGS = {_LIBERO_SIM_TAG, YAM_DOJO_EMBODIMENT_TAG}


def _require_supported(tag: str) -> None:
    """Raise ``ValueError`` for unsupported embodiment tags."""
    if tag not in _SUPPORTED_TAGS:
        raise ValueError(
            f"Unsupported embodiment_tag {tag!r} for the N2 converter. "
            f"Supported tags: {sorted(_SUPPORTED_TAGS)}."
        )


# ─── RolloutObsLayout (mirrors dreamzero structure) ───────────────────────────

_LIBERO_SIM_ROLLOUT_OBS_LAYOUT = RolloutObsLayout(
    video_fields=(
        # (env_obs key,  N2 camera feature name)
        ("main_images", _LIBERO_SIM_MAIN_CAM_KEY),
        ("wrist_images", _LIBERO_SIM_WRIST_CAM_KEY),
    ),
    state_fields=(
        # (env_obs key, nested output key under "state")
        ("states", _LIBERO_SIM_STATE_KEY),
    ),
    language_env_key="task_descriptions",
    binarize_gripper=False,
)

_YAM_ROLLOUT_OBS_LAYOUT = RolloutObsLayout(
    video_fields=(
        ("top_images", YAM_N2_VIDEO_KEYS[0]),
        ("left_images", YAM_N2_VIDEO_KEYS[1]),
        ("right_images", YAM_N2_VIDEO_KEYS[2]),
        ("bottom_images", YAM_N2_VIDEO_KEYS[3]),
    ),
    state_fields=(("states", "state"),),
    language_env_key="task_descriptions",
    binarize_gripper=False,
)


# ─── Public API ───────────────────────────────────────────────────────────────


def rollout_obs_layout_for_embodiment(tag: str) -> RolloutObsLayout:
    """Return the rollout observation layout for the given embodiment tag.

    Mirrors ``rlinf.data.datasets.dreamzero.data_transforms.rollout_obs_layout_for_embodiment``
    but for N2. Currently only ``"libero_sim"`` is supported.

    Args:
        tag: Embodiment tag string (e.g. ``"libero_sim"``).

    Returns:
        A :class:`~rlinf.data.datasets.dreamzero.data_transforms.base.RolloutObsLayout`
        mapping env_obs keys to N2 modality feature names.

    Raises:
        ValueError: If ``tag`` is not in the supported set.
    """
    _require_supported(tag)
    if tag == YAM_DOJO_EMBODIMENT_TAG:
        return _YAM_ROLLOUT_OBS_LAYOUT
    return _LIBERO_SIM_ROLLOUT_OBS_LAYOUT


def _yam_language_batch(env_obs: dict[str, Any], batch_size: int) -> list[list[str]]:
    prompts = env_obs.get("task_descriptions")
    if prompts is None:
        prompts = [""] * batch_size
    if isinstance(prompts, str):
        prompts = [prompts] * batch_size
    prompts = list(prompts)
    if len(prompts) != batch_size:
        raise ValueError("YAM task_descriptions must match the observation batch")
    return [[str(prompt)] for prompt in prompts]


def _convert_yam_rollout_env_obs(
    env_obs: dict[str, Any],
) -> dict[str, Any]:
    """Convert five-frame, four-view state-free YAM observations."""
    video_fields = _YAM_ROLLOUT_OBS_LAYOUT.video_fields
    missing = [env_key for env_key, _ in video_fields if env_key not in env_obs]
    if missing:
        raise ValueError(f"YAM env_obs is missing video fields {missing}")
    if "states" not in env_obs:
        raise ValueError("YAM env_obs must contain 14D absolute 'states'")

    raw_top = _rollout_to_numpy(env_obs[video_fields[0][0]])
    batch_size = int(raw_top.shape[0])
    video = {
        model_key: _rollout_to_bthwc_uint8(env_obs[env_key], batch_size)
        for env_key, model_key in video_fields
    }
    invalid_history = {
        key: value.shape for key, value in video.items() if value.shape[1] != 5
    }
    if invalid_history:
        raise ValueError(
            f"YAM N2 video history must contain five frames: {invalid_history}"
        )
    video = h264_roundtrip_videos(video, fps=30)

    states = _rollout_to_numpy(env_obs["states"]).astype(np.float32)
    if states.ndim == 1:
        states = states[None]
    if states.shape != (batch_size, 14) or not np.isfinite(states).all():
        raise ValueError(
            f"YAM decoder reference must be finite {(batch_size, 14)}, got {states.shape}"
        )
    state = {
        YAM_N2_STATE_KEYS[0]: np.zeros(
            (batch_size, 1, YAM_N2_STATE_WIDTHS[0]), dtype=np.float32
        ),
        YAM_N2_STATE_KEYS[1]: np.zeros(
            (batch_size, 1, YAM_N2_STATE_WIDTHS[1]), dtype=np.float32
        ),
        YAM_N2_STATE_KEYS[2]: states[:, None, 0:1],
        YAM_N2_STATE_KEYS[3]: states[:, None, 1:2],
        YAM_N2_STATE_KEYS[4]: states[:, None, 2:8],
        YAM_N2_STATE_KEYS[5]: states[:, None, 8:14],
    }
    return {
        "video": video,
        "state": state,
        "language": {
            YAM_N2_LANGUAGE_KEY: _yam_language_batch(env_obs, batch_size)
        },
    }


def convert_rollout_env_obs(
    embodiment_tag: str,
    env_obs: dict[str, Any],
    *,
    observation_codec: str = "raw",
    diagnostic_codec: str | None = None,
) -> dict[str, Any]:
    """Map a LIBERO rollout ``env_obs`` batch into the N2 observation schema.

    Produces the nested ``Gr00tN2Policy``-compatible observation dict:

        {
            "video": {
                "image":       np.ndarray uint8  (B, 1, H, W, C),
                "wrist_image": np.ndarray uint8  (B, 1, H, W, C),
            },
            "state": {
                "state": np.ndarray float32 (B, 1, D_state),
            },
            "language": {
                "annotation.human.action.task_description": list[list[str]],
                # outer length B; inner length 1 (T_lang=1, delta_indices=[0])
            },
        }

    Camera names (``"image"``, ``"wrist_image"``) and history length (``T=1``)
    match the N2 processor's ``libero_sim`` modality config:
    ``groot.core.training.configs.data.embodiment_configs["libero_sim"]``.

    Args:
        embodiment_tag: Embodiment identifier. Must be ``"libero_sim"``.
        env_obs: Rollout observation dict from ``LiberoEnv._wrap_obs``. Must
            contain:
            - ``"main_images"``:    Tensor or ndarray ``(B, H, W, C)`` uint8
            - ``"wrist_images"``:   Tensor or ndarray ``(B, H, W, C)`` uint8
            - ``"states"``:         Tensor or ndarray ``(B, D_state)`` numeric
            - ``"task_descriptions"``: list[str] of length B
        observation_codec: Formal observation codec. Only ``"raw"`` is valid.
        diagnostic_codec: Optional explicitly selected non-formal codec. Only
            ``"h264"`` is currently supported.

    Returns:
        Nested dict with ``"video"``, ``"state"``, and ``"language"`` keys as
        described above.

    Raises:
        ValueError: If ``embodiment_tag`` is not supported or if ``env_obs``
            is missing required keys.
        KeyError: Propagated from missing ``env_obs`` keys.
    """
    embodiment_tag = str(embodiment_tag)
    _require_supported(embodiment_tag)
    if embodiment_tag == YAM_DOJO_EMBODIMENT_TAG:
        if observation_codec != "h264":
            raise ValueError("state-free YAM N2 observation_codec must be 'h264'")
        if diagnostic_codec is not None:
            raise ValueError("state-free YAM does not accept a diagnostic codec")
        return _convert_yam_rollout_env_obs(env_obs)
    if observation_codec != "raw":
        raise ValueError("formal N2 observation_codec must be 'raw'")
    if diagnostic_codec not in (None, "h264"):
        raise ValueError("diagnostic_codec must be None or 'h264'")

    if "main_images" not in env_obs:
        raise ValueError("env_obs must contain 'main_images'.")

    # Determine batch size from main_images
    raw_main = _rollout_to_numpy(env_obs["main_images"])
    batch_size = int(raw_main.shape[0])

    # ── Video: (B, H, W, C) -> (B, T_hist=1, H, W, C) uint8 ────────────────
    main_arr = _rollout_to_bthwc_uint8(raw_main, batch_size)
    wrist_arr = _rollout_to_bthwc_uint8(
        _rollout_to_numpy(env_obs["wrist_images"]), batch_size
    )

    # ── State: (B, D) -> (B, T_state=1, D) float32 ───────────────────────────
    states_np = _rollout_to_numpy(env_obs["states"]).astype(np.float32)
    if states_np.ndim == 1:
        states_np = states_np[None, :]  # (1, D)
    if states_np.ndim > 2:
        states_np = states_np.reshape(batch_size, -1)
    # Insert time dimension: (B, D) -> (B, 1, D)
    states_np = states_np[:, None, :]  # (B, 1, D)

    # ── Language: list[str] -> list[list[str]] (B, 1) ─────────────────────────
    prompts = env_obs.get("task_descriptions")
    if prompts is None:
        prompts = [""] * batch_size
    if isinstance(prompts, str):
        prompts = [prompts] * batch_size
    prompts = list(prompts)
    # Gr00tN2Policy expects list[list[str]] where inner list has exactly 1 item
    # (one language instruction per timestep; delta_indices=[0] -> T_lang=1).
    language_batch: list[list[str]] = [[str(p)] for p in prompts]

    video = {
        _LIBERO_SIM_MAIN_CAM_KEY: main_arr,
        _LIBERO_SIM_WRIST_CAM_KEY: wrist_arr,
    }
    if diagnostic_codec == "h264":
        video = h264_roundtrip_videos(video)

    return {
        "video": video,
        "state": {
            _LIBERO_SIM_STATE_KEY: states_np,
        },
        "language": {
            _LIBERO_SIM_LANG_KEY: language_batch,
        },
    }


def collect_n2_dataset_keys(
    data_transform: Any,
    embodiment_tag: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Collect video/state/action/language dataset keys for the N2 SFT path.

    Mirrors ``rlinf.data.datasets.dreamzero.data_transforms.collect_dreamzero_dataset_keys``
    in signature and return type. For N2 with ``libero_sim``, the video and
    state keys come from the N2 processor modality config; action keys are the
    per-DOF names from the same config; language keys match the annotation key.

    When ``data_transform`` is not ``None``, the function also inspects
    ``data_transform.transforms`` for ``video_concat_order`` / ``state_concat_order`` /
    ``action_concat_order`` attributes (same as the dreamzero path), allowing a
    composed transform chain to override defaults if the transform is provided.

    Args:
        data_transform: The composed modality transform (e.g. from the SFT data
            pipeline), or ``None`` to use the static N2 modality config defaults.
        embodiment_tag: Embodiment identifier. Must be ``"libero_sim"``.

    Returns:
        ``(video_keys, state_keys, action_keys, language_keys)`` — four lists of
        dataset key strings.

    Raises:
        ValueError: If ``embodiment_tag`` is not supported.
    """
    embodiment_tag = str(embodiment_tag)
    _require_supported(embodiment_tag)

    if embodiment_tag == YAM_DOJO_EMBODIMENT_TAG:
        video_keys = [f"video.{key}" for key in YAM_N2_VIDEO_KEYS]
        state_keys = [f"state.{key}" for key in YAM_N2_STATE_KEYS]
        action_keys = [f"action.{key}" for key in YAM_N2_ACTION_KEYS]
        language_keys = [YAM_N2_LANGUAGE_KEY]
    else:
        # Static defaults from N2 modality config for libero_sim.
        video_keys = [
            f"video.{_LIBERO_SIM_MAIN_CAM_KEY}",
            f"video.{_LIBERO_SIM_WRIST_CAM_KEY}",
        ]
        state_keys = [
            f"state.{dof}" for dof in LIBERO_SIM_STATE_DOF_KEYS
        ]
        action_keys = list(_LIBERO_SIM_ACTION_KEYS)
        language_keys = [_LIBERO_SIM_LANG_KEY]

    # If a data_transform chain is provided, use it to override via concat orders
    # (mirrors dreamzero's collect_dreamzero_dataset_keys behaviour).
    if data_transform is not None:
        override_video: list[str] = []
        override_state: list[str] = []
        override_action: list[str] = []
        for transform in getattr(data_transform, "transforms", []):
            override_video.extend(getattr(transform, "video_concat_order", []) or [])
            override_state.extend(getattr(transform, "state_concat_order", []) or [])
            override_action.extend(getattr(transform, "action_concat_order", []) or [])
        if override_video:
            video_keys = override_video
        if override_state:
            state_keys = override_state
        if override_action:
            action_keys = override_action

    return video_keys, state_keys, action_keys, language_keys
