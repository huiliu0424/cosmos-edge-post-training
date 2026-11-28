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

"""Shared constants for the GR00T-N2 embodiment integration.

Single canonical definition of per-DOF libero_sim state modality keys.
All other modules (obs processor, data transforms, test fixtures) import from
here so there is exactly one place to update if the processor config changes.
"""

# Per-DOF libero_sim state modality keys, in concat order.
# Must match the N2 processor's libero_sim ``state.modality_keys`` config:
#   groot.core.training.configs.data.embodiment_configs["libero_sim"]
# and the rollout converter's state layout in
#   rlinf/data/datasets/n2/data_transforms.py
LIBERO_SIM_STATE_DOF_KEYS: tuple[str, ...] = (
    "x",
    "y",
    "z",
    "roll",
    "pitch",
    "yaw",
    "gripper",
)

YAM_DOJO_EMBODIMENT_TAG = "xdof_relative_eef_relative_joint_umi_keys_4views"

YAM_N2_VIDEO_KEYS: tuple[str, ...] = (
    "top_camera-images-rgb_320_240",
    "left_camera-images-rgb_320_240",
    "right_camera-images-rgb_320_240",
    "bottom_camera-images-rgb_320_240",
)
YAM_N2_STATE_KEYS: tuple[str, ...] = (
    "left_arm.eef",
    "right_arm.eef",
    "gripper_pos_obs_left",
    "gripper_pos_obs_right",
    "joint_pos_obs_left",
    "joint_pos_obs_right",
)
YAM_N2_STATE_WIDTHS: tuple[int, ...] = (9, 9, 1, 1, 6, 6)
YAM_N2_ACTION_KEYS: tuple[str, ...] = (
    "left_arm.eef",
    "right_arm.eef",
    "gripper_pos_action_left",
    "gripper_pos_action_right",
    "joint_pos_action_left",
    "joint_pos_action_right",
)
YAM_N2_LANGUAGE_KEY = "annotation.task"

# Physical absolute action groups consumed by DreamDojo. The N2 processor's
# YAM modality also decodes two 9D EEF groups before these keys; selecting by
# name avoids silently returning the first 14 columns of that 32D layout.
YAM_DOJO_ABSOLUTE_ACTION_KEYS: tuple[str, ...] = (
    "gripper_pos_action_left",
    "gripper_pos_action_right",
    "joint_pos_action_left",
    "joint_pos_action_right",
)
