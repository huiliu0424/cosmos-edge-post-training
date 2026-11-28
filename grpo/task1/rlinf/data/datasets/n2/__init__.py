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

"""N2 (GR00T-N2) data dataset utilities for RLinf.

Provides observation converters that map LIBERO rollout env obs into the
``Gr00tN2Policy``-compatible nested schema (``video`` / ``state`` / ``language``).
"""

from rlinf.data.datasets.n2.data_transforms import (
    collect_n2_dataset_keys,
    convert_rollout_env_obs,
    rollout_obs_layout_for_embodiment,
)

__all__ = [
    "collect_n2_dataset_keys",
    "convert_rollout_env_obs",
    "rollout_obs_layout_for_embodiment",
]
