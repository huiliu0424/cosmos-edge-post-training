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

from rlinf.models.embodiment.n2.n2_action_model import (
    FlowMatchingActionHeadForN2RL,
    GR00T_N2_ForRLActionPrediction,
    get_logprob_norm,
)


def get_model(cfg, torch_dtype=None):
    """Build the N2 PPO policy from ``cfg`` (mirrors gr00t_n1d6's ``get_model``)."""
    import torch

    if torch_dtype is None:
        torch_dtype = torch.bfloat16
    return GR00T_N2_ForRLActionPrediction.get_model(cfg, torch_dtype=torch_dtype)


__all__ = [
    "GR00T_N2_ForRLActionPrediction",
    "FlowMatchingActionHeadForN2RL",
    "get_logprob_norm",
    "get_model",
]
