# Copyright 2025 The RLinf Authors.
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

"""Actor-only worker used to prove a Panda P4 DCP restore."""

from __future__ import annotations

from typing import Any

from omegaconf import DictConfig

from rlinf.utils.utils import get_rng_state
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor


class PandaActorRestoreProbe(EmbodiedFSDPActor):
    """Load one complete training checkpoint and return read-only receipts."""

    def __init__(self, cfg: DictConfig, source_receipt: dict[str, Any]):
        self._restore_source_receipt = source_receipt
        super().__init__(cfg)

    def load_checkpoint(self, load_path: str) -> dict[str, Any]:
        if self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
            raise RuntimeError("restore probe forbids optimizer reset on resume")
        if self.cfg.runner.get("resume_actor_lr_override") is not None:
            raise RuntimeError("restore probe forbids a resume LR override")
        if self.cfg.runner.get("resume_critic_lr_override") is not None:
            raise RuntimeError("restore probe forbids a resume LR override")
        if self.kl_beta != 0:
            raise RuntimeError("restore probe requires reference KL to be disabled")

        # Exercise the production actor restore API. Capture RNG immediately after
        # it returns, before any state-dict collectives can consume randomness.
        super().load_checkpoint(load_path)
        rng_state = get_rng_state()
        report = self._verify_restored_training_state(
            load_path,
            self._restore_source_receipt,
            rng_state=rng_state,
        )
        return report
