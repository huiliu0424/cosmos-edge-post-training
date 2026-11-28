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

from collections.abc import Iterable
from typing import Optional, Union

import torch
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    _verify_options,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torch.distributed.fsdp._common_utils import _get_param_to_fqns
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from rlinf.hybrid_engines.fsdp import FSDP, FSDPModule
from rlinf.hybrid_engines.fsdp.utils import FSDPVersion, to_local_if_dtensor
from rlinf.utils.utils import get_rng_state, set_rng_state

RNG_STATE_FORMAT_LEGACY = "legacy"
RNG_STATE_FORMAT_RANK_LOCAL = "rank_local"
_FSDP_WRAPPED_MODULE_SEGMENT = "_fsdp_wrapped_module"


def _canonical_optimizer_fqn(fqn: str) -> str:
    return ".".join(
        segment
        for segment in fqn.split(".")
        if segment != _FSDP_WRAPPED_MODULE_SEGMENT
    )


def _optimizer_fqn_layout(optim_state_dict, *, label: str):
    if not isinstance(optim_state_dict, dict):
        raise RuntimeError(f"{label} optimizer state must be a dictionary")
    state = optim_state_dict.get("state")
    param_groups = optim_state_dict.get("param_groups")
    if not isinstance(state, dict) or not isinstance(param_groups, (list, tuple)):
        raise RuntimeError(
            f"{label} optimizer state must contain state and param_groups"
        )

    state_fqns = tuple(state)
    group_fqns = []
    all_fqns = set(state_fqns)
    for group_index, param_group in enumerate(param_groups):
        if not isinstance(param_group, dict) or not isinstance(
            param_group.get("params"), (list, tuple)
        ):
            raise RuntimeError(
                f"{label} optimizer parameter group {group_index} is invalid"
            )
        params = tuple(param_group["params"])
        group_fqns.append(params)
        all_fqns.update(params)

    if any(not isinstance(fqn, str) for fqn in all_fqns):
        raise RuntimeError(f"{label} optimizer parameter names must be strings")

    canonical_to_fqn = {}
    for fqn in all_fqns:
        canonical = _canonical_optimizer_fqn(fqn)
        previous = canonical_to_fqn.setdefault(canonical, fqn)
        if previous != fqn:
            raise RuntimeError(
                f"{label} optimizer FQN collision after removing "
                f"'{_FSDP_WRAPPED_MODULE_SEGMENT}': {previous!r}, {fqn!r}"
            )

    return frozenset(state_fqns), tuple(group_fqns), canonical_to_fqn


def _fsdp_optimizer_fqn_layout(model, optimizers):
    optimizer_sequence = (
        (optimizers,)
        if isinstance(optimizers, Optimizer)
        else tuple(optimizers)
    )
    param_to_fqns = _get_param_to_fqns(model)
    state_fqns = []
    group_fqns = []
    for optimizer in optimizer_sequence:
        for param_group in optimizer.param_groups:
            params = []
            for parameter in param_group["params"]:
                fqns = param_to_fqns.get(parameter)
                if not isinstance(fqns, (list, tuple)) or not fqns:
                    raise RuntimeError(
                        "runtime optimizer parameter has no canonical FSDP FQN mapping"
                    )
                params.extend(fqns)
                if parameter.requires_grad:
                    state_fqns.extend(fqns)
            group_fqns.append(tuple(params))

    return _optimizer_fqn_layout(
        {
            "state": dict.fromkeys(state_fqns),
            "param_groups": [
                {"params": list(params)} for params in group_fqns
            ],
        },
        label="runtime",
    )


def _remap_optimizer_fsdp_wrapper_fqns(optim_state_dict, runtime_layout):
    """Map checkpoint optimizer FQNs to an otherwise identical runtime layout."""

    source_state, source_groups, source_by_canonical = _optimizer_fqn_layout(
        optim_state_dict, label="checkpoint"
    )
    runtime_state, runtime_groups, runtime_by_canonical = runtime_layout

    source_state_canonical = {
        _canonical_optimizer_fqn(fqn) for fqn in source_state
    }
    runtime_state_canonical = {
        _canonical_optimizer_fqn(fqn) for fqn in runtime_state
    }
    if source_state_canonical != runtime_state_canonical:
        raise RuntimeError(
            "checkpoint and runtime optimizer state FQNs differ beyond FSDP "
            "wrapper segments"
        )

    if len(source_groups) != len(runtime_groups):
        raise RuntimeError(
            "checkpoint and runtime optimizer parameter-group counts differ"
        )
    for group_index, (source_group, runtime_group) in enumerate(
        zip(source_groups, runtime_groups, strict=True)
    ):
        source_canonical = tuple(
            _canonical_optimizer_fqn(fqn) for fqn in source_group
        )
        runtime_canonical = tuple(
            _canonical_optimizer_fqn(fqn) for fqn in runtime_group
        )
        if source_canonical != runtime_canonical:
            raise RuntimeError(
                "checkpoint and runtime optimizer parameter group "
                f"{group_index} differ beyond FSDP wrapper segments"
            )

    if set(source_by_canonical) != set(runtime_by_canonical):
        raise RuntimeError(
            "checkpoint and runtime optimizer FQNs differ beyond FSDP wrapper "
            "segments"
        )

    source_to_runtime = {
        source_fqn: runtime_by_canonical[canonical]
        for canonical, source_fqn in source_by_canonical.items()
    }
    remapped_count = sum(
        source_fqn != runtime_fqn
        for source_fqn, runtime_fqn in source_to_runtime.items()
    )
    if remapped_count == 0:
        return optim_state_dict, 0

    normalized = dict(optim_state_dict)
    normalized["state"] = {
        source_to_runtime[fqn]: value
        for fqn, value in optim_state_dict["state"].items()
    }
    normalized["param_groups"] = [
        {
            **param_group,
            "params": [source_to_runtime[fqn] for fqn in param_group["params"]],
        }
        for param_group in optim_state_dict["param_groups"]
    ]
    return normalized, remapped_count


class Checkpoint(Stateful):
    def __init__(
        self,
        model: Union[FSDP, FSDPModule],
        optimizers: Union[Optimizer, Iterable[Optimizer]],
        lr_schedulers: Union[LRScheduler, Iterable[LRScheduler]],
        opts: StateDictOptions,
        fsdp_version: FSDPVersion,
        checkpoint_format: str = "dcp",
        process_group: Optional[torch.distributed.ProcessGroup] = None,
        rng_state_format: Optional[str] = None,
        allow_optimizer_fqn_fsdp_wrapper_remap: bool = False,
    ):
        self.model = model
        self.optimizers = optimizers
        self.lr_schedulers = (
            (lr_schedulers,)
            if isinstance(lr_schedulers, LRScheduler)
            else tuple(lr_schedulers)
        )
        self.opts = opts
        self.fsdp_version = fsdp_version
        self.checkpoint_format = checkpoint_format
        self.process_group = process_group
        self.allow_optimizer_fqn_fsdp_wrapper_remap = (
            allow_optimizer_fqn_fsdp_wrapper_remap
        )
        self.optimizer_fqn_remap_count = 0
        self.optimizer_fqn_bridge_used = False
        if checkpoint_format == "local_shard":
            if rng_state_format not in (None, RNG_STATE_FORMAT_LEGACY):
                raise ValueError(
                    "local-shard checkpoints use per-file legacy RNG state"
                )
            self.rng_state_format = RNG_STATE_FORMAT_LEGACY
        else:
            self.rng_state_format = rng_state_format or (
                RNG_STATE_FORMAT_RANK_LOCAL
                if process_group is not None
                else RNG_STATE_FORMAT_LEGACY
            )
            if self.rng_state_format not in {
                RNG_STATE_FORMAT_LEGACY,
                RNG_STATE_FORMAT_RANK_LOCAL,
            }:
                raise ValueError(
                    f"unsupported DCP RNG state format: {self.rng_state_format}"
                )
            if (
                self.rng_state_format == RNG_STATE_FORMAT_RANK_LOCAL
                and process_group is None
            ):
                raise ValueError("rank-local DCP RNG state requires a process group")

    def _rng_state_dict(self):
        local_rng = get_rng_state()
        if self.rng_state_format == RNG_STATE_FORMAT_LEGACY:
            return {"rng": local_rng}

        world_size = torch.distributed.get_world_size(self.process_group)
        rng_by_rank = [None] * world_size
        torch.distributed.all_gather_object(
            rng_by_rank,
            local_rng,
            group=self.process_group,
        )
        return {"rng_by_rank": rng_by_rank}

    def _get_local_optim_state_dicts(self):
        if isinstance(self.optimizers, Optimizer):
            return self.optimizers.state_dict()
        return [opt.state_dict() for opt in self.optimizers]

    def _load_local_optim_state_dicts(self, optim_state_dicts):
        if isinstance(self.optimizers, Optimizer):
            self.optimizers.load_state_dict(optim_state_dicts)
        else:
            for opt, opt_sd in zip(self.optimizers, optim_state_dicts):
                opt.load_state_dict(opt_sd)

    def state_dict(self):
        if self.checkpoint_format == "local_shard":
            model_sd = self.model.state_dict()
            model_sd = {
                key: to_local_if_dtensor(value).cpu()
                if isinstance(value, torch.Tensor)
                else value
                for key, value in model_sd.items()
            }
            optim_sd = self._get_local_optim_state_dicts()

            lr_sched_sd = [lr.state_dict() for lr in self.lr_schedulers]

            out = {
                "model": model_sd,
                "optimizers": optim_sd,
                "lr_schedulers": lr_sched_sd,
                "fsdp_version": self.fsdp_version.value,
                **self._rng_state_dict(),
            }
        else:
            model_sd, optim_sd = get_state_dict(
                model=self.model,
                optimizers=self.optimizers,
                options=self.opts,
            )

            lr_sched_sd = [lr.state_dict() for lr in self.lr_schedulers]

            out = {
                "model": model_sd,
                "optimizers": optim_sd,
                "lr_schedulers": lr_sched_sd,
                "fsdp_version": self.fsdp_version.value,
                **self._rng_state_dict(),
            }
        return out

    def load_state_dict(self, state):
        required = {"fsdp_version", "model", "lr_schedulers"}
        missing = sorted(required.difference(state))
        if missing:
            raise RuntimeError(f"checkpoint is missing training state: {missing}")
        optimizer_keys = [key for key in ("optimizers", "optim") if key in state]
        if len(optimizer_keys) != 1:
            raise RuntimeError(
                "checkpoint must contain exactly one optimizer state schema"
            )
        ckpt_fsdp_version = FSDPVersion(state["fsdp_version"])
        if ckpt_fsdp_version != self.fsdp_version:
            raise ValueError(
                f"FSDP version mismatch: {ckpt_fsdp_version} != {self.fsdp_version}"
            )

        if "rng_by_rank" in state and "rng" in state:
            raise ValueError("checkpoint contains ambiguous RNG state formats")
        if "rng_by_rank" not in state and "rng" not in state:
            raise RuntimeError("checkpoint is missing RNG state")
        rng_state = state.get("rng")
        if "rng_by_rank" in state:
            if self.process_group is None:
                raise ValueError("rank-local DCP RNG restore requires a process group")
            rng_by_rank = state["rng_by_rank"]
            world_size = torch.distributed.get_world_size(self.process_group)
            if (
                not isinstance(rng_by_rank, (list, tuple))
                or len(rng_by_rank) != world_size
            ):
                raise ValueError(
                    "rank-local DCP RNG world-size mismatch: "
                    f"checkpoint={len(rng_by_rank) if isinstance(rng_by_rank, (list, tuple)) else 'invalid'}, "
                    f"runtime={world_size}"
                )
            group_rank = torch.distributed.get_rank(self.process_group)
            rng_state = rng_by_rank[group_rank]

        if self.checkpoint_format == "local_shard":
            self.model.load_state_dict(state["model"])

            self._load_local_optim_state_dicts(state["optimizers"])

        else:
            optim_state_dict = state[optimizer_keys[0]]
            if self.allow_optimizer_fqn_fsdp_wrapper_remap:
                optimizer_sequence = (
                    (self.optimizers,)
                    if isinstance(self.optimizers, Optimizer)
                    else tuple(self.optimizers)
                )
                if self.fsdp_version != FSDPVersion.FSDP:
                    raise RuntimeError(
                        "canonical optimizer FQN bridge requires FSDP1"
                    )
                if len(optimizer_sequence) != 1:
                    raise RuntimeError(
                        "canonical optimizer FQN bridge requires exactly one "
                        "optimizer"
                    )
                optim_state_dict, self.optimizer_fqn_remap_count = (
                    _remap_optimizer_fsdp_wrapper_fqns(
                        optim_state_dict,
                        _fsdp_optimizer_fqn_layout(
                            self.model,
                            self.optimizers,
                        ),
                    )
                )
                set_model_state_dict(
                    model=self.model,
                    model_state_dict=state["model"],
                    options=self.opts,
                )
                info = _verify_options(
                    self.model,
                    optimizer_sequence,
                    optim_only=False,
                    options=self.opts,
                )
                if not info.fsdp_modules:
                    raise RuntimeError(
                        "canonical optimizer FQN bridge requires an FSDP model"
                    )
                optimizer = optimizer_sequence[0]
                with info.fsdp_context():
                    local_optim_state_dict = FSDP.optim_state_dict_to_load(
                        self.model,
                        optimizer,
                        optim_state_dict,
                    )
                optimizer.load_state_dict(local_optim_state_dict)
                self.optimizer_fqn_bridge_used = True
            else:
                set_state_dict(
                    model=self.model,
                    optimizers=self.optimizers,
                    model_state_dict=state["model"],
                    optim_state_dict=optim_state_dict,
                    options=self.opts,
                )

        scheduler_states = state["lr_schedulers"]
        if not isinstance(scheduler_states, (list, tuple)) or len(
            scheduler_states
        ) != len(self.lr_schedulers):
            raise RuntimeError(
                "checkpoint scheduler state count does not match the runtime"
            )
        for lr, lr_sd in zip(self.lr_schedulers, scheduler_states, strict=True):
            lr.load_state_dict(lr_sd)

        if rng_state is None:
            raise RuntimeError("checkpoint RNG state is empty")
        set_rng_state(rng_state)
