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

import hashlib
import json
import math
import os
import re
import time
from functools import partial
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict
from torch.distributed.fsdp._common_utils import _get_param_to_fqns
from torch.distributed.tensor import DTensor
from torch.multiprocessing.reductions import reduce_tensor

import rlinf.algorithms  # noqa: F401
from rlinf.algorithms.advantages import compute_grpo_advantage_diagnostics
from rlinf.algorithms.registry import calculate_adv_and_returns, policy_loss
from rlinf.algorithms.utils import (
    kl_penalty,
)
from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.embodied_io_struct import Trajectory, convert_trajectories_to_batch
from rlinf.data.io_struct import BatchResizingIterator, RolloutResult
from rlinf.data.lerobot_paths import resolve_lerobot_repo_id
from rlinf.hybrid_engines.fsdp.fsdp_model_manager import FSDPModelManager
from rlinf.hybrid_engines.fsdp.strategy.checkpoint import _canonical_optimizer_fqn
from rlinf.hybrid_engines.fsdp.utils import (
    pack_fsdp_input,
    prepare_pack_fsdp,
    unpack_fsdp_logprobs,
    unpack_sequences,
)
from rlinf.hybrid_engines.weight_syncer import WeightSyncer, resolve_broadcast_group
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.scheduler import Channel, Cluster, CommMapper, Worker
from rlinf.utils.checkpoint_storage import (
    is_s3_checkpoint_uri,
    load_s3_torch_state_dict_node_local,
)
from rlinf.utils.data_iter_utils import (
    get_iterator_k_split,
    get_reverse_idx,
    get_seqlen_balanced_partitions,
    split_dynamic_batch_size,
)
from rlinf.utils.distributed import (
    RolloutDataBalance,
    all_reduce_dict,
    all_reduce_int,
    masked_normalization,
)
from rlinf.utils.distributed import (
    compute_rollout_metrics as compute_math_rollout_metrics,
)
from rlinf.utils.embodied_group_refill import (
    NodeGroupRefillPool,
    RewardGroupDiagnostics,
    RewardGroupSelection,
    classify_reward_groups,
    diagnose_reward_groups,
    get_retained_trajectory_batch_size,
)
from rlinf.utils.embodied_on_policy import (
    N2_PREUPDATE_FINGERPRINT_PROFILE,
    N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
    PreupdateStats,
    build_replay_permutation,
    compute_preupdate_stats,
    fingerprint_cosmos3_sync_state,
    fingerprint_n2_execution_config,
    fingerprint_named_state,
    fingerprint_vae_scale,
    merge_preupdate_stats,
    n2_stochastic_denoise_step_count,
)
from rlinf.utils.embodied_on_policy import (
    load_preupdate_capsule as load_preupdate_capsule_file,
)
from rlinf.utils.embodied_on_policy import (
    write_preupdate_capsule as write_preupdate_capsule_file,
)
from rlinf.utils.fsdp_actor_restore_probe import (
    assert_same_dcp_inventory,
    fingerprint_local_optimizer_state,
    fingerprint_value,
    inspect_actor_dcp,
    verify_runtime_components,
)
from rlinf.utils.metric_utils import (
    append_to_dict,
    compute_loss_mask,
    compute_rollout_metrics,
    compute_split_num,
)
from rlinf.utils.n2_logprob_contract import (
    compute_logprob_contract_stats,
    logprob_contract_payload,
)
from rlinf.utils.nested_dict_process import (
    clone_nested_to_cpu,
    put_tensor_device,
    split_dict_to_chunk,
)
from rlinf.utils.placement import (
    HybridComponentPlacement,
    ModelParallelComponentPlacement,
)
from rlinf.utils.ppo_value_diagnostics import distributed_ppo_value_diagnostics
from rlinf.utils.utils import (
    clear_memory,
    compute_entropy_from_logits,
    compute_logprobs_from_logits,
    configure_torch_determinism_from_environment,
    cpu_weight_swap,
    get_loss_agg_func,
    get_rng_state,
    masked_mean,
    reset_optimizer_group_state,
    reshape_entropy,
    retrieve_model_state_dict_in_cpu,
    seed_everything,
)
from rlinf.workers.actor.training_errors import serializable_training_error
from rlinf.workers.rollout.utils import RankMapper


def _create_contiguous_node_local_process_group(
    *,
    rank: int,
    world_size: int,
    cluster_node_rank: int,
    local_rank: int,
    local_world_size: int,
) -> torch.distributed.ProcessGroup:
    if not torch.distributed.is_initialized():
        raise RuntimeError("node-local initializer requires torch.distributed")
    if local_world_size <= 0 or world_size % local_world_size != 0:
        raise RuntimeError("node-local initializer actor geometry is invalid")
    if local_rank not in range(local_world_size):
        raise RuntimeError("node-local initializer local rank is invalid")
    if rank != cluster_node_rank * local_world_size + local_rank:
        raise RuntimeError(
            "node-local initializer requires contiguous actor ranks on each node"
        )

    selected_group = None
    for node_rank in range(world_size // local_world_size):
        ranks = list(
            range(
                node_rank * local_world_size,
                (node_rank + 1) * local_world_size,
            )
        )
        group = torch.distributed.new_group(ranks=ranks, backend="gloo")
        if node_rank == cluster_node_rank:
            selected_group = group
    if selected_group is None:
        raise RuntimeError("node-local initializer process group was not created")
    return selected_group


_POLICY_PARAMETER_DIGEST_CHUNK_BYTES = 4 * 1024 * 1024
_BIT_REPRO_UPDATE_DIAGNOSTIC_ENV = "RLINF_BIT_REPRO_UPDATE_DIAGNOSTIC"
_COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC_ENV = (
    "RLINF_COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC"
)


def apply_task2_disposable_smoke_reward_mask(
    rollout_batch: dict[str, Any], *, group_size: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Clone only the reward channel and install a deterministic 0/5 mask."""
    rewards = rollout_batch.get("rewards")
    dones = rollout_batch.get("dones")
    if (
        not isinstance(rewards, torch.Tensor)
        or not isinstance(dones, torch.Tensor)
        or rewards.ndim != 3
        or dones.ndim != 3
        or int(dones.shape[0]) != int(rewards.shape[0]) + 1
        or tuple(dones.shape[1:]) != tuple(rewards.shape[1:])
    ):
        raise ValueError("Task2 disposable smoke reward/done geometry differs")
    if group_size != 8 or int(rewards.shape[1]) != group_size:
        raise ValueError("Task2 disposable smoke requires one local group of 8")
    if not torch.isfinite(rewards).all():
        raise ValueError("Task2 disposable smoke real RM rewards are non-finite")

    real_flat = rewards.transpose(0, 1).reshape(group_size, -1)
    done_flat = dones.bool().transpose(0, 1).reshape(group_size, -1)
    aligned_dones = done_flat[:, -(int(real_flat.shape[1]) + 1) :]
    if aligned_dones[:, 0].any():
        raise ValueError("Task2 disposable smoke starts from a terminal state")
    terminal_after_reward = aligned_dones[:, 1:]
    terminal_indices = []
    real_reward_sums = real_flat.sum(dim=1)
    if not torch.all((real_reward_sums == 0) | (real_reward_sums == 5)):
        raise ValueError("Task2 disposable smoke real rewards are not terminal 0/5")
    for trajectory in range(group_size):
        terminal = torch.nonzero(
            terminal_after_reward[trajectory], as_tuple=False
        ).reshape(-1)
        if terminal.numel() != 1:
            raise ValueError(
                "Task2 disposable smoke requires one terminal per trajectory"
            )
        terminal_index = int(terminal.item())
        nonzero = torch.nonzero(
            real_flat[trajectory] != 0, as_tuple=False
        ).reshape(-1)
        if nonzero.numel() and (
            nonzero.numel() != 1 or int(nonzero.item()) != terminal_index
        ):
            raise ValueError(
                "Task2 disposable smoke observed nonterminal RM reward shaping"
            )
        terminal_indices.append(terminal_index)

    positive_lanes = tuple(index for index in range(group_size) if index % 2 == 1)
    masked_rewards = torch.zeros_like(rewards)
    action_steps = int(rewards.shape[2])
    for trajectory in positive_lanes:
        terminal_index = terminal_indices[trajectory]
        masked_rewards[
            terminal_index // action_steps,
            trajectory,
            terminal_index % action_steps,
        ] = 5.0
    masked_flat = masked_rewards.transpose(0, 1).reshape(group_size, -1)

    independent_batch = dict(rollout_batch)
    independent_batch["rewards"] = masked_rewards
    mask_bits = "".join("1" if index in positive_lanes else "0" for index in range(8))
    audit = {
        "deterministic_mask": mask_bits,
        "deterministic_mask_sha256": hashlib.sha256(
            mask_bits.encode("ascii")
        ).hexdigest(),
        "group_size": group_size,
        "independent_reward_clone": masked_rewards.data_ptr() != rewards.data_ptr(),
        "local_trajectories": group_size,
        "masked_positive_count": len(positive_lanes),
        "masked_reward_sums": [
            float(value) for value in masked_flat.sum(dim=1).detach().cpu().tolist()
        ],
        "real_positive_count": int(real_reward_sums.gt(0).sum().item()),
        "real_reward_sums": [
            float(value) for value in real_reward_sums.detach().cpu().tolist()
        ],
        "reward_shape": list(rewards.shape),
        "done_shape": list(dones.shape),
        "done_alignment": "one_pre_action_state_plus_one_done_after_each_reward",
        "terminal_flat_indices": terminal_indices,
    }
    return independent_batch, audit


def _index_nested_batch(
    value: object,
    indices: torch.Tensor,
    *,
    batch_size: int,
) -> object:
    """Apply one first-dimension permutation to every batch-shaped tensor."""
    if isinstance(value, dict):
        return {
            key: _index_nested_batch(item, indices, batch_size=batch_size)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _index_nested_batch(item, indices, batch_size=batch_size)
            for item in value
        ]
    if isinstance(value, tuple):
        return tuple(
            _index_nested_batch(item, indices, batch_size=batch_size)
            for item in value
        )
    if isinstance(value, torch.Tensor):
        if value.ndim == 0 or int(value.shape[0]) != batch_size:
            return value
        return value.index_select(0, indices.to(value.device))
    return value


def _cosmos3_gradient_layer_name(parameter_name: str) -> str:
    """Collapse a parameter path to a stable transformer-layer bucket."""
    normalized = parameter_name.replace("_fsdp_wrapped_module.", "")
    match = re.search(
        r"(^|\.)(blocks|layers|decoder_layers)\.(\d+)(\.|$)",
        normalized,
    )
    if match is not None:
        end = match.end(3)
        return normalized[:end]
    components = normalized.split(".")
    if len(components) <= 2:
        return normalized
    return ".".join(components[:-2])


def _bounded_policy_parameter_digest(parameters: object) -> str:
    """Hash one rank's complete local policy shard with bounded host memory."""
    try:
        parameter_list = list(parameters)
    except TypeError as error:
        raise TypeError("policy optimizer parameters must be iterable") from error
    if not parameter_list:
        raise RuntimeError("policy optimizer group has no parameters")

    digest = hashlib.sha256()
    for index, parameter in enumerate(parameter_list):
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"policy optimizer parameter {index} is not a tensor")
        local = parameter.detach()
        if isinstance(local, DTensor):
            local = local.to_local()
        if local.layout != torch.strided:
            raise RuntimeError(
                f"policy optimizer parameter {index} is not strided storage"
            )
        strides = tuple(int(value) for value in local.stride())
        dense_storage_span = (
            0
            if local.numel() == 0
            else 1
            + sum(
                (int(size) - 1) * stride
                for size, stride in zip(local.shape, strides, strict=True)
            )
        )
        if any(stride < 0 for stride in strides) or (
            local.numel() > 0 and dense_storage_span != local.numel()
        ):
            raise RuntimeError(
                f"policy optimizer parameter {index} is not a dense strided shard"
            )
        digest.update(
            (
                f"{index}:{local.dtype}:{tuple(local.shape)}:{strides}:"
                f"{local.numel()}\n"
            ).encode("ascii")
        )
        if local.numel() == 0:
            continue
        flat = local.as_strided(
            (local.numel(),),
            (1,),
            storage_offset=local.storage_offset(),
        )
        elements_per_chunk = max(
            1, _POLICY_PARAMETER_DIGEST_CHUNK_BYTES // local.element_size()
        )
        for start in range(0, flat.numel(), elements_per_chunk):
            count = min(elements_per_chunk, flat.numel() - start)
            host_chunk = (
                flat.narrow(0, start, count)
                .to(device="cpu", non_blocking=False, copy=True)
                .contiguous()
            )
            digest.update(host_chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _rank_local_full_model_state_fingerprint(module: nn.Module) -> dict[str, Any]:
    """Hash every live model-state shard using the frozen FD fingerprint format."""
    digest = hashlib.sha256()
    state = module.state_dict(keep_vars=True)
    for name in sorted(state):
        value = state[name]
        if isinstance(value, DTensor):
            value = value.to_local()
        if not isinstance(value, torch.Tensor) or value.device.type == "meta":
            raise RuntimeError(f"live policy state {name!r} is not materialized")
        if value.layout != torch.strided:
            value = value.to_dense()
        value = value.detach().to(device="cpu").contiguous()
        metadata = json.dumps(
            {
                "dtype": str(value.dtype),
                "name": name,
                "shape": list(value.shape),
            },
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
        raw = value.reshape(-1).view(torch.uint8).numpy().tobytes()
        for payload in (metadata, raw):
            digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
            digest.update(payload)
    return {
        "algorithm": "sha256",
        "coverage": "all_live_policy_model_state_rank_local_shard",
        "sha256": digest.hexdigest(),
        "state_count": len(state),
    }


def _bounded_policy_gradient_digest(parameters: object) -> str:
    """Hash one rank's complete local policy-gradient shard."""
    try:
        parameter_list = list(parameters)
    except TypeError as error:
        raise TypeError("policy optimizer parameters must be iterable") from error
    if not parameter_list:
        raise RuntimeError("policy optimizer group has no parameters")

    digest = hashlib.sha256()
    for index, parameter in enumerate(parameter_list):
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"policy optimizer parameter {index} is not a tensor")
        gradient = parameter.grad
        if gradient is None:
            digest.update(f"{index}:none\n".encode("ascii"))
            continue
        local = gradient.detach()
        if isinstance(local, DTensor):
            local = local.to_local()
        if local.layout != torch.strided:
            raise RuntimeError(
                f"policy optimizer gradient {index} is not strided storage"
            )
        strides = tuple(int(value) for value in local.stride())
        dense_storage_span = (
            0
            if local.numel() == 0
            else 1
            + sum(
                (int(size) - 1) * stride
                for size, stride in zip(local.shape, strides, strict=True)
            )
        )
        if any(stride < 0 for stride in strides) or (
            local.numel() > 0 and dense_storage_span != local.numel()
        ):
            raise RuntimeError(
                f"policy optimizer gradient {index} is not a dense strided shard"
            )
        digest.update(
            (
                f"{index}:{local.dtype}:{tuple(local.shape)}:{strides}:"
                f"{local.numel()}\n"
            ).encode("ascii")
        )
        if local.numel() == 0:
            continue
        flat = local.as_strided(
            (local.numel(),),
            (1,),
            storage_offset=local.storage_offset(),
        )
        elements_per_chunk = max(
            1, _POLICY_PARAMETER_DIGEST_CHUNK_BYTES // local.element_size()
        )
        for start in range(0, flat.numel(), elements_per_chunk):
            count = min(elements_per_chunk, flat.numel() - start)
            host_chunk = (
                flat.narrow(0, start, count)
                .to(device="cpu", non_blocking=False, copy=True)
                .contiguous()
            )
            digest.update(host_chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _policy_parameter_local_element_count(parameters: object) -> int:
    """Count local shard elements, including valid empty FSDP shards."""
    try:
        parameter_list = list(parameters)
    except TypeError as error:
        raise TypeError("policy optimizer parameters must be iterable") from error
    if not parameter_list:
        raise RuntimeError("policy optimizer group has no parameters")

    local_elements = 0
    for index, parameter in enumerate(parameter_list):
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"policy optimizer parameter {index} is not a tensor")
        local = parameter.detach()
        if isinstance(local, DTensor):
            local = local.to_local()
        local_elements += int(local.numel())
    return local_elements


def _sample_policy_parameter_shards(
    parameters: object, *, samples_per_tensor: int = 32
) -> tuple[torch.Tensor, int]:
    """Copy a deterministic bounded sample of every local policy shard to CPU."""
    if samples_per_tensor <= 0:
        raise ValueError("samples_per_tensor must be positive")
    try:
        parameter_list = list(parameters)
    except TypeError as error:
        raise TypeError("policy optimizer parameters must be iterable") from error
    if not parameter_list:
        raise RuntimeError("policy optimizer group has no parameters")

    samples = []
    local_elements = 0
    for index, parameter in enumerate(parameter_list):
        if not isinstance(parameter, torch.Tensor):
            raise TypeError(f"policy optimizer parameter {index} is not a tensor")
        local = parameter.detach()
        if isinstance(local, DTensor):
            local = local.to_local()
        if not local.is_contiguous():
            raise RuntimeError(
                f"policy optimizer parameter {index} is not contiguous"
            )
        flat = local.reshape(-1)
        local_elements += int(flat.numel())
        if flat.numel() == 0:
            continue
        sample_count = min(samples_per_tensor, int(flat.numel()))
        indices = torch.linspace(
            0,
            int(flat.numel()) - 1,
            steps=sample_count,
            device=flat.device,
            dtype=torch.int64,
        )
        samples.append(
            flat.index_select(0, indices)
            .to(device="cpu", dtype=torch.float32, copy=True)
            .contiguous()
        )
    return (
        torch.cat(samples) if samples else torch.empty(0, dtype=torch.float32),
        local_elements,
    )


def _distributed_policy_parameter_sample_delta(
    before: torch.Tensor,
    after: torch.Tensor,
    *,
    local_parameter_elements: int,
    device: torch.device,
) -> dict[str, float]:
    """Aggregate exact deltas over the deterministic bounded shard samples."""
    if before.device.type != "cpu" or after.device.type != "cpu":
        raise ValueError("policy parameter samples must reside on CPU")
    if before.shape != after.shape:
        raise RuntimeError("policy parameter sample geometry changed during update")
    delta = after.to(dtype=torch.float64) - before.to(dtype=torch.float64)
    local = torch.tensor(
        [
            float(delta.square().sum().item()),
            float(delta.numel()),
            float(delta.ne(0).count_nonzero().item()),
            float(local_parameter_elements),
        ],
        device=device,
        dtype=torch.float64,
    )
    local_max = torch.tensor(
        float(delta.abs().max().item()) if delta.numel() else 0.0,
        device=device,
        dtype=torch.float64,
    )
    torch.distributed.all_reduce(local, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(local_max, op=torch.distributed.ReduceOp.MAX)
    sum_squared, sample_count, changed_count, parameter_elements = local.tolist()
    if sample_count <= 0 or parameter_elements <= 0:
        raise RuntimeError("distributed policy parameter sample is empty")
    return {
        "actor/policy_parameter_sample_delta_l2": math.sqrt(sum_squared),
        "actor/policy_parameter_sample_delta_rms": math.sqrt(
            sum_squared / sample_count
        ),
        "actor/policy_parameter_sample_delta_abs_max": float(local_max.item()),
        "actor/policy_parameter_sample_changed_fraction": (
            changed_count / sample_count
        ),
        "actor/policy_parameter_sample_count": sample_count,
        "actor/policy_parameter_sample_coverage_fraction": (
            sample_count / parameter_elements
        ),
    }


def _distributed_policy_parameter_digest(
    parameters: object, *, device: torch.device
) -> str:
    """Hash each local shard and reject only a globally empty policy group."""
    local_error: Exception | None = None
    local_digest = ""
    local_elements = 0
    try:
        parameter_list = list(parameters)
        local_digest = _bounded_policy_parameter_digest(parameter_list)
        local_elements = _policy_parameter_local_element_count(parameter_list)
    except Exception as error:
        local_error = error
        rank = (
            int(torch.distributed.get_rank())
            if torch.distributed.is_initialized()
            else -1
        )
        print(
            json.dumps(
                {
                    "error_message": str(error),
                    "error_type": type(error).__name__,
                    "event": "policy_parameter_digest_error",
                    "rank": rank,
                },
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ),
            flush=True,
        )

    valid = torch.tensor(
        0.0 if local_error is not None else 1.0,
        device=device,
        dtype=torch.float32,
    )
    torch.distributed.all_reduce(valid, op=torch.distributed.ReduceOp.MIN)
    if float(valid.item()) != 1.0:
        detail = f": {local_error}" if local_error is not None else ""
        raise RuntimeError(
            "policy parameter digest failed on at least one distributed rank" + detail
        )
    global_elements = torch.tensor(
        local_elements,
        device=device,
        dtype=torch.int64,
    )
    torch.distributed.all_reduce(
        global_elements,
        op=torch.distributed.ReduceOp.SUM,
    )
    if int(global_elements.item()) <= 0:
        raise RuntimeError("distributed policy optimizer group has no shard elements")
    return local_digest


def _distributed_policy_parameter_changed(
    before: str, after: str, *, device: torch.device
) -> float:
    """Return one on every rank iff any complete local policy shard changed."""
    if not before or not after:
        raise ValueError("policy parameter digests must be non-empty")
    changed = torch.tensor(float(before != after), device=device, dtype=torch.float32)
    torch.distributed.all_reduce(changed, op=torch.distributed.ReduceOp.MAX)
    value = float(changed.item())
    if value not in {0.0, 1.0}:
        raise RuntimeError("distributed policy parameter change flag is invalid")
    return value


def _bounded_nested_tensor_digest(value: object) -> str:
    """Hash a nested rollout batch without materializing it all on the host."""
    digest = hashlib.sha256()

    def update(path: tuple[str, ...], item: object) -> None:
        encoded_path = json.dumps(
            path,
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
        digest.update(encoded_path)
        if isinstance(item, dict):
            digest.update(b"dict")
            for key in sorted(item):
                if not isinstance(key, str):
                    raise TypeError("bit-repro batch dictionaries require string keys")
                update((*path, key), item[key])
            return
        if isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode("ascii"))
            digest.update(str(len(item)).encode("ascii"))
            for index, child in enumerate(item):
                update((*path, str(index)), child)
            return
        if isinstance(item, torch.Tensor):
            local = item.detach()
            if isinstance(local, DTensor):
                local = local.to_local()
            metadata = {
                "dtype": str(local.dtype),
                "shape": list(local.shape),
                "stride": list(local.stride()),
            }
            digest.update(
                json.dumps(
                    metadata,
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("ascii")
            )
            contiguous = local.contiguous().view(-1)
            elements_per_chunk = max(
                1,
                _POLICY_PARAMETER_DIGEST_CHUNK_BYTES
                // max(1, contiguous.element_size()),
            )
            for start in range(0, contiguous.numel(), elements_per_chunk):
                count = min(elements_per_chunk, contiguous.numel() - start)
                host_chunk = (
                    contiguous.narrow(0, start, count)
                    .to(device="cpu", non_blocking=False, copy=True)
                    .contiguous()
                )
                digest.update(host_chunk.view(torch.uint8).numpy().tobytes())
            return
        if item is None or isinstance(item, (bool, int, float, str)):
            digest.update(
                json.dumps(
                    item,
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                ).encode("ascii")
            )
            return
        raise TypeError(
            "unsupported bit-repro batch value at "
            f"{'.'.join(path) or '<root>'}: {type(item).__name__}"
        )

    update((), value)
    return digest.hexdigest()


def _tensor_digest(value: torch.Tensor) -> str:
    return _bounded_nested_tensor_digest({"tensor": value})


def _torch_rng_fingerprint(device: object) -> dict[str, str]:
    result = {"cpu_sha256": _tensor_digest(torch.get_rng_state())}
    if isinstance(device, int):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "integer worker device requires an available CUDA device"
            )
        result["cuda_sha256"] = _tensor_digest(torch.cuda.get_rng_state())
        return result

    normalized_device = torch.device(device)
    if normalized_device.type == "cuda":
        result["cuda_sha256"] = _tensor_digest(
            torch.cuda.get_rng_state(normalized_device)
        )
    return result


def _runtime_determinism_evidence() -> dict[str, object]:
    cuda_backend = getattr(torch.backends, "cuda", None)
    matmul_backend = getattr(cuda_backend, "matmul", None)
    return {
        "cublas_workspace_config": os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        "cosmos3_deterministic_attention_backward": os.getenv(
            "DREAMRL_COSMOS3_DETERMINISTIC_ATTENTION_BACKWARD"
        ),
        "cosmos3_deterministic_vae_encode": os.getenv(
            "DREAMRL_COSMOS3_DETERMINISTIC_VAE_ENCODE"
        ),
        "cuda_device_max_connections": os.getenv("CUDA_DEVICE_MAX_CONNECTIONS"),
        "cuda_matmul_allow_tf32": (
            None
            if matmul_backend is None
            else bool(matmul_backend.allow_tf32)
        ),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "deterministic_algorithms": (
            torch.are_deterministic_algorithms_enabled()
        ),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "nccl_algo": os.getenv("NCCL_ALGO"),
        "nccl_proto": os.getenv("NCCL_PROTO"),
    }


def _host_metric_scalar(value: object) -> float:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("metric tensor must contain exactly one value")
        return float(value.detach().cpu().item())
    return float(value)


def _denoise_step_actor_lr_scale(
    scales: object,
    selected_step: Optional[int],
    stochastic_steps: int,
) -> float:
    if scales is None:
        return 1.0
    if selected_step is None:
        raise ValueError("denoise_step_actor_lr_scales requires a shared denoise step")
    values = [float(scale) for scale in scales]
    if len(values) != stochastic_steps:
        raise ValueError(
            "denoise_step_actor_lr_scales must contain one value per "
            f"stochastic denoise step ({stochastic_steps})"
        )
    if any(not np.isfinite(scale) or scale <= 0 for scale in values):
        raise ValueError(
            "denoise_step_actor_lr_scales values must be finite and positive"
        )
    if not 0 <= selected_step < stochastic_steps:
        raise ValueError(
            f"selected denoise step {selected_step} is outside [0, {stochastic_steps})"
        )
    return values[selected_step]


def _validated_denoise_step_order(
    order: object,
    stochastic_steps: int,
) -> Optional[list[int]]:
    if order is None:
        return None
    values = list(order)
    if any(
        isinstance(step, bool) or not isinstance(step, (int, np.integer))
        for step in values
    ):
        raise ValueError("denoise_step_order must contain only integer steps")
    values = [int(step) for step in values]
    if sorted(values) != list(range(stochastic_steps)):
        raise ValueError(
            "denoise_step_order must be a permutation of every stochastic "
            f"denoise step [0, {stochastic_steps})"
        )
    return values


def _configured_stochastic_denoise_step_count(model_cfg: DictConfig) -> int:
    model_type = SupportedModel(
        model_cfg.get("model_type", SupportedModel.GR00T_N2.value)
    )
    if model_type == SupportedModel.COSMOS3:
        cosmos3_cfg = model_cfg.get("cosmos3", {})
        policy_options = cosmos3_cfg.get("policy_options", {})
        train_num_steps = int(
            policy_options.get("train_num_steps", model_cfg.get("num_steps", 4))
        )
        stochastic_steps = int(
            policy_options.get(
                "stochastic_denoise_steps",
                train_num_steps - 1,
            )
        )
    else:
        rl_head_config = model_cfg.get("rl_head_config", {})
        stochastic_steps = n2_stochastic_denoise_step_count(
            int(model_cfg.get("num_steps", 4)),
            rl_head_config.get("noise_method", None),
        )
    if stochastic_steps <= 0:
        raise ValueError("model must expose at least one stochastic denoise step")
    return stochastic_steps


def _is_task2_imagined_config(cfg: DictConfig) -> bool:
    return (
        OmegaConf.select(cfg, "env.train.env_type", default="")
        == "cosmos3_edge_imagined_task2"
    )


def _task2_terminal_reward_success_mask(rewards: torch.Tensor) -> torch.Tensor:
    """Return Task2 RM success without changing rewards or optimizer input."""

    if not isinstance(rewards, torch.Tensor) or rewards.ndim < 2:
        raise ValueError("Task2 GRPO rewards must be a tensor with a batch dimension")
    if not rewards.is_floating_point() or not torch.isfinite(rewards).all():
        raise ValueError("Task2 GRPO rewards must be finite floating-point values")
    if not torch.all((rewards == 0.0) | (rewards == 5.0)):
        raise ValueError("Task2 GRPO rewards must be terminal binary 0/5")
    return rewards == 5.0


def _task2_adamw_state_step(
    optimizer: torch.optim.Optimizer, expected: int
) -> int:
    """Validate AdamW state, allowing absent/empty state for empty FSDP shards."""

    if not isinstance(optimizer, torch.optim.AdamW):
        raise RuntimeError("Task2 fresh optimizer must be AdamW")
    if type(expected) is not int or expected < 0:
        raise ValueError("Task2 AdamW expected step must be nonnegative")
    parameters = [
        parameter
        for group in optimizer.param_groups
        for parameter in group.get("params", [])
        if parameter is not None
    ]
    if not parameters or len({id(parameter) for parameter in parameters}) != len(
        parameters
    ):
        raise RuntimeError("Task2 AdamW parameter inventory differs")
    parameter_ids = {id(parameter) for parameter in parameters}
    if any(id(parameter) not in parameter_ids for parameter in optimizer.state):
        raise RuntimeError("Task2 AdamW state contains unknown parameters")
    observed = set()
    observed_with_grad = set()
    parameter_count_with_grad = 0
    for parameter in parameters:
        state = optimizer.state.get(parameter)
        # DCP omits empty shards; optimizer offload/onload inserts {} for them.
        if parameter not in optimizer.state or (
            isinstance(state, dict) and not state
        ):
            local_parameter = (
                parameter.to_local() if isinstance(parameter, DTensor) else parameter
            )
            if local_parameter.numel() == 0:
                continue
            raise RuntimeError("Task2 AdamW state misses a nonempty local parameter")
        if not isinstance(state, dict) or set(state) != {
            "step",
            "exp_avg",
            "exp_avg_sq",
        }:
            raise RuntimeError("Task2 AdamW state schema differs")
        step = state["step"]
        if isinstance(step, DTensor):
            step = step.to_local()
        if isinstance(step, torch.Tensor):
            if step.numel() != 1:
                raise RuntimeError("Task2 AdamW state step must be scalar")
            value = float(step.detach().cpu().item())
        elif type(step) in {int, float}:
            value = float(step)
        else:
            raise RuntimeError("Task2 AdamW state step type differs")
        if not value.is_integer() or not 0.0 <= value <= float(expected):
            raise RuntimeError(
                "Task2 AdamW state step is outside the completed-update range: "
                f"{value} not in [0.0, {expected}.0]"
            )
        observed.add(value)
        if parameter.grad is not None:
            parameter_count_with_grad += 1
            observed_with_grad.add(value)
    if expected == 0 and observed and observed != {0.0}:
        raise RuntimeError(
            f"Task2 AdamW state step differs: {sorted(observed)} != [{expected}.0]"
        )
    if expected > 0 and parameter_count_with_grad > 0:
        if 0.0 in observed_with_grad:
            raise RuntimeError(
                "Task2 AdamW left an active parameter at materialization step zero"
            )
        if float(expected) not in observed_with_grad:
            raise RuntimeError(
                "Task2 AdamW active state did not reach the completed update: "
                f"active={sorted(observed_with_grad)}, all={sorted(observed)}, "
                f"expected={expected}.0"
            )
    return expected


def _distributed_finite_metric_mean(
    values: list[object],
    *,
    device: torch.device,
    group=None,
) -> tuple[float, float]:
    host_values = np.asarray([_host_metric_scalar(value) for value in values])
    finite_values = host_values[np.isfinite(host_values)]
    stats = torch.tensor(
        [finite_values.sum(), finite_values.size, host_values.size],
        device=device,
        dtype=torch.float64,
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            stats,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
    finite_sum, finite_count, total_count = stats.cpu().tolist()
    mean = finite_sum / finite_count if finite_count else float("nan")
    valid_fraction = finite_count / total_count if total_count else 0.0
    return mean, valid_fraction


def process_nested_dict_for_adv(nested_dict, rollout_epoch):
    """
    original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
    target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]
    """
    ret_dict = {}
    for key, value in nested_dict.items():
        if isinstance(value, torch.Tensor):
            new_value = value.reshape(
                rollout_epoch, -1, *value.shape[1:]
            )  # [rollout_epoch, n_chunk_step, bsz, ...]
            new_value = new_value.transpose(
                0, 1
            )  # [n_chunk_step, rollout_epoch, bsz, ...]
            new_value = new_value.reshape(new_value.shape[0], -1, *new_value.shape[3:])
            ret_dict[key] = new_value
        elif isinstance(value, dict):
            ret_dict[key] = process_nested_dict_for_adv(value, rollout_epoch)
    return ret_dict


def process_nested_dict_for_train(nested_dict, shuffle_id):
    ret_dict = {}
    for key, value in nested_dict.items():
        if key in ["dones", "terminations", "truncations", "prev_values"]:
            value = value[:-1]
        if "env_info" in key:
            raise NotImplementedError
        if value is None:
            ret_dict[key] = None
        if isinstance(value, torch.Tensor):
            ret_dict[key] = value.reshape(-1, *value.shape[2:])[shuffle_id]
        elif isinstance(value, dict):
            ret_dict[key] = process_nested_dict_for_train(value, shuffle_id)
    return ret_dict


def _validate_grpo_training_loss_masks(
    loss_mask: Optional[torch.Tensor],
    batch_size_per_rank: int,
    collective_device: torch.device,
) -> None:
    """Fail every actor rank together when a GRPO training batch is empty."""
    if loss_mask is None:
        return
    if loss_mask.dtype != torch.bool:
        raise TypeError("GRPO training loss_mask must be boolean")
    if type(batch_size_per_rank) is not int or batch_size_per_rank <= 0:
        raise ValueError("GRPO rank batch size must be a positive integer")
    sample_count = int(loss_mask.shape[0])
    if sample_count % batch_size_per_rank:
        raise ValueError("GRPO samples do not form complete global batches")

    row_valid = loss_mask.reshape(sample_count, -1).any(dim=1)
    global_batch_valid_rows = row_valid.reshape(
        -1, batch_size_per_rank
    ).sum(dim=1).to(device=collective_device, dtype=torch.int64)
    every_rank_has_data = torch.tensor(
        int(row_valid.any().item()),
        device=collective_device,
        dtype=torch.int64,
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            global_batch_valid_rows,
            op=torch.distributed.ReduceOp.SUM,
        )
        torch.distributed.all_reduce(
            every_rank_has_data,
            op=torch.distributed.ReduceOp.MIN,
        )
    if not int(every_rank_has_data.item()):
        raise ValueError(
            "at least one GRPO actor rank has no valid training rows"
        )
    if bool((global_batch_valid_rows == 0).any().item()):
        raise ValueError("GRPO global training batch has no valid rows")


def _expanded_advantage_mask(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    if loss_mask is None:
        return torch.ones_like(advantages, dtype=torch.bool)
    mask = loss_mask.to(device=advantages.device, dtype=torch.bool)
    while mask.ndim < advantages.ndim:
        mask = mask.unsqueeze(-1)
    try:
        return mask.expand_as(advantages)
    except RuntimeError as error:
        raise ValueError(
            f"advantage mask shape {tuple(mask.shape)} cannot broadcast to "
            f"{tuple(advantages.shape)}"
        ) from error


def normalize_embodied_advantages_global(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    *,
    normalization_weights: Optional[torch.Tensor] = None,
    group=None,
    collective_device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Normalize valid advantages from float64 moments over all actor ranks."""
    valid = _expanded_advantage_mask(advantages, loss_mask)
    values = advantages[valid].to(dtype=torch.float64)
    if normalization_weights is None:
        weights = torch.ones_like(values)
    else:
        try:
            expanded_weights = torch.broadcast_to(
                normalization_weights, advantages.shape
            )
        except RuntimeError as error:
            raise ValueError(
                "advantage normalization weights with shape "
                f"{tuple(normalization_weights.shape)} cannot broadcast to "
                f"{tuple(advantages.shape)}"
            ) from error
        weights = expanded_weights[valid].to(dtype=torch.float64)
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError(
                "valid advantage normalization weights must be finite and positive"
            )
    stats = torch.stack(
        (
            torch.tensor(
                float(values.numel()),
                dtype=torch.float64,
                device=values.device,
            ),
            weights.sum(),
            (values * weights).sum(),
            (values.square() * weights).sum(),
        )
    )
    if torch.distributed.is_initialized():
        reduce_stats = (
            stats.to(device=collective_device)
            if collective_device is not None
            else stats
        )
        torch.distributed.all_reduce(
            reduce_stats,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        stats = reduce_stats.to(device=advantages.device)

    count, weight_sum = stats[:2]
    if count.item() <= 0 or weight_sum.item() <= 0:
        raise RuntimeError("global advantage normalization has no valid samples")
    mean = stats[2] / weight_sum
    variance = (stats[3] / weight_sum - mean.square()).clamp_min(0.0)
    std = variance.sqrt()
    normalized = torch.zeros_like(advantages)
    normalized[valid] = (
        (advantages[valid].to(dtype=torch.float64) - mean) / (std + 1e-8)
    ).to(dtype=advantages.dtype)
    return normalized, {
        "count": int(count.item()),
        "weight_sum": float(weight_sum.item()),
        "mean": float(mean.item()),
        "std": float(std.item()),
    }


def _expanded_language_cache_ids(
    language_cache_ids: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    if (
        language_cache_ids.dtype == torch.bool
        or language_cache_ids.is_floating_point()
        or language_cache_ids.is_complex()
    ):
        raise ValueError("language cache IDs must use an integer dtype")
    cache_ids = language_cache_ids.to(device=advantages.device)
    while cache_ids.ndim > advantages.ndim and cache_ids.shape[-1] == 1:
        cache_ids = cache_ids.squeeze(-1)
    while cache_ids.ndim < advantages.ndim:
        cache_ids = cache_ids.unsqueeze(-1)
    try:
        cache_ids = cache_ids.expand_as(advantages)
    except RuntimeError as error:
        raise ValueError(
            f"language cache ID shape {tuple(cache_ids.shape)} cannot broadcast "
            f"to advantages {tuple(advantages.shape)}"
        ) from error
    if (cache_ids < 0).any():
        raise ValueError("language cache IDs must be nonnegative")
    return cache_ids.to(dtype=torch.long)


def normalize_embodied_advantages_task_global(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    language_cache_ids: torch.Tensor,
    *,
    scale: str = "per_task",
    normalization_weights: Optional[torch.Tensor] = None,
    group=None,
    collective_device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Center each task and scale over all actor ranks."""
    if scale not in {"per_task", "global"}:
        raise ValueError("task-global advantage scale must be per_task or global")
    valid = _expanded_advantage_mask(advantages, loss_mask)
    cache_ids = _expanded_language_cache_ids(language_cache_ids, advantages)
    values = advantages[valid].to(dtype=torch.float64)
    valid_cache_ids = cache_ids[valid]
    if normalization_weights is None:
        weights = torch.ones_like(values)
    else:
        try:
            expanded_weights = torch.broadcast_to(
                normalization_weights, advantages.shape
            )
        except RuntimeError as error:
            raise ValueError(
                "advantage normalization weights with shape "
                f"{tuple(normalization_weights.shape)} cannot broadcast to "
                f"{tuple(advantages.shape)}"
            ) from error
        weights = expanded_weights[valid].to(dtype=torch.float64)
        if not torch.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError(
                "valid advantage normalization weights must be finite and positive"
            )

    local_max = int(valid_cache_ids.max().item()) if valid_cache_ids.numel() else -1
    max_cache_id = torch.tensor(
        local_max,
        dtype=torch.long,
        device=advantages.device,
    )
    if torch.distributed.is_initialized():
        reduced_max = (
            max_cache_id.to(device=collective_device)
            if collective_device is not None
            else max_cache_id
        )
        torch.distributed.all_reduce(
            reduced_max,
            op=torch.distributed.ReduceOp.MAX,
            group=group,
        )
        max_cache_id = reduced_max.to(device=advantages.device)
    max_cache_id_value = int(max_cache_id.item())
    if max_cache_id_value < 0:
        raise RuntimeError("task-global advantage normalization has no valid samples")

    stats = torch.zeros(
        (max_cache_id_value + 1, 4),
        dtype=torch.float64,
        device=advantages.device,
    )
    if values.numel():
        rows = torch.stack(
            (
                torch.ones_like(values),
                weights,
                values * weights,
                values.square() * weights,
            ),
            dim=-1,
        )
        stats.index_add_(0, valid_cache_ids, rows)
    if torch.distributed.is_initialized():
        reduced_stats = (
            stats.to(device=collective_device)
            if collective_device is not None
            else stats
        )
        torch.distributed.all_reduce(
            reduced_stats,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        stats = reduced_stats.to(device=advantages.device)

    populated = stats[:, 0] > 0
    if not populated.any() or (stats[populated, 1] <= 0).any():
        raise RuntimeError(
            "task-global advantage normalization has invalid task weights"
        )
    means = torch.zeros_like(stats[:, 0])
    stds = torch.zeros_like(stats[:, 0])
    means[populated] = stats[populated, 2] / stats[populated, 1]
    variances = (
        stats[populated, 3] / stats[populated, 1] - means[populated].square()
    ).clamp_min(0.0)
    stds[populated] = variances.sqrt()

    if scale == "global":
        weight_sum = stats[populated, 1].sum()
        centered_variance = (variances * stats[populated, 1]).sum() / weight_sum
        centered_std = centered_variance.clamp_min(0.0).sqrt()
    else:
        centered_std = None

    normalized = torch.zeros_like(advantages)
    if values.numel():
        normalizers = (
            centered_std if centered_std is not None else stds[valid_cache_ids]
        )
        normalized[valid] = (
            (values - means[valid_cache_ids]) / (normalizers + 1e-8)
        ).to(dtype=advantages.dtype)
    metrics: dict[str, float] = {"task_count": int(populated.sum().item())}
    if centered_std is not None:
        metrics["global_centered_std"] = float(centered_std.item())
    for cache_id in populated.nonzero(as_tuple=False).flatten().tolist():
        metrics.update(
            {
                f"cache_{cache_id}_count": int(stats[cache_id, 0].item()),
                f"cache_{cache_id}_weight_sum": float(stats[cache_id, 1].item()),
                f"cache_{cache_id}_mean": float(means[cache_id].item()),
                f"cache_{cache_id}_std": float(stds[cache_id].item()),
            }
        )
    return normalized, metrics


def retain_positive_embodied_advantages(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    eligibility_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Keep positive policy advantages while preserving the critic targets."""
    valid = _expanded_advantage_mask(advantages, loss_mask)
    eligible = valid
    if eligibility_mask is not None:
        eligible = eligible & _expanded_advantage_mask(advantages, eligibility_mask)
    values = advantages[eligible]
    if values.numel() == 0:
        if eligibility_mask is None:
            raise RuntimeError("positive-only advantages have no valid samples")
        return torch.zeros_like(advantages), {
            "advantage/positive_only_count": 0,
            "advantage/positive_only_positive_fraction": 0.0,
            "advantage/positive_only_negative_fraction": 0.0,
            "advantage/successful_episode_fraction": 0.0,
        }
    retained = torch.zeros_like(advantages)
    retained[eligible] = values.clamp_min(0.0)
    metrics = {
        "advantage/positive_only_count": int(values.numel()),
        "advantage/positive_only_positive_fraction": float(
            (values > 0).float().mean().item()
        ),
        "advantage/positive_only_negative_fraction": float(
            (values < 0).float().mean().item()
        ),
    }
    if eligibility_mask is not None:
        metrics["advantage/successful_episode_fraction"] = float(
            eligible.sum().item() / valid.sum().item()
        )
    return retained, metrics


def scale_negative_embodied_advantages(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Down-weight negative policy advantages without changing critic targets."""
    if not np.isfinite(scale) or not 0.0 <= scale <= 1.0:
        raise ValueError("negative advantage scale must be finite and in [0, 1]")
    valid = _expanded_advantage_mask(advantages, loss_mask)
    if not valid.any():
        raise RuntimeError("negative advantage scaling has no valid samples")
    negative = valid & (advantages < 0)
    scaled = advantages.clone()
    scaled[negative] *= scale
    return scaled, {
        "advantage/negative_scale": float(scale),
        "advantage/negative_fraction": float(
            negative.sum().item() / valid.sum().item()
        ),
    }


def distributed_scalar_mean(
    values: list[float | torch.Tensor],
    *,
    device: torch.device,
    group=None,
) -> float:
    """Return a sample-count-weighted scalar mean across actor ranks."""
    if not values:
        raise RuntimeError("distributed scalar mean requires at least one value")
    scalars = []
    for value in values:
        scalar = torch.as_tensor(value).detach()
        if scalar.numel() != 1:
            raise ValueError("distributed scalar mean values must be scalar")
        scalars.append(scalar.to(device=device, dtype=torch.float64).reshape(()))
    stats = torch.stack(
        (
            torch.stack(scalars).sum(),
            torch.tensor(float(len(scalars)), device=device, dtype=torch.float64),
        )
    )
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(
            stats,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
    if stats[1].item() <= 0:
        raise RuntimeError("distributed scalar mean has no values")
    return float((stats[0] / stats[1]).item())


def successful_embodied_episode_mask(
    rewards: torch.Tensor,
    dones: torch.Tensor,
) -> torch.Tensor:
    """Mark every chunk belonging to an episode with a positive reward."""
    if rewards.ndim < 2 or dones.ndim < 2:
        raise ValueError("rewards and dones must include time and batch dimensions")
    time_steps, batch_size = rewards.shape[:2]
    if dones.shape[:2] != (time_steps + 1, batch_size):
        raise ValueError(
            "dones must have one more time step than rewards with the same batch "
            f"size, got rewards={tuple(rewards.shape)}, dones={tuple(dones.shape)}"
        )

    step_success = rewards.reshape(time_steps, batch_size, -1).gt(0).any(dim=-1)
    step_dones = dones.reshape(time_steps + 1, batch_size, -1).bool().any(dim=-1)
    backward = torch.zeros_like(step_success)
    future_success = torch.zeros(batch_size, dtype=torch.bool, device=rewards.device)
    for step in reversed(range(time_steps)):
        future_success = future_success & ~step_dones[step + 1]
        future_success = future_success | step_success[step]
        backward[step] = future_success

    forward = torch.zeros_like(step_success)
    past_success = torch.zeros(batch_size, dtype=torch.bool, device=rewards.device)
    for step in range(time_steps):
        past_success = past_success | step_success[step]
        forward[step] = past_success
        past_success = past_success & ~step_dones[step + 1]

    return (forward | backward).unsqueeze(-1)


def embodied_advantage_diagnostics(
    advantages: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    language_cache_ids: Optional[torch.Tensor],
) -> dict[str, float]:
    """Return rank-local raw-advantage moments without changing training."""
    valid = _expanded_advantage_mask(advantages, loss_mask)

    def summarize(values: torch.Tensor, prefix: str) -> dict[str, float]:
        values = values.to(dtype=torch.float64)
        count = values.numel()
        if count == 0:
            return {}
        return {
            f"{prefix}_count": count,
            f"{prefix}_mean": float(values.mean().item()),
            f"{prefix}_std": float(values.std(unbiased=False).item()),
        }

    metrics = summarize(advantages[valid], "advantage/raw_local")
    if language_cache_ids is None:
        return metrics

    cache_ids = _expanded_language_cache_ids(language_cache_ids, advantages)

    for cache_id in torch.unique(cache_ids[valid]).tolist():
        task_values = advantages[valid & (cache_ids == cache_id)]
        metrics.update(summarize(task_values, f"advantage/task_cache_{int(cache_id)}"))
    return metrics


def compute_rollout_train_kl(
    m_batch: dict, loss_mask: torch.Tensor
) -> Optional[torch.Tensor]:
    """
    Compute the masked mean of absolute difference between rollout and training logprobs.

    Args:
        m_batch: Dictionary containing 'rollout_logprobs' and 'recomputed_logprobs'.
        loss_mask: Mask tensor for computing weighted mean.

    Returns:
        Masked mean of abs(recomputed_logprobs - rollout_logprobs), or None if keys are missing.
    """
    if "rollout_logprobs" not in m_batch or "recomputed_logprobs" not in m_batch:
        return None
    rollout_logprobs = m_batch["rollout_logprobs"]
    recomputed_logprobs = m_batch["recomputed_logprobs"]
    kl = torch.abs(recomputed_logprobs - rollout_logprobs)
    return masked_mean(kl, loss_mask)


def embodied_reference_kl_loss(
    logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    loss_mask: Optional[torch.Tensor],
    penalty_type: str,
) -> torch.Tensor:
    """Compute reference KL from the whole action-chunk log-probability."""
    if logprobs.shape != reference_logprobs.shape:
        raise ValueError(
            "reference log-probability shape mismatch: "
            f"current={tuple(logprobs.shape)}, "
            f"reference={tuple(reference_logprobs.shape)}"
        )
    batch_size = logprobs.shape[0]
    chunk_logprobs = logprobs.reshape(batch_size, -1).sum(dim=-1)
    reference_chunk_logprobs = reference_logprobs.reshape(batch_size, -1).sum(dim=-1)
    chunk_mask = None
    if loss_mask is not None:
        chunk_mask = loss_mask.reshape(batch_size, -1).bool().any(dim=-1)
    return masked_mean(
        kl_penalty(chunk_logprobs, reference_chunk_logprobs, penalty_type),
        chunk_mask,
    )


class FSDPActor(FSDPModelManager, Worker):
    def __init__(
        self,
        cfg: DictConfig,
        placement: ModelParallelComponentPlacement,
        cfg_fsdp: Optional[DictConfig] = None,
    ) -> None:
        """
        FSDPActor worker used to train the model with data from rollout workers.

        Args:
            cfg (DictConfig): The global yaml configuration.
            placement (ModelParallelComponentPlacement): The accelerator placement for actor worker.
        """
        if cfg_fsdp is None:
            cfg_fsdp = cfg.actor
        Worker.__init__(self)
        super().__init__(cfg_fsdp, self._world_size, self._rank)

        self.cfg = cfg

        self.response_len = (
            cfg.actor.model.encoder_seq_length - cfg.data.max_prompt_length
        )
        self.calculate_entropy = cfg.algorithm.calculate_entropy
        self.calculate_entropy_loss = (
            cfg.algorithm.entropy_bonus > 0 and self.calculate_entropy
        )
        self.kl_beta = cfg.algorithm.kl_beta
        self.kl_penalty_type = cfg.algorithm.kl_penalty_type
        self.reinpp_kl_beta = cfg.algorithm.get("reinpp_kl_beta", 0.0)
        self.combine_reference_model = cfg.actor.get("combine_reference_model", True)

        self.total_batch_size_per_dp = (
            cfg.data.rollout_batch_size * cfg.algorithm.group_size // self._world_size
        )

        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = placement
        self.is_pipeline = self._component_placement.is_disaggregated
        self.ref_policy_state_dict = None
        if self.is_pipeline:
            self._inference_group_name = cfg.inference.group_name
            self._inference_world_size = self._component_placement.get_world_size(
                "inference"
            )
            self._inference_dst_map: dict[int, list[str]] = {}
        else:
            self._inference_group_name = None
            self._inference_world_size = 0
            self._inference_dst_map = None
        self.loss_agg_func = get_loss_agg_func(cfg.algorithm.loss_agg_func)
        self.enable_offload = not self.is_pipeline and cfg.actor.get(
            "enable_offload", False
        )
        self.micro_batch_size = cfg.actor.micro_batch_size
        self.n_mini_batches = cfg.algorithm.n_minibatches
        self.task_type = cfg.runner.task_type
        self.entropy_op_type = cfg.algorithm.get("entropy_op_type", "flash_attn")
        self.enable_dp_load_balance = cfg.actor.get("enable_dp_load_balance", False)
        self.lr_sched_sync_with_optim = cfg.actor.get("lr_sched_sync_with_optim", True)
        self.enable_dynamic_batch_size = cfg.runner.get(
            "enable_dynamic_batch_size", False
        )
        if self.is_pipeline:
            assert not self.enable_dp_load_balance, (
                "DP load balance is not supported in pipeline mode."
            )
            assert not self.enable_dynamic_batch_size, (
                "Dynamic batch size is not supported in pipeline mode."
            )
        self.max_tokens_per_mbs = cfg.runner.get("max_tokens_per_mbs", 2048)
        self.variable_seq_lengths = self.cfg.actor.model.get(
            "variable_seq_lengths", False
        )

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend
        (FSDP/FSDP2) to wrap it. If needed, offload model parameters and optimizer states to CPU.
        If kl_beta > 0, retrieve the reference policy model state dict to CPU.
        If mode is disaggregated, setup which inference ranks it needs to sync weights to by
        doing a handshake with inference workers.
        """
        self.setup_model_and_optimizer()
        if (
            self.kl_beta > 0 or self.reinpp_kl_beta > 0
        ) and self.combine_reference_model:
            self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)
            self.offload_model_buffer = {}

        if self.enable_offload and not self.is_pipeline:
            self.offload_param_and_grad()
            self.offload_optimizer()
        self._setup_rollout_weight_dst_ranks()

    def _setup_rollout_weight_dst_ranks(self) -> None:
        """Setup destination ranks for token and weight communication."""
        rank_map = RankMapper.get_actor_rank_to_rollout_rank_map(
            self._component_placement
        )
        self._weight_dst_rank_in_rollout = rank_map[self._rank]
        self.log_info(
            f"Actor rank {self._rank} will send weights to {self._weight_dst_rank_in_rollout}"
        )

    def del_reshard_state_dict(self) -> None:
        """Just for interface compatibility with MegatronActor."""
        pass

    def sync_model_to_inference(self) -> None:
        """
        Sync the model's full state dict to the inference worker.
        The model state_dict is the reference of actor's model
        parameters(by setting cpu_offload=False).
        """
        if not self._inference_dst_map:
            self._strategy.setup_actor_sync_inference_ranks(self)

        if self.enable_offload and not self.is_optimizer_offloaded:
            self.offload_optimizer()

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device, False)

        inference_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        # NOTE: we have already know which inference rank needs which params
        # by calling _strategy.setup_actor_sync_inference_ranks() to do handshake
        # with each inference rank. just send them accordingly.
        for rank, needed_params in self._inference_dst_map.items():
            sended_params = {}
            for name in needed_params:
                if name in inference_state_dict:
                    # mentioned again, no ShardedTensor here.
                    sended_params[name] = (
                        inference_state_dict[name].to_local()
                        if isinstance(inference_state_dict[name], DTensor)
                        else inference_state_dict[name]
                    )
            self.send(
                object=sended_params,
                dst_group_name=self._inference_group_name,
                dst_rank=rank,
                async_op=True,
            )

        if self.enable_offload and not self.is_weight_offloaded:
            self.offload_param_and_grad()

        torch.distributed.barrier()

    @Worker.timer("actor/sync_model_to_rollout")
    def sync_model_to_rollout(self):
        """
        Sync the model's full state dict to the rollout worker.
        """
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        rollout_dtype = None
        if self._cfg.get("sync_precision", None) is not None:
            rollout_dtype = torch_dtype_from_precision(self._cfg.sync_precision)

        rollout_state_dict = self.get_model_state_dict(
            cpu_offload=False, full_state_dict=False
        )
        has_visual = any("visual." in k for k in rollout_state_dict.keys())
        model_bucket_list = self.divide_model_to_bucket(rollout_state_dict, has_visual)
        del rollout_state_dict
        send_handles = []
        buffer = {}
        for bucket_idx, model_bucket in enumerate(model_bucket_list):
            for k, v in model_bucket.items():
                if isinstance(v, DTensor):
                    v = v.full_tensor()
                if rollout_dtype is not None:
                    v = v.to(rollout_dtype)
                if not self.is_pipeline:
                    v = reduce_tensor(v)
                buffer[k] = v
            if bucket_idx == 0:
                buffer["bucket_length"] = len(model_bucket_list)

            for send_handle in send_handles:
                send_handle.wait()
            send_handles = []

            if not self.is_pipeline:
                send_handle = self.send(
                    buffer,
                    self._rollout_group_name,
                    self._weight_dst_rank_in_rollout,
                    async_op=True,
                )
                send_handles.append(send_handle)
            else:
                for rank in self._weight_dst_rank_in_rollout:
                    send_handle = self.send(
                        buffer,
                        self._rollout_group_name,
                        rank,
                        async_op=True,
                    )
                    send_handles.append(send_handle)
            buffer = {}

        for send_handle in send_handles:
            send_handle.wait()

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad()

        clear_memory(sync=False)

    def get_batch(
        self, channel: Channel
    ) -> tuple[dict[str, torch.Tensor], RolloutResult]:
        result: RolloutResult = channel.get()

        batch = result.to_actor_batch(
            self.cfg.data.max_prompt_length,
            self.cfg.actor.model.encoder_seq_length,
            self.tokenizer.eos_token_id,
        )
        return batch, result

    def get_dynamic_batch_as_much(
        self,
        input_channel: Channel,
        min_result_len: int,
        max_result_len: int,
        cliped_results=[],
        unfinished_result=None,
    ):
        assert not input_channel.is_local
        rollout_results = cliped_results
        # get min_result_len
        while len(rollout_results) < min_result_len:
            if unfinished_result is not None:
                rollout_result: RolloutResult = unfinished_result.wait()
                unfinished_result = None
            else:
                rollout_result: RolloutResult = input_channel.get()
            rollout_results.append(rollout_result)

        # try to get result as much
        # get result in every 0.1s and do all reduce to get the min result between dp (result_len)
        # stop at: the min result between dp (result_len) is same as the last min result
        last_result_len = 0
        result_len = len(rollout_results)
        time_until = time.time() + 0.1
        while last_result_len < result_len:
            if len(rollout_results) < max_result_len:
                if unfinished_result is None:
                    unfinished_result = input_channel.get(async_op=True)
                else:
                    time.sleep(0.001)
                if unfinished_result.done():
                    rollout_results.append(unfinished_result.wait())
                    unfinished_result = None
                if time.time() >= time_until:
                    last_result_len = result_len
                    result_len = all_reduce_int(len(rollout_results))
                    if last_result_len < result_len:
                        time_until = time.time() + 0.1
            else:
                last_result_len = result_len
                result_len = all_reduce_int(len(rollout_results))

        cliped_results = list(rollout_results[result_len:])
        rollout_results = rollout_results[:result_len]

        batches = []
        for rollout_result in rollout_results:
            batch = rollout_result.to_actor_batch(
                self.cfg.data.max_prompt_length,
                self.cfg.actor.model.encoder_seq_length,
                self.tokenizer.eos_token_id,
            )
            batches.append(batch)

        batch = RolloutResult.merge_batches(batches)
        rollout_result = RolloutResult.merge_result_list(rollout_results)
        return batch, rollout_result, result_len, cliped_results, unfinished_result

    @staticmethod
    def _split_to_micro_batch(
        batch,
        enable_dynamic_batch_size: bool,
        *,
        max_tokens_per_mbs: Optional[int] = None,
        split_num,
    ):
        if enable_dynamic_batch_size:
            (
                micro_batches_iter,
                _,
                micro_batch_cnt,
                dbs_indices,
            ) = split_dynamic_batch_size(
                batch=batch,
                cp_world_size=1,
                vpp_world_size=1,
                max_tokens_per_mbs=max_tokens_per_mbs,
                microbatch_group_size_per_vp_stage=1,
            )
        else:
            micro_batch_cnt = split_num
            micro_batches_iter = get_iterator_k_split(batch, micro_batch_cnt)
            dbs_indices = None
        return micro_batches_iter, micro_batch_cnt, dbs_indices

    def _load_weight_and_optimizer(self) -> None:
        # Acquire the GPUs to ensure that no one is using them before loading models
        # Otherwise, it may lead to OOM
        with self.device_lock:
            if not self.enable_offload:
                return
            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device)
            if self.is_optimizer_offloaded:
                self.load_optimizer(self.device)

    def compute_logprobs(self, logits, target):
        return compute_logprobs_from_logits(
            logits,
            target,
            op_type=self.entropy_op_type,
        )

    def forward_batch(
        self, m_batch: dict[str, torch.Tensor], calculate_entropy: bool = False
    ) -> torch.Tensor:
        input_ids = m_batch["input_ids"]
        attention_mask = m_batch["attention_mask"]
        position_ids = m_batch["position_ids"]

        multi_modal_inputs = {}
        if "multi_modal_inputs" in m_batch.keys():
            for key in m_batch["multi_modal_inputs"][0].keys():
                multi_modal_inputs[key] = torch.cat(
                    [inputs[key] for inputs in m_batch["multi_modal_inputs"]],
                    dim=0,
                ).to(Worker.torch_device_type)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            max_seq_len_pack = self.max_tokens_per_mbs
            max_seq_len_unpack = self.cfg.actor.model.encoder_seq_length
            max_prompt_len = self.cfg.data.max_prompt_length
            max_response_len = max_seq_len_unpack - max_prompt_len
            idx_starts, idx_ends = prepare_pack_fsdp(m_batch, max_prompt_len)

            input_ids, position_ids, attention_mask = pack_fsdp_input(
                input_ids,
                position_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_pack=max_seq_len_pack,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_to_fixed_len=not self.variable_seq_lengths,
            )

        with self.amp_context:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                **multi_modal_inputs,
            )

        logits: torch.Tensor = outputs.logits

        logits.div_(self.cfg.algorithm.sampling_params.temperature)

        if self.enable_dynamic_batch_size or self.variable_seq_lengths:
            logprobs = unpack_fsdp_logprobs(
                logits,
                input_ids,
                idx_starts=idx_starts,
                idx_ends=idx_ends,
                max_seq_len_unpack=max_seq_len_unpack,
                eos_token_id=self.tokenizer.eos_token_id,
                compute_logprobs_fn=self.compute_logprobs,
            )
            logprobs = logprobs[:, -max_response_len:]
        else:
            # (bsz, response_length, vocab_size)
            logits = logits[:, -self.response_len - 1 : -1, :]
            responses = input_ids[:, -self.response_len :]
            logprobs = self.compute_logprobs(logits, responses)

        if calculate_entropy:
            entropy = compute_entropy_from_logits(logits)

            if self.enable_dynamic_batch_size or self.variable_seq_lengths:
                entropy = unpack_sequences(
                    entropy, idx_starts, idx_ends, max_seq_len_unpack, pad_val=0
                )[:, -self.response_len :]

            return logprobs, entropy

        return logprobs

    def inference_step(
        self,
        batch: dict[str, torch.Tensor],
        num_sequences: int,
        compute_ref_logprobs: bool,
    ):
        micro_batches_iter, _, dbs_indices = self._split_to_micro_batch(
            batch,
            self.enable_dynamic_batch_size,
            max_tokens_per_mbs=self.max_tokens_per_mbs,
            split_num=num_sequences
            // self.cfg.algorithm.logprob_forward_micro_batch_size,
        )
        if self.enable_dynamic_batch_size:
            indices = sum(dbs_indices, [])
            revert_indices = torch.tensor(
                get_reverse_idx(indices),
                dtype=torch.long,
            )
        micro_batches = list(micro_batches_iter)

        recomputed_logprobs, ref_logprobs = None, None

        # Recompute logprobs
        recomputed_logprobs = torch.cat(
            [self.forward_batch(batch) for batch in micro_batches]
        ).cpu()

        if self.enable_dynamic_batch_size:
            assert len(indices) == recomputed_logprobs.size(0), (
                f"Dynamic batch size indices length {len(indices)} does not equal "
                f"output length {recomputed_logprobs.size(0)}"
            )
            recomputed_logprobs = recomputed_logprobs[revert_indices]

        # Ref logprobs
        if compute_ref_logprobs:
            assert self.ref_policy_state_dict is not None, (
                "Reference policy state dict is None but compute_ref_logprobs is True"
            )
            with cpu_weight_swap(
                self.model,
                self.ref_policy_state_dict,
                self.offload_model_buffer,
            ):
                ref_logprobs = torch.cat(
                    [self.forward_batch(batch) for batch in micro_batches]
                ).cpu()

                if self.enable_dynamic_batch_size:
                    assert len(indices) == ref_logprobs.size(0), (
                        f"Dynamic batch size indices length {len(indices)} does not equal "
                        f"output length {ref_logprobs.size(0)}"
                    )
                    ref_logprobs = ref_logprobs[revert_indices]

        return recomputed_logprobs, ref_logprobs

    def run_inference(
        self,
        input_channel: Channel,
        output_channel: Channel,
        compute_ref_logprobs: bool,
        do_offload=False,
    ):
        """
        Compute prev/ref logprobs using the actor Model's forward.

        Args:
            input_channel: The input channel to read from.
            output_channel: The output channel to send results to.
            compute_ref_logprobs: Whether to compute reference logprobs.
            do_offload: Whether offload weights after inference is done
        """
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        inference_split = self.cfg.actor.get("inference_split", None)
        if inference_split is None:
            if not self.is_pipeline:
                inference_split = 1
            else:
                inference_split = self.cfg.algorithm.n_minibatches
        assert self.total_batch_size_per_dp % inference_split == 0, (
            f"FSDPActor: total_batch_size_per_dp[{self.total_batch_size_per_dp}] should be divisible by inference_split[{inference_split}]"
        )

        min_result_len = 1
        max_result_len = (
            self.cfg.data.rollout_batch_size // self._world_size // inference_split
        )
        if not self.is_pipeline:
            min_result_len = max_result_len
            coll_rollout_results = []
        total_result_len = 0
        total_result_len_per_dp = self.cfg.data.rollout_batch_size // self._world_size
        cliped_results, unfinished_result = [], None
        while total_result_len < total_result_len_per_dp:
            batch, rollout_result, result_len, cliped_results, unfinished_result = (
                self.get_dynamic_batch_as_much(
                    input_channel,
                    min(min_result_len, total_result_len_per_dp - total_result_len),
                    min(max_result_len, total_result_len_per_dp - total_result_len),
                    cliped_results,
                    unfinished_result,
                )
            )
            total_result_len += result_len
            self.log_debug(
                f"[dynamic inference rank-{self._rank}] inference result_len={result_len}, total_result_len={total_result_len}/{total_result_len_per_dp}"
            )
            self._load_weight_and_optimizer()
            self.model.eval()

            with self.worker_timer():
                with torch.no_grad():
                    recomputed_logprobs, ref_logprobs = self.inference_step(
                        batch, rollout_result.num_sequence, compute_ref_logprobs
                    )

                rollout_result.recomputed_logprobs = recomputed_logprobs

                # Ref logprobs
                if compute_ref_logprobs:
                    rollout_result.ref_logprobs = ref_logprobs

            if self.is_pipeline:
                # for pipeline mode, send after inference to reduce latency.
                # should do split to ensure actor won't get too much batches.
                split_results = RolloutResult.split_results(rollout_result, result_len)
                for split_result in split_results:
                    output_channel.put(split_result, async_op=True)
            else:
                coll_rollout_results.append(rollout_result)

        if not self.is_pipeline:
            # for coll mode, merge results to reduce send time.
            rollout_result = RolloutResult.merge_result_list(coll_rollout_results)
            split_results = RolloutResult.split_results(
                rollout_result,
                min(total_result_len, self.cfg.algorithm.n_minibatches),
            )
            for split_result in split_results:
                output_channel.put(split_result)
        assert total_result_len == total_result_len_per_dp, (
            f"Expected {total_result_len_per_dp} sequences from channel, but got {total_result_len}"
        )

    def training_step(
        self, batch: dict[str, torch.Tensor] | BatchResizingIterator
    ) -> tuple[dict[str, torch.Tensor], float, list[float]]:
        if isinstance(batch, dict):
            global_batch_size = batch["input_ids"].shape[0]
            assert global_batch_size % self.micro_batch_size == 0, (
                f"global batch size {global_batch_size} can not divide micro_batch_size {self.micro_batch_size}"
            )
            micro_batches_iter, micro_batch_cnt, _ = self._split_to_micro_batch(
                batch,
                self.enable_dynamic_batch_size,
                max_tokens_per_mbs=self.max_tokens_per_mbs,
                split_num=global_batch_size // self.micro_batch_size,
            )
            self.gradient_accumulation = micro_batch_cnt
        else:
            global_batch_size = self.total_batch_size_per_dp // self.n_mini_batches
            micro_batch_cnt = global_batch_size // self.micro_batch_size
            self.gradient_accumulation = micro_batch_cnt

            def iterator_wrapper():
                for _ in range(micro_batch_cnt):
                    yield next(batch)

            micro_batches_iter = iterator_wrapper()
        self.optimizer.zero_grad()
        mbs_metrics_list = {}
        for idx, m_batch in enumerate(micro_batches_iter):
            backward_ctx = self.before_micro_batch(
                self.model,
                is_last_micro_batch=(idx + 1) == micro_batch_cnt,
            )
            for k, v in m_batch.items():
                m_batch[k] = (
                    v.to(Worker.torch_device_type) if isinstance(v, torch.Tensor) else v
                )

            # batch for forward
            logprobs, entropy = self.forward_batch(m_batch, True)

            # batch for backward
            # Prefer recomputed_logprobs (from actor inference), fallback to rollout_logprobs
            old_logprobs = m_batch.get("recomputed_logprobs")
            if old_logprobs is None:
                old_logprobs = m_batch["rollout_logprobs"]
            advantages = m_batch["advantages"]
            ref_logprobs = None
            if "ref_logprobs" in m_batch:
                ref_logprobs = m_batch["ref_logprobs"]

            loss_mask = m_batch["response_mask"][:, -self.response_len :]

            clip_ratio = self.cfg.algorithm.ratio_clip_eps
            clip_ratio_low = self.cfg.algorithm.get("clip_ratio_low", None)
            clip_ratio_high = self.cfg.algorithm.get("clip_ratio_high", None)
            clip_ratio_low = (
                clip_ratio_low if clip_ratio_low is not None else clip_ratio
            )
            clip_ratio_high = (
                clip_ratio_high if clip_ratio_high is not None else clip_ratio
            )
            clip_ratio_c = self.cfg.algorithm.get("clip_ratio_c", 3.0)

            if self.cfg.algorithm.get("importance_sampling_fix", False):
                if (
                    "rollout_logprobs" not in m_batch
                    or "recomputed_logprobs" not in m_batch
                ):
                    raise ValueError(
                        "importance_sampling_fix requires both rollout_logprobs and recomputed_logprobs"
                    )
                rollout_logprobs = m_batch["rollout_logprobs"]
                recomputed_logprobs = m_batch["recomputed_logprobs"]
                advantages = advantages * torch.clamp(
                    (recomputed_logprobs - rollout_logprobs).exp(),
                    max=self.cfg.algorithm.importance_sampling_clip,
                )

            loss, mbs_metrics_data = policy_loss(
                task_type=self.task_type,
                loss_type=self.cfg.algorithm.loss_type,
                loss_agg_func=self.loss_agg_func,
                logprobs=logprobs,
                old_logprobs=old_logprobs,
                advantages=advantages,
                clip_ratio_c=clip_ratio_c,
                clip_ratio_low=clip_ratio_low,
                clip_ratio_high=clip_ratio_high,
                loss_mask=loss_mask,
                clip_log_ratio_min=self.cfg.algorithm.get("clip_log_ratio_min", None),
                clip_log_ratio_max=self.cfg.algorithm.get("clip_log_ratio_max", None),
                fast_path_zero_loss_mask=True,
            )

            entropy_loss = torch.tensor(
                0.0, device=Worker.torch_platform.current_device()
            )
            if self.calculate_entropy:
                entropy_loss = self.loss_agg_func(entropy, mask=loss_mask)
                if self.calculate_entropy_loss:
                    loss = loss - self.cfg.algorithm.entropy_bonus * entropy_loss

            kl_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
            if self.kl_beta > 0 and ref_logprobs is not None:
                kld = kl_penalty(logprobs, ref_logprobs, self.kl_penalty_type)
                kl_loss = self.loss_agg_func(kld, loss_mask)
                loss = loss + kl_loss * self.kl_beta

            # add to log
            # scale loss for gradient accumulation and backprop
            final_loss_metric = loss.detach()
            loss = loss / self.gradient_accumulation
            with backward_ctx:
                self.grad_scaler.scale(loss).backward()

            mbs_metrics_data.update(
                {
                    "actor/final_loss": final_loss_metric,
                    "actor/entropy_loss": entropy_loss.detach(),
                    "actor/kl_loss": kl_loss.detach(),
                }
            )

            append_to_dict(mbs_metrics_list, mbs_metrics_data)

        grad_norm, lr_list = self.optimizer_step()

        if self.lr_sched_sync_with_optim:
            self.lr_scheduler.step()

        # display the degree of mismatch between training and rollout
        rollout_train_kl = compute_rollout_train_kl(m_batch, loss_mask)

        # aggregate metrics across micro-batches
        mean_metric_dict = {
            key: torch.mean(torch.stack(value))
            for key, value in mbs_metrics_list.items()
        }
        if rollout_train_kl is not None:
            mean_metric_dict["actor/rollout_train_kl"] = rollout_train_kl

        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )

        mean_metric_dict["actor/grad_norm"] = float(grad_norm)
        mean_metric_dict["actor/lr"] = lr_list[0]
        return mean_metric_dict

    def run_training_pipeline(self, input_channel: Channel) -> tuple[dict, list]:
        self.model.train()
        train_batch_iterator = BatchResizingIterator(
            cfg=self.cfg,
            get_batch_fn=partial(self.get_batch, input_channel),
            micro_batch_size=self.micro_batch_size,
            total_batch_size=self.total_batch_size_per_dp,
            num_global_batches=self.n_mini_batches,
            forward_only=False,
        )
        train_batch_iterator.register_get_batch_handler(
            self.compute_advantages_and_returns
        )

        if self.cfg.algorithm.normalize_advantages:

            def normalize_advantages(batch: dict[str, torch.Tensor]):
                mask = batch["response_mask"][:, -self.response_len :]
                batch["advantages"] = masked_normalization(batch["advantages"], mask)
                return batch

            train_batch_iterator.register_global_batch_handler(normalize_advantages)

        self._load_weight_and_optimizer()
        training_metrics_list = []
        with self.worker_timer("run_training"):
            for _ in range(self.n_mini_batches):
                mean_metric_dict = self.training_step(batch=train_batch_iterator)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        batch = train_batch_iterator.get_all_batches()
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    def _dp_load_balance(self, batch: dict[str, torch.Tensor]):
        batch_size = batch["input_ids"].shape[0]
        assert batch_size == self.total_batch_size_per_dp, (
            f"DP Load balance is only available when a single batch contains all data, e.g., in collocated mode. But got {batch_size=} and {self.total_batch_size_per_dp=}."
        )
        batch = RolloutDataBalance.from_rollout_batches(
            rollout_batches=batch,
            dp_world_size=torch.distributed.get_world_size(),
            dp_rank=torch.distributed.get_rank(),
            dp_group=torch.distributed.group.WORLD,
            partitioning_tool=get_seqlen_balanced_partitions,
        )
        return batch

    def run_training(
        self, input_channel: Channel, do_offload=False
    ) -> tuple[dict, list]:
        # Get all batches for this DP
        assert not do_offload, (
            "do_offload argument of run_inference/run_training is not supported in FSDP for now"
        )

        if self.is_pipeline:
            return self.run_training_pipeline(input_channel)

        batches = []
        recv_batch_size = 0
        while recv_batch_size < self.total_batch_size_per_dp:
            batch, rollout_result = self.get_batch(input_channel)
            batches.append(batch)
            recv_batch_size += rollout_result.num_sequence
        assert recv_batch_size == self.total_batch_size_per_dp, (
            f"Expected {self.total_batch_size_per_dp} sequences from channel, but got {recv_batch_size}"
        )
        global_batch = RolloutResult.merge_batches(batches)

        assert (
            "recomputed_logprobs" in global_batch or "rollout_logprobs" in global_batch
        )

        # Compute advantages and returns
        global_batch = self.compute_advantages_and_returns(global_batch)

        if self.enable_dp_load_balance:
            global_batch = self._dp_load_balance(global_batch)

        if self.cfg.algorithm.normalize_advantages:
            mask = global_batch["response_mask"][:, -self.response_len :]
            global_batch["advantages"] = masked_normalization(
                global_batch["advantages"], mask
            )

        # Must be called after batch is retrieved, which is when rollout has stopped
        # Otherwise, loading model might cause OOM
        self._load_weight_and_optimizer()

        mini_batches = get_iterator_k_split(
            global_batch,
            num_splits=self.cfg.algorithm.n_minibatches,
            shuffle=self.cfg.algorithm.get("shuffle_rollout", True),
            shuffle_seed=self.cfg.actor.seed,
        )

        self.model.train()
        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        )

        training_metrics_list = []
        # Global batch iterations
        with self.worker_timer():
            for mini_batch in mini_batches:
                mean_metric_dict = self.training_step(batch=mini_batch)
                training_metrics_list.append(mean_metric_dict)
            if not self.lr_sched_sync_with_optim:
                self.lr_scheduler.step()

        # Rollout metrics
        rollout_metrics, _, _ = compute_math_rollout_metrics(
            global_batch, self.cfg.data.max_prompt_length, self.response_len
        )

        return rollout_metrics, training_metrics_list

    # Advantages and returns
    def compute_advantages_and_returns(self, batch: dict[str, torch.Tensor]):
        """Compute the advantages and returns.

        Args:
            batch (Dict[str, torch.Tensor]): The rollout batch.
        """
        with self.worker_timer():
            if batch.get("advantages", None) is None:
                mask = batch["response_mask"][:, -self.response_len :]
                logprob = batch.get("recomputed_logprobs")
                if logprob is None:
                    logprob = batch.get("rollout_logprobs")
                logprob = logprob.to(Worker.torch_device_type)

                advantages, _ = calculate_adv_and_returns(
                    task_type=self.task_type,
                    adv_type=self.cfg.algorithm.adv_type,
                    rewards=batch["rewards"].to(Worker.torch_device_type),
                    loss_mask=mask.to(Worker.torch_device_type),
                    group_size=self.cfg.algorithm.group_size,
                    kl_beta=self.reinpp_kl_beta,
                    kl_penalty_type=self.kl_penalty_type,
                    logprob=logprob,
                    ref_logprob=batch["ref_logprobs"].to(Worker.torch_device_type)
                    if "ref_logprobs" in batch
                    else None,
                    use_reinpp_baseline=self.cfg.algorithm.get(
                        "use_reinpp_baseline", False
                    ),
                )
                batch["advantages"] = advantages
        return batch


class EmbodiedFSDPActor(FSDPModelManager, Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)
        super().__init__(cfg.actor, self._world_size, self._rank)
        self.cfg = cfg
        self._env_group_name = cfg.env.group_name
        self._rollout_group_name = cfg.rollout.group_name
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        # stage_num: default to 2, use for pipeline rollout process
        self.stage_num = cfg.rollout.pipeline_stage_num
        self.enable_offload = self.cfg.actor.get("enable_offload", False)
        self.entropy_op_type = self.cfg.algorithm.get("entropy_op_type", "torch")
        reference_kl_enabled = bool(
            self.cfg.algorithm.get("reference_kl_enabled", False)
        )
        configured_kl_beta = float(self.cfg.algorithm.get("kl_beta", 0.0))
        if reference_kl_enabled and configured_kl_beta <= 0:
            raise ValueError("reference_kl_enabled requires a positive kl_beta")
        self.kl_beta = configured_kl_beta if reference_kl_enabled else 0.0
        self.kl_penalty_type = self.cfg.algorithm.get("kl_penalty_type")
        if self.kl_beta > 0:
            if self.cfg.algorithm.logprob_type != "chunk_level":
                raise ValueError(
                    "embodied reference KL currently requires chunk_level logprobs"
                )
            if self.kl_penalty_type not in {
                "kl",
                "k1",
                "abs",
                "mse",
                "k2",
                "low_var_kl",
                "k3",
            }:
                raise ValueError(
                    "positive embodied kl_beta requires a supported kl_penalty_type"
                )
        self.ref_policy_state_dict = None
        self.offload_model_buffer = {}

        self.enable_sft_co_train = cfg.actor.get("enable_sft_co_train", False)
        self.version = 0
        self._training_checkpoint_restored = False
        self._initial_state_dict_load_receipt: dict[str, Any] | None = None
        self._fresh_model_state_key_count: int | None = None
        if self.enable_sft_co_train:
            self._build_sft_data_loader()

        # create weight syncer
        weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer")
        self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)

        assert (
            self.cfg.actor.global_batch_size
            % (self.cfg.actor.micro_batch_size * self._world_size)
            == 0
        ), "global_batch_size is not divisible by micro_batch_size * world_size"

        self.gradient_accumulation = (
            self.cfg.actor.global_batch_size
            // self.cfg.actor.micro_batch_size
            // self._world_size
        )
        self.update_epoch = self.cfg.algorithm.get("update_epoch", 1)
        configured_target_kl = self.cfg.algorithm.get("target_kl", None)
        if configured_target_kl is not None:
            if (
                isinstance(configured_target_kl, bool)
                or not np.isfinite(configured_target_kl)
                or configured_target_kl <= 0
            ):
                raise ValueError("algorithm.target_kl must be a positive finite float")
            configured_target_kl = float(configured_target_kl)
        self.target_kl = configured_target_kl

        denoise_step_scope = self.cfg.algorithm.get("denoise_step_scope", None)
        if denoise_step_scope is not None:
            if denoise_step_scope != "global_batch":
                raise ValueError(
                    "algorithm.denoise_step_scope must be global_batch when set"
                )
            model_type = SupportedModel(self.cfg.actor.model.model_type)
            if (
                model_type not in {SupportedModel.GR00T_N2, SupportedModel.COSMOS3}
                or self.cfg.algorithm.get("k_ratio_mode", None) != "onestep_denoise_log"
            ):
                raise ValueError(
                    "global_batch denoise-step scope requires GR00T_N2 or Cosmos3 "
                    "with k_ratio_mode=onestep_denoise_log"
                )
            if model_type == SupportedModel.COSMOS3 and self.update_epoch != 1:
                raise ValueError(
                    "Cosmos3 global_batch denoise-step scope requires update_epoch=1"
                )
            if self.cfg.algorithm.get("recompute_logprobs", False) and (
                model_type != SupportedModel.COSMOS3
                or self.cfg.algorithm.get("loss_type") != "decoupled_actor"
                or not self.cfg.algorithm.get("use_behavior_importance", True)
            ):
                raise ValueError(
                    "global_batch recompute_logprobs requires Cosmos3 "
                    "decoupled_actor with behavior importance"
                )
            denoise_step_sampling = self.cfg.algorithm.get(
                "denoise_step_sampling", "random"
            )
            if denoise_step_sampling not in {"random", "stratified"}:
                raise ValueError(
                    "algorithm.denoise_step_sampling must be random or stratified"
                )
            denoise_step_order = _validated_denoise_step_order(
                self.cfg.algorithm.get("denoise_step_order", None),
                _configured_stochastic_denoise_step_count(self.cfg.actor.model),
            )
            if denoise_step_order is not None and denoise_step_sampling != "stratified":
                raise ValueError(
                    "algorithm.denoise_step_order requires stratified sampling"
                )
        elif (
            self.cfg.algorithm.get("denoise_step_sampling", None) is not None
            or self.cfg.algorithm.get("denoise_step_order", None) is not None
        ):
            raise ValueError(
                "algorithm denoise-step scheduling requires global_batch scope"
            )

        optimizer_step_scope = self.cfg.algorithm.get(
            "optimizer_step_scope", "global_batch"
        )
        if optimizer_step_scope not in {"global_batch", "outer_step"}:
            raise ValueError(
                "algorithm.optimizer_step_scope must be global_batch or outer_step"
            )
        if optimizer_step_scope == "outer_step":
            if (
                denoise_step_scope != "global_batch"
                or denoise_step_sampling != "stratified"
            ):
                raise ValueError(
                    "outer_step optimizer scope requires stratified global-batch "
                    "denoise steps"
                )
            if self.update_epoch != 1:
                raise ValueError("outer_step optimizer scope requires update_epoch=1")
            if self.target_kl is not None:
                raise ValueError(
                    "outer_step optimizer scope does not support target_kl"
                )
            if self.cfg.algorithm.get("denoise_step_actor_lr_scales") is not None:
                raise ValueError(
                    "outer_step optimizer scope does not support per-denoise-step LR scales"
                )

        self._sync_weight_comm_options = self.weight_syncer.comm_options

        self._actor_world_size = self._world_size
        rollout_world_size = self._component_placement.get_world_size("rollout")
        broadcast_group_size = OmegaConf.select(
            weight_syncer_cfg, "broadcast_group_size", default=None
        )
        if broadcast_group_size is None:
            self._weight_sync_actor_src_rank = 0
            self._rollout_all_ranks = list(range(rollout_world_size))
        else:
            if self._actor_world_size != rollout_world_size:
                raise ValueError(
                    "partitioned weight broadcast requires equal actor and rollout "
                    "world sizes"
                )
            self._weight_sync_actor_src_rank, self._rollout_all_ranks = (
                resolve_broadcast_group(
                    self._rank,
                    rollout_world_size,
                    broadcast_group_size,
                )
            )
        self._is_weight_sender = self._rank == self._weight_sync_actor_src_rank
        preupdate_cfg = self.cfg.runner.get("preupdate_diagnostic", {})
        initial_sync_cfg = self.cfg.runner.get(
            "initial_sync_fingerprint_gate", {}
        )
        eval_sync_cfg = self.cfg.runner.get("eval_sync_fingerprint_gate", {})
        eval_sync_interval = eval_sync_cfg.get("interval", -1)
        if bool(eval_sync_cfg.get("enabled", False)) and (
            type(eval_sync_interval) is not int or eval_sync_interval <= 0
        ):
            raise ValueError(
                "runner.eval_sync_fingerprint_gate.interval must be positive"
            )
        self._eval_sync_fingerprint_interval = int(eval_sync_interval)
        self._eval_sync_fingerprint_enabled = bool(
            eval_sync_cfg.get("enabled", False)
        )
        self._preupdate_sync_fingerprint_enabled = bool(
            preupdate_cfg.get("enabled", False)
            or initial_sync_cfg.get("enabled", False)
            or self._eval_sync_fingerprint_enabled
        )
        self._preupdate_sync_fingerprint_step = (
            None
            if preupdate_cfg.get("enabled", False)
            else (
                int(initial_sync_cfg.get("step", 0))
                if initial_sync_cfg.get("enabled", False)
                else -1
            )
        )
        self._last_preupdate_sync_fingerprint: dict[str, Any] | None = None
        self._preupdate_capsule_batch: dict[str, Any] | None = None
        self._configure_node_refill()

    def _configure_node_refill(self) -> None:
        queue_cfg = self.cfg.runner.get("init_state_dataset_queue", {})
        group_diagnostic_cfg = self.cfg.runner.get("group_diagnostic", {})
        task2_smoke_cfg = self.cfg.runner.get("task2_disposable_smoke", {})
        task2_smoke_enabled = bool(task2_smoke_cfg.get("enabled", False))
        self._init_state_dataset_queue_enabled = bool(queue_cfg.get("enabled", False))
        self._queue_refill_enabled = bool(
            self._init_state_dataset_queue_enabled
            and self.cfg.algorithm.get("adv_type") == "grpo"
            and not task2_smoke_enabled
        )
        if task2_smoke_enabled and (
            not self._init_state_dataset_queue_enabled
            or self.cfg.algorithm.get("adv_type") != "grpo"
            or str(self.cfg.env.train.get("env_type", ""))
            != "cosmos3_edge_imagined_task2"
            or int(self.cfg.env.train.get("rollout_epoch", -1)) != 1
            or int(self.cfg.env.train.get("total_num_envs", -1)) != 64
            or int(self.cfg.algorithm.get("group_size", -1)) != 8
            or get_retained_trajectory_batch_size(self.cfg) != 64
            or int(self.cfg.actor.get("global_batch_size", -1)) != 320
            or int(self.cfg.actor.get("micro_batch_size", -1)) != 8
        ):
            raise ValueError("Task2 disposable smoke actor geometry differs")
        self._group_diagnostic_enabled = bool(
            group_diagnostic_cfg.get("enabled", False)
            or self._queue_refill_enabled
        )
        self._group_diagnostic_success_source = str(
            group_diagnostic_cfg.get("success_source", "terminations")
        )
        if self._group_diagnostic_success_source not in {
            "terminations",
            "positive_rewards",
            "terminal_reward_equals_5",
        }:
            raise ValueError("unsupported group diagnostic success source")
        legacy_refill_enabled = bool(
            self.cfg.algorithm.get("refill_filtered_rollouts", False)
        )
        if legacy_refill_enabled and self._queue_refill_enabled:
            raise ValueError(
                "the init-state dataset queue and legacy filtered refill are exclusive"
            )
        self._refill_enabled = legacy_refill_enabled or self._queue_refill_enabled
        self._refill_prioritize_new_tasks = bool(
            self.cfg.algorithm.get("refill_prioritize_new_tasks", False)
        )
        self._refill_configured_task_ids = tuple(
            self.cfg.algorithm.get("refill_priority_task_ids", [])
        )
        if self._queue_refill_enabled and any(
            (
                self._refill_prioritize_new_tasks,
                bool(self.cfg.algorithm.get("refill_balance_tasks", False)),
                bool(self.cfg.algorithm.get("refill_shrink_env_groups", False)),
                bool(self._refill_configured_task_ids),
            )
        ):
            raise ValueError(
                "the init-state dataset queue cannot use task-priority refill"
            )
        if self._refill_prioritize_new_tasks:
            if not self._refill_enabled:
                raise ValueError("new-task refill priority requires node refill")
            if not self._group_diagnostic_enabled:
                raise ValueError("new-task refill priority requires group diagnostics")
            if not self._refill_configured_task_ids:
                raise ValueError("refill priority task IDs must not be empty")
            if any(
                type(task_id) is not int or task_id < 0
                for task_id in self._refill_configured_task_ids
            ):
                raise ValueError(
                    "refill priority task IDs must be non-negative integers"
                )
            if len(set(self._refill_configured_task_ids)) != len(
                self._refill_configured_task_ids
            ):
                raise ValueError("refill priority task IDs must be unique")
        self._node_refill_pool: NodeGroupRefillPool | None = None
        if not self._refill_enabled:
            if self._group_diagnostic_enabled:
                raise ValueError("group diagnostics require node refill")
            return
        if not self.cfg.algorithm.get("filter_rewards", False):
            raise ValueError("refill_filtered_rollouts requires filter_rewards")

        actor_world_size = self._component_placement.get_world_size("actor")
        num_nodes = int(self.cfg.cluster.num_nodes)
        group_size = int(self.cfg.algorithm.group_size)
        retained_trajectories = get_retained_trajectory_batch_size(self.cfg)
        if self._queue_refill_enabled:
            if retained_trajectories % actor_world_size:
                raise ValueError(
                    "queue retained trajectories must divide across actor ranks"
                )
            rank_target_trajectories = retained_trajectories // actor_world_size
            if (
                retained_trajectories % group_size
                or rank_target_trajectories % group_size
            ):
                raise ValueError(
                    "queue actor batches must contain complete reward groups"
                )
            self._refill_node_actor_ranks = tuple(range(actor_world_size))
            self._refill_node_leader_rank = 0
            self._refill_scope_rank = 0
            self._refill_node_target_groups = retained_trajectories // group_size
            self._refill_rank_target_groups = rank_target_trajectories // group_size
            if self._rank == self._refill_node_leader_rank:
                self._node_refill_pool = NodeGroupRefillPool(
                    group_size=group_size,
                    target_groups=self._refill_node_target_groups,
                    discard_suffix_after_completion=True,
                )
            self._reset_node_refill_state()
            return

        if num_nodes <= 0 or actor_world_size % num_nodes:
            raise ValueError("actor ranks must be evenly divisible across nodes")
        actor_ranks_per_node = actor_world_size // num_nodes
        expected_node_rank = self._rank // actor_ranks_per_node
        if expected_node_rank != self._cluster_node_rank:
            raise ValueError(
                "node refill requires contiguous actor ranks in node-rank order"
            )

        if retained_trajectories % num_nodes:
            raise ValueError(
                "retained trajectory batch must be divisible by node count"
            )
        node_target_trajectories = retained_trajectories // num_nodes
        if node_target_trajectories % actor_ranks_per_node:
            raise ValueError("node actor batch must be divisible by local actor ranks")
        rank_target_trajectories = node_target_trajectories // actor_ranks_per_node
        if node_target_trajectories % group_size:
            raise ValueError("node actor batch must contain complete groups")
        if rank_target_trajectories % group_size:
            raise ValueError("rank actor batch must contain complete groups")

        first_rank = self._cluster_node_rank * actor_ranks_per_node
        self._refill_node_actor_ranks = tuple(
            range(first_rank, first_rank + actor_ranks_per_node)
        )
        self._refill_node_leader_rank = self._refill_node_actor_ranks[0]
        self._refill_scope_rank = int(self._cluster_node_rank)
        self._refill_node_target_groups = node_target_trajectories // group_size
        self._refill_rank_target_groups = rank_target_trajectories // group_size
        if self._rank == self._refill_node_leader_rank:
            self._node_refill_pool = NodeGroupRefillPool(
                group_size=group_size,
                target_groups=self._refill_node_target_groups,
            )
        self._reset_node_refill_state()

    def _reset_node_refill_state(self) -> None:
        if not getattr(self, "_refill_enabled", False):
            return
        self._refill_attempt = 0
        self._refill_node_complete = False
        self._refill_last_status: dict[str, Any] | None = None
        self.rollout_batch = None
        if self._node_refill_pool is not None:
            self._node_refill_pool.reset()

    def _initialize_node_refill_communication(self) -> None:
        if not getattr(self, "_refill_enabled", False):
            return

        leader_rank = self._refill_node_leader_rank
        if self._rank != leader_rank:
            token = ("node_refill_warmup", self._refill_scope_rank, self._rank)
            self.send(token, self._group_name, leader_rank)
            acknowledgement = self.recv(self._group_name, leader_rank)
            expected = ("node_refill_ready", self._refill_scope_rank, self._rank)
            if acknowledgement != expected:
                raise RuntimeError(
                    "node refill communication warmup returned an invalid acknowledgement"
                )
            return

        for source_rank in self._refill_node_actor_ranks[1:]:
            token = self.recv(self._group_name, source_rank)
            expected = ("node_refill_warmup", self._refill_scope_rank, source_rank)
            if token != expected:
                raise RuntimeError(
                    "node refill communication warmup received an invalid token"
                )
            acknowledgement = (
                "node_refill_ready",
                self._refill_scope_rank,
                source_rank,
            )
            self.send(acknowledgement, self._group_name, source_rank)

        self.log_info(
            "Initialized node refill communication for actor ranks "
            f"{self._refill_node_actor_ranks}."
        )

    def _accept_node_refill_contributions(
        self,
        contributions: dict[int, tuple[Any, ...] | None],
    ) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
        if self._rank != self._refill_node_leader_rank:
            raise RuntimeError("only the node leader may accumulate refill groups")
        if self._node_refill_pool is None:
            raise RuntimeError("node refill pool is not configured")
        if tuple(sorted(contributions)) != self._refill_node_actor_ranks:
            raise ValueError(
                "node refill requires one contribution per local actor rank"
            )

        pool_contributions = {}
        rank_priority_task_ids = {}
        for source_rank in self._refill_node_actor_ranks:
            payload = contributions[source_rank]
            if payload is None:
                continue
            if self._group_diagnostic_enabled:
                expected_size = 4 if self._refill_prioritize_new_tasks else 3
                if len(payload) != expected_size:
                    raise ValueError(
                        "group diagnostic refill requires diagnostic payloads"
                    )
                batch, selection, diagnostics = payload[:3]
            else:
                if len(payload) != 2:
                    raise ValueError(
                        "diagnostic payload received while diagnostics are disabled"
                    )
                batch, selection = payload
                diagnostics = None
            priority_task_ids = (
                tuple(payload[-1]) if self._refill_prioritize_new_tasks else ()
            )
            rank_priority_task_ids[source_rank] = priority_task_ids
            pool_contributions[source_rank] = (batch, selection, diagnostics)

        if not pool_contributions:
            raise ValueError("node refill requires at least one active contribution")
        priority_values = set(rank_priority_task_ids.values())
        if len(priority_values) != 1:
            raise ValueError("node actor ranks disagree on priority task IDs")
        priority_task_ids = priority_values.pop()
        priority_task_ids = self._normalize_refill_priority_task_ids(priority_task_ids)
        if self._refill_attempt == 0 and priority_task_ids:
            raise ValueError("first refill attempt must not prioritize task IDs")

        self._refill_attempt += 1
        self._node_refill_pool.add_attempt(
            pool_contributions,
            priority_task_ids=priority_task_ids,
        )

        status = self._node_refill_pool.status()
        status.update(
            {
                "node_rank": self._refill_scope_rank,
                "attempt": self._refill_attempt,
                "target_groups": self._refill_node_target_groups,
                "node_complete": self._node_refill_pool.complete,
                "priority_task_ids": list(priority_task_ids),
            }
        )
        shards = None
        if self._node_refill_pool.complete:
            shards = self._node_refill_pool.split(
                num_shards=len(self._refill_node_actor_ranks)
            )
            if self._group_diagnostic_enabled:
                status["rank_summaries"] = self._summarize_refill_shards(shards)
            self._refill_node_complete = True
        self._refill_last_status = status
        return status, shards

    def _normalize_refill_priority_task_ids(
        self, priority_task_ids: tuple[int, ...]
    ) -> tuple[int, ...]:
        if any(
            type(task_id) is not int or task_id < 0 for task_id in priority_task_ids
        ):
            raise ValueError("priority task IDs must be non-negative integers")
        if len(set(priority_task_ids)) != len(priority_task_ids):
            raise ValueError("priority task IDs must be unique")
        if not self._refill_prioritize_new_tasks:
            if priority_task_ids:
                raise ValueError("priority task IDs require new-task refill priority")
            return ()
        configured = self._refill_configured_task_ids
        requested = set(priority_task_ids)
        if not requested.issubset(configured):
            raise ValueError("priority task IDs are outside the configured task set")
        return priority_task_ids

    def _summarize_refill_shards(self, shards: list[dict[str, Any]]) -> dict[str, Any]:
        if len(shards) != len(self._refill_node_actor_ranks):
            raise ValueError("refill shard count does not match local actor ranks")

        summaries = {}
        node_sources = set()
        group_size = int(self.cfg.algorithm.group_size)
        expected_trajectories = self._refill_rank_target_groups * group_size
        for rank, shard in zip(self._refill_node_actor_ranks, shards):
            selection = classify_reward_groups(
                shard,
                group_size=group_size,
                lower=float(self.cfg.algorithm.rewards_lower_bound),
                upper=float(self.cfg.algorithm.rewards_upper_bound),
            )
            diagnostics = diagnose_reward_groups(
                shard,
                selection,
                group_size=group_size,
                success_source=self._group_diagnostic_success_source,
            )
            if diagnostics.success_counts.numel() != self._refill_rank_target_groups:
                raise ValueError("refill rank shard has the wrong group count")
            if not bool(selection.eligible.all().item()):
                raise ValueError("refill rank shard contains a filtered group")
            sources = [source for group in diagnostics.source_ids for source in group]
            if len(sources) != expected_trajectories:
                raise ValueError("refill rank shard has the wrong trajectory count")
            duplicate = node_sources.intersection(sources)
            if duplicate:
                raise ValueError(
                    f"duplicate trajectory source across rank shards: {min(duplicate)}"
                )
            node_sources.update(sources)
            summaries[str(rank)] = {
                "groups": self._refill_rank_target_groups,
                "trajectories": expected_trajectories,
                "unique_trajectories": len(set(sources)),
                "source_ids": [list(source) for source in sources],
            }

        expected_node_trajectories = self._refill_node_target_groups * group_size
        if len(node_sources) != expected_node_trajectories:
            raise ValueError("node refill shards do not contain enough unique data")
        return summaries

    def _extract_group_diagnostic_metadata(self, batch: dict[str, Any]) -> None:
        if not (
            self._group_diagnostic_enabled
            or self._init_state_dataset_queue_enabled
        ):
            return
        forward_inputs = batch.get("forward_inputs")
        if not isinstance(forward_inputs, dict):
            raise ValueError("group diagnostics require rollout forward inputs")
        names = (
            "task_id",
            "reset_state_id",
            "rollout_attempt",
            "env_worker_rank",
            "pipeline_stage",
            "rollout_epoch",
            "env_lane",
        )
        keys = {name: f"__grpo_{name}" for name in names}
        missing = [key for key in keys.values() if key not in forward_inputs]
        if missing:
            raise ValueError(f"group diagnostic rollout metadata is missing: {missing}")
        batch["group_diagnostics"] = {
            name: forward_inputs.pop(key) for name, key in keys.items()
        }

    @staticmethod
    def _selection_to_cpu(selection: RewardGroupSelection) -> RewardGroupSelection:
        return RewardGroupSelection(
            means=selection.means.detach().cpu(),
            eligible=selection.eligible.detach().cpu(),
            rejected_low=selection.rejected_low.detach().cpu(),
            rejected_high=selection.rejected_high.detach().cpu(),
        )

    def _exchange_node_refill_payload(
        self,
        batch: dict[str, Any] | None,
        selection: RewardGroupSelection | None,
        diagnostics: RewardGroupDiagnostics | None = None,
        priority_task_ids: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        priority_task_ids = self._normalize_refill_priority_task_ids(
            tuple(priority_task_ids)
        )
        payload = None
        if batch is not None:
            if selection is None:
                raise ValueError("active node refill contribution requires selection")
            payload = (
                clone_nested_to_cpu(batch),
                self._selection_to_cpu(selection),
            )
            if diagnostics is not None:
                payload = (*payload, diagnostics)
            if self._refill_prioritize_new_tasks:
                payload = (*payload, priority_task_ids)
        elif selection is not None or diagnostics is not None:
            raise ValueError("inactive node refill contribution must be empty")
        leader_rank = self._refill_node_leader_rank
        if self._rank != leader_rank:
            self.send(payload, self._group_name, leader_rank)
            status = self.recv(self._group_name, leader_rank)
            if status["node_complete"]:
                self.rollout_batch = self.recv(self._group_name, leader_rank)
                self._refill_node_complete = True
            self._refill_attempt = int(status["attempt"])
            self._refill_last_status = status
            return status

        contributions = {self._rank: payload}
        for source_rank in self._refill_node_actor_ranks[1:]:
            contributions[source_rank] = self.recv(self._group_name, source_rank)
        status, shards = self._accept_node_refill_contributions(contributions)
        for target_rank in self._refill_node_actor_ranks[1:]:
            self.send(status, self._group_name, target_rank)
        if shards is not None:
            self.rollout_batch = shards[0]
            for target_rank, shard in zip(
                self._refill_node_actor_ranks[1:], shards[1:]
            ):
                self.send(shard, self._group_name, target_rank)
        return status

    def init_worker(self) -> None:
        """
        Initialize the actor worker. build the model and use corresponding training backend,
        if needed, offload model parameters and optimizer states to CPU.
        """
        if self.cfg.algorithm.get("deterministic_training_rng", False):
            seed_everything(int(self.cfg.actor.seed))
        self.setup_model_and_optimizer()

        if self.kl_beta > 0 and self.cfg.runner.get("resume_dir") is None:
            self._capture_reference_policy()

        if self.enable_offload:
            self.offload_param_and_grad()
            self.offload_optimizer()

        self._initialize_node_refill_communication()

    def _capture_reference_policy(self) -> None:
        self.ref_policy_state_dict = retrieve_model_state_dict_in_cpu(self.model)
        self.offload_model_buffer = {}

    def paired_checkpoint_probe(self) -> dict[str, Any]:
        """Fingerprint every rank-local model/AdamW/RNG value around DCP restore."""
        rng = get_rng_state()
        was_offloaded = self.is_weight_offloaded
        if was_offloaded:
            self.load_param_and_grad(self.device)
        try:
            model = _rank_local_full_model_state_fingerprint(self.model)
        finally:
            if was_offloaded:
                self.offload_param_and_grad()
        optimizer = fingerprint_local_optimizer_state(self.optimizer)
        return {
            "rank": int(self._rank), "model": model, "optimizer": optimizer["state"],
            "optimizer_groups": optimizer["param_groups"],
            "optimizer_owned_parameters": optimizer["owned_parameter_indices"],
            "optimizer_empty_parameters": optimizer["empty_parameter_indices"],
            "scheduler": fingerprint_value(self.lr_scheduler.state_dict()),
            "rng": {name: fingerprint_value(value) for name, value in rng.items()},
        }

    def restore_paired_optimizer_steps(self, completed_steps: int) -> dict[str, int]:
        """Restore the driver counter only after matching saved AdamW/scheduler state."""
        if not self.cfg.runner.get("task2_paired", {}).get("enabled", False):
            raise RuntimeError("Optimizer counter restore requires a paired Task2 run")
        if not getattr(self, "_training_checkpoint_restored", False):
            raise RuntimeError("Optimizer counter restore requires a full checkpoint load")
        if (
            type(completed_steps) is not int
            or completed_steps < 0
            or completed_steps % 3 != 0
        ):
            raise ValueError("Completed optimizer steps must end a three-update Task2 round")
        # Task2 advances AdamW three times, but its LR scheduler once per round.
        if self.lr_scheduler.last_epoch != completed_steps // 3:
            raise RuntimeError("Restored scheduler step differs from admitted Task2 round")
        _task2_adamw_state_step(self.optimizer, completed_steps)
        self.optimizer_steps = completed_steps
        return {"rank": int(self._rank), "optimizer_steps": self.optimizer_steps}

    def load_checkpoint(
        self,
        load_path: str,
        resume_state_receipt: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        gate_cfg = self.cfg.runner.get("resume_state_gate", {})
        gate_enabled = bool(gate_cfg.get("enabled", False))
        gate_profile = str(gate_cfg.get("profile", "spatial_global100"))
        if gate_enabled:
            if not isinstance(resume_state_receipt, dict):
                raise RuntimeError(
                    "resume-state gate requires a driver source receipt"
                )
            if self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
                raise RuntimeError("resume-state gate forbids optimizer reset")
        elif resume_state_receipt is not None:
            raise RuntimeError("resume-state receipt provided while gate is disabled")

        super().load_checkpoint(load_path)
        self._training_checkpoint_restored = True
        restored_rng_state = get_rng_state() if gate_enabled else None
        self._reset_actor_optimizer_state_after_resume()
        self._apply_resume_actor_lr_override()
        self._apply_resume_critic_lr_override()
        report = None
        if gate_enabled:
            if gate_profile == "task2_fd10000_step0":
                report = self._task2_step0_resume_state_report(
                    load_path,
                    resume_state_receipt,
                    rng_state=restored_rng_state,
                )
            elif gate_profile == "spatial_global100":
                report = self._verify_restored_training_state(
                    load_path,
                    resume_state_receipt,
                    rng_state=restored_rng_state,
                )
            else:
                raise RuntimeError(
                    f"unsupported actor resume-state profile: {gate_profile}"
                )
        if self.kl_beta > 0:
            self._capture_reference_policy()
        return report

    def _task2_step0_resume_state_report(
        self,
        load_path: str,
        source_receipt: dict[str, Any],
        *,
        rng_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Report exact live state after the admitted Task2 step0 restore."""

        if (
            source_receipt.get("kind")
            != "task2_fd10000_step0_resume_source_receipt"
            or source_receipt.get("profile") != "task2_fd10000_step0"
            or source_receipt.get("schema_version") != 1
        ):
            raise RuntimeError("Task2 actor resume source receipt differs")
        expected_dcp = source_receipt.get("actor_dcp")
        if not isinstance(expected_dcp, dict):
            raise RuntimeError("Task2 actor resume DCP receipt is missing")
        local_receipt = inspect_actor_dcp(
            load_path,
            expected_shards=8,
            load_source_values=False,
            selected_keys=expected_dcp["selected_keys"],
        )
        assert_same_dcp_inventory(expected_dcp, local_receipt)

        expected_state_keys = {"step", "exp_avg", "exp_avg_sq"}
        optimizer_parameters = []
        for group in self.optimizer.param_groups:
            optimizer_parameters.extend(group.get("params", []))
        if not optimizer_parameters or len(
            {id(parameter) for parameter in optimizer_parameters}
        ) != len(optimizer_parameters):
            raise RuntimeError("Task2 restored optimizer parameter inventory differs")

        parameter_ids = {id(parameter) for parameter in optimizer_parameters}
        parameter_to_fqns = _get_param_to_fqns(self.model)

        def canonical_fqns(parameter: torch.Tensor) -> tuple[str, ...]:
            fqns = parameter_to_fqns.get(parameter)
            if not isinstance(fqns, (list, tuple)) or not fqns or any(
                not isinstance(fqn, str) for fqn in fqns
            ):
                raise RuntimeError(
                    "Task2 restored optimizer parameter has no canonical FQN"
                )
            canonical = tuple(
                sorted({_canonical_optimizer_fqn(fqn) for fqn in fqns})
            )
            if len(canonical) != len(fqns):
                raise RuntimeError(
                    "Task2 restored optimizer parameter FQN inventory differs"
                )
            return canonical

        optimizer_parameter_fqns = {
            parameter: canonical_fqns(parameter)
            for parameter in optimizer_parameters
        }
        flat_parameter_fqns = sorted(
            fqn
            for fqns in optimizer_parameter_fqns.values()
            for fqn in fqns
        )
        if len(set(flat_parameter_fqns)) != len(flat_parameter_fqns):
            raise RuntimeError(
                "Task2 restored optimizer canonical FQN inventory differs"
            )

        state_parameter_ids = {id(parameter) for parameter in self.optimizer.state}
        unexpected_state_fqns = []
        unmapped_state_entries = 0
        for parameter in self.optimizer.state:
            if id(parameter) in parameter_ids:
                continue
            fqns = parameter_to_fqns.get(parameter)
            if isinstance(fqns, (list, tuple)) and fqns and all(
                isinstance(fqn, str) for fqn in fqns
            ):
                unexpected_state_fqns.extend(
                    _canonical_optimizer_fqn(fqn) for fqn in fqns
                )
            else:
                unmapped_state_entries += 1

        nonempty_parameter_fqns = []
        state_fqns = []
        missing_empty_parameter_fqns = []
        missing_nonempty_parameter_fqns = []
        for parameter in optimizer_parameters:
            local_parameter = (
                parameter.to_local() if isinstance(parameter, DTensor) else parameter
            )
            if not isinstance(local_parameter, torch.Tensor):
                raise RuntimeError(
                    "Task2 restored optimizer parameter is not a local tensor"
                )
            fqns = optimizer_parameter_fqns[parameter]
            has_state = id(parameter) in state_parameter_ids
            if local_parameter.numel() > 0:
                nonempty_parameter_fqns.extend(fqns)
                if not has_state:
                    missing_nonempty_parameter_fqns.extend(fqns)
            elif not has_state:
                missing_empty_parameter_fqns.extend(fqns)
            if has_state:
                state_fqns.extend(fqns)

        coverage_diagnostic = {
            "optimizer_parameter_entries": len(optimizer_parameters),
            "optimizer_parameter_fqn_entries": len(flat_parameter_fqns),
            "optimizer_parameter_fqns": flat_parameter_fqns,
            "optimizer_state_entries": len(self.optimizer.state),
            "optimizer_state_fqn_entries": len(state_fqns),
            "optimizer_state_fqns": sorted(state_fqns),
            "local_nonempty_parameter_entries": len(nonempty_parameter_fqns),
            "local_nonempty_parameter_fqns": sorted(
                nonempty_parameter_fqns
            ),
            "missing_empty_parameter_fqns": sorted(
                missing_empty_parameter_fqns
            ),
            "missing_nonempty_parameter_fqns": sorted(
                missing_nonempty_parameter_fqns
            ),
            "unexpected_state_fqns": sorted(unexpected_state_fqns),
            "unmapped_state_entries": unmapped_state_entries,
        }
        diagnostic_json = json.dumps(
            coverage_diagnostic,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        if unexpected_state_fqns or unmapped_state_entries:
            raise RuntimeError(
                "Task2 restored optimizer state has unknown parameters; "
                f"optimizer_coverage_diagnostic={diagnostic_json}"
            )
        if missing_nonempty_parameter_fqns:
            raise RuntimeError(
                "Task2 restored optimizer state misses local nonempty parameters; "
                f"optimizer_coverage_diagnostic={diagnostic_json}"
            )

        state_steps = set()
        moment_nonzero_count = 0
        moment_abs_max = 0.0
        for parameter in optimizer_parameters:
            state = self.optimizer.state.get(parameter)
            if state is None and id(parameter) not in state_parameter_ids:
                continue
            if not isinstance(state, dict) or set(state) != expected_state_keys:
                raise RuntimeError(
                    "Task2 restored AdamW state schema differs; "
                    f"optimizer_coverage_diagnostic={diagnostic_json}"
                )
            step = state["step"]
            if isinstance(step, DTensor):
                step = step.to_local()
            if isinstance(step, torch.Tensor):
                if step.numel() != 1:
                    raise RuntimeError("Task2 restored AdamW step is not scalar")
                step_value = float(step.detach().cpu().item())
            elif type(step) in {int, float}:
                step_value = float(step)
            else:
                raise RuntimeError("Task2 restored AdamW step type differs")
            state_steps.add(step_value)
            for key in ("exp_avg", "exp_avg_sq"):
                moment = state[key]
                if isinstance(moment, DTensor):
                    moment = moment.to_local()
                if not isinstance(moment, torch.Tensor):
                    raise RuntimeError("Task2 restored AdamW moment is not a tensor")
                local_moment = moment.detach()
                moment_nonzero_count += int(
                    torch.count_nonzero(local_moment).cpu().item()
                )
                if local_moment.numel() > 0:
                    moment_abs_max = max(
                        moment_abs_max,
                        float(local_moment.abs().max().cpu().item()),
                    )

        if not isinstance(rng_state, dict) or set(rng_state) != {
            "cpu",
            "cuda",
            "numpy",
            "random",
        }:
            raise RuntimeError("Task2 restored rank-local RNG state is incomplete")
        rng_fingerprints = {
            name: fingerprint_value(value) for name, value in rng_state.items()
        }

        restore_weight_offload = self.is_weight_offloaded
        if restore_weight_offload:
            self.load_param_and_grad(self.device)
        try:
            startup_fingerprint = _rank_local_full_model_state_fingerprint(
                self.model
            )
        finally:
            if restore_weight_offload:
                self.offload_param_and_grad()
        return {
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "cluster_node_rank": int(self._cluster_node_rank),
            "node_local_rank": int(os.environ["NODE_LOCAL_RANK"]),
            "mesh_shape": list(self._device_mesh.mesh.shape),
            "mesh_names": list(self._device_mesh.mesh_dim_names),
            "version": int(self.version),
            "optimizer_steps": int(self.optimizer_steps),
            "optimizer_group_count": len(self.optimizer.param_groups),
            "optimizer_group_lrs": [
                float(group["lr"]) for group in self.optimizer.param_groups
            ],
            "model_state_key_count": startup_fingerprint["state_count"],
            "policy_startup_fingerprint": startup_fingerprint,
            "optimizer_parameter_entries": len(optimizer_parameters),
            "optimizer_parameter_fqns": flat_parameter_fqns,
            "optimizer_state_entries": len(self.optimizer.state),
            "optimizer_state_fqns": sorted(state_fqns),
            "optimizer_local_nonempty_parameter_entries": len(
                nonempty_parameter_fqns
            ),
            "optimizer_local_nonempty_parameter_fqns": sorted(
                nonempty_parameter_fqns
            ),
            "optimizer_missing_empty_parameter_fqns": sorted(
                missing_empty_parameter_fqns
            ),
            "optimizer_missing_nonempty_parameter_fqns": sorted(
                missing_nonempty_parameter_fqns
            ),
            "optimizer_unexpected_state_fqns": sorted(unexpected_state_fqns),
            "optimizer_unmapped_state_entries": unmapped_state_entries,
            "optimizer_coverage_diagnostic": coverage_diagnostic,
            "optimizer_state_keys": sorted(expected_state_keys),
            "optimizer_state_steps": sorted(state_steps),
            "optimizer_moment_nonzero_count": moment_nonzero_count,
            "optimizer_moment_abs_max": moment_abs_max,
            "scheduler": {
                "last_epoch": int(self.lr_scheduler.last_epoch),
                "step_count": int(self.lr_scheduler._step_count),
                "base_lrs": [float(value) for value in self.lr_scheduler.base_lrs],
                "last_lrs": [float(value) for value in self.lr_scheduler._last_lr],
            },
            "training_checkpoint_restored": bool(
                self._training_checkpoint_restored
            ),
            "rng_restore": bool(self._training_checkpoint_restored),
            "rng_fingerprints": rng_fingerprints,
            "source_actor_dcp_metadata_sha256": expected_dcp["metadata_sha256"],
            "source_actor_dcp_inventory_sha256": expected_dcp[
                "size_inventory_sha256"
            ],
        }

    def _verify_restored_training_state(
        self,
        load_path: str,
        source_receipt: dict[str, Any],
        *,
        rng_state: dict[str, Any],
    ) -> dict[str, Any]:
        """Compare the live post-restore state before any training or evaluation."""

        local_receipt = inspect_actor_dcp(
            load_path,
            expected_shards=int(source_receipt["shard_count"]),
            load_source_values=False,
            selected_keys=source_receipt["selected_keys"],
        )
        assert_same_dcp_inventory(source_receipt, local_receipt)

        options = StateDictOptions(full_state_dict=False, cpu_offload=False)
        model_state, optimizer_state = get_state_dict(
            model=self.model,
            optimizers=self.optimizer,
            options=options,
        )
        gather_device = next(self.model.parameters()).device
        components = verify_runtime_components(
            source_receipt,
            model_state=model_state,
            optimizer_state=optimizer_state,
            scheduler_state=self.lr_scheduler.state_dict(),
            rng_state=rng_state,
            gather_device=gather_device,
            rank=int(self._rank),
        )
        torch.distributed.barrier()
        return {
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "cluster_node_rank": int(self._cluster_node_rank),
            "node_local_rank": int(os.environ["NODE_LOCAL_RANK"]),
            "mesh_shape": list(self._device_mesh.mesh.shape),
            "mesh_names": list(self._device_mesh.mesh_dim_names),
            "metadata_sha256": local_receipt["metadata_sha256"],
            "size_inventory_sha256": local_receipt["size_inventory_sha256"],
            "optimizer_reset": False,
            "components": components,
        }

    def _reset_actor_optimizer_state_after_resume(self) -> None:
        if not self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
            return
        if len(self.optimizer.param_groups) != 2:
            raise RuntimeError(
                "actor optimizer reset requires exactly actor and critic groups"
            )
        reset_optimizer_group_state(self.optimizer, 0)
        self._logger.info(
            "Reset actor optimizer state after resume; preserved critic state and scheduler"
        )

    def _apply_resume_actor_lr_override(self) -> None:
        override = self.cfg.runner.get("resume_actor_lr_override")
        if override is None:
            return
        actor_lr = float(override)
        if not np.isfinite(actor_lr) or actor_lr <= 0:
            raise ValueError("resume_actor_lr_override must be positive and finite")
        if not self.optimizer.param_groups:
            raise RuntimeError("resume actor LR override requires an optimizer group")
        if not hasattr(self.lr_scheduler, "base_lrs"):
            raise RuntimeError("resume actor LR override requires scheduler base_lrs")
        if len(self.lr_scheduler.base_lrs) != len(self.optimizer.param_groups):
            raise RuntimeError(
                "resume actor LR override found inconsistent optimizer and "
                "scheduler groups"
            )

        self.optimizer.param_groups[0]["lr"] = actor_lr
        self.lr_scheduler.base_lrs[0] = actor_lr
        if hasattr(self.lr_scheduler, "_last_lr"):
            self.lr_scheduler._last_lr[0] = actor_lr

    def _apply_resume_critic_lr_override(self) -> None:
        override = self.cfg.runner.get("resume_critic_lr_override")
        if override is None:
            return
        critic_lr = float(override)
        if not np.isfinite(critic_lr) or critic_lr <= 0:
            raise ValueError("resume_critic_lr_override must be positive and finite")
        if len(self.optimizer.param_groups) != 2:
            raise RuntimeError(
                "resume critic LR override requires exactly actor and critic groups"
            )
        if not hasattr(self.lr_scheduler, "base_lrs"):
            raise RuntimeError("resume critic LR override requires scheduler base_lrs")
        if len(self.lr_scheduler.base_lrs) != len(self.optimizer.param_groups):
            raise RuntimeError(
                "resume critic LR override found inconsistent optimizer and "
                "scheduler groups"
            )
        if hasattr(self.lr_scheduler, "_last_lr") and len(
            self.lr_scheduler._last_lr
        ) != 2:
            raise RuntimeError(
                "resume critic LR override found inconsistent scheduler last LRs"
            )

        self.optimizer.param_groups[1]["lr"] = critic_lr
        self.lr_scheduler.base_lrs[1] = critic_lr
        if hasattr(self.lr_scheduler, "_last_lr"):
            self.lr_scheduler._last_lr[1] = critic_lr

    def model_provider_func(self) -> nn.Module:
        model = get_model(self.cfg.actor.model)
        if model is None:
            model = super().model_provider_func()

        gate_cfg = self.cfg.runner.get("fresh_initialization_gate", {})
        if gate_cfg.get("enabled", False):
            self._fresh_model_state_key_count = len(model.state_dict())
            if gate_cfg.get("loader", "torch_weights_only") == "cosmos3_dcp":
                receipt = getattr(
                    model, "_cosmos3_initialization_receipt", None
                )
                if not isinstance(receipt, dict):
                    raise RuntimeError(
                        "Cosmos3 fresh initialization lacks a DCP load receipt"
                    )
                self._initial_state_dict_load_receipt = dict(receipt)

        if self.cfg.runner.get("ckpt_path", None):
            checkpoint_value = str(self.cfg.runner.ckpt_path)
            if is_s3_checkpoint_uri(checkpoint_value):
                gate_cfg = self.cfg.runner.get("fresh_initialization_gate", {})
                if not bool(gate_cfg.get("enabled", False)):
                    raise RuntimeError(
                        "S3 weights-only initialization requires the fresh gate"
                    )
                temp_root_value = os.environ.get("N2_SPATIAL_PPO_TEMP_ROOT")
                if not temp_root_value:
                    raise RuntimeError(
                        "S3 initialization requires N2_SPATIAL_PPO_TEMP_ROOT"
                    )
                initializer_cache_root = (
                    Path(temp_root_value).resolve(strict=True) / "initializer_cache"
                )
                if not initializer_cache_root.is_dir():
                    raise RuntimeError("initializer cache root is unavailable")
                node_local_group = _create_contiguous_node_local_process_group(
                    rank=int(self._rank),
                    world_size=int(self._world_size),
                    cluster_node_rank=int(self._cluster_node_rank),
                    local_rank=int(self._node_local_rank),
                    local_world_size=int(self._node_local_world_size),
                )
                try:
                    model_dict, s3_receipt = load_s3_torch_state_dict_node_local(
                        checkpoint_value,
                        expected_sha256=str(
                            gate_cfg.get("initial_state_dict_sha256", "")
                        ),
                        expected_size_bytes=int(
                            gate_cfg.get("initial_state_dict_size", -1)
                        ),
                        expected_key_count=int(
                            gate_cfg.get("initial_state_dict_key_count", -1)
                        ),
                        expected_etag=str(
                            gate_cfg.get("initial_state_dict_etag", "")
                        ),
                        local_rank=int(self._node_local_rank),
                        local_world_size=int(self._node_local_world_size),
                        cache_scope=str(
                            gate_cfg.get("node_local_cache_scope", "")
                        ),
                        local_barrier=lambda: torch.distributed.barrier(
                            group=node_local_group
                        ),
                        map_location="cpu",
                        cache_root=initializer_cache_root,
                        wait_timeout_seconds=float(
                            gate_cfg.get("wait_timeout_seconds", 1800)
                        ),
                    )
                finally:
                    torch.distributed.destroy_process_group(node_local_group)
                load_receipt = dict(s3_receipt)
            else:
                checkpoint = Path(checkpoint_value).resolve(strict=True)
                model_dict = torch.load(
                    checkpoint, map_location="cpu", weights_only=True
                )
                if not isinstance(model_dict, dict):
                    raise RuntimeError(
                        "initial state dict payload must be a dictionary"
                    )
                load_receipt = {
                    "path": str(checkpoint),
                    "size": checkpoint.stat().st_size,
                    "key_count": len(model_dict),
                    "map_location": "cpu",
                    "weights_only": True,
                }
            model.load_state_dict(model_dict, strict=True)
            self._initial_state_dict_load_receipt = {
                **load_receipt,
                "strict": True,
            }

        return model

    def fresh_initialization_report(self) -> dict[str, Any]:
        gate_cfg = self.cfg.runner.get("fresh_initialization_gate", {})
        if not bool(gate_cfg.get("enabled", False)):
            raise RuntimeError("fresh-initialization report requires an enabled gate")
        if self._initial_state_dict_load_receipt is None:
            raise RuntimeError("fresh-initialization report lacks a strict model load")

        expected_state_keys = {"step", "exp_avg", "exp_avg_sq"}
        optimizer_parameters = []
        for group in self.optimizer.param_groups:
            optimizer_parameters.extend(group.get("params", []))
        if not optimizer_parameters or any(
            parameter is None for parameter in optimizer_parameters
        ):
            raise RuntimeError(
                "fresh-initialization optimizer parameter inventory is invalid"
            )
        if len({id(parameter) for parameter in optimizer_parameters}) != len(
            optimizer_parameters
        ):
            raise RuntimeError(
                "fresh-initialization optimizer contains duplicate parameters"
            )
        if len(self.optimizer.state) != len(optimizer_parameters):
            raise RuntimeError(
                "fresh-initialization optimizer state does not cover every parameter"
            )

        state_steps = set()
        moment_nonzero_count = 0
        moment_abs_max = 0.0
        for parameter in optimizer_parameters:
            if parameter not in self.optimizer.state:
                raise RuntimeError(
                    "fresh-initialization optimizer parameter lacks warmup state"
                )
            state = self.optimizer.state[parameter]
            if set(state) != expected_state_keys:
                raise RuntimeError(
                    "fresh-initialization AdamW state keys are invalid"
                )

            step = state["step"]
            if isinstance(step, DTensor):
                step = step.to_local()
            if isinstance(step, torch.Tensor):
                if step.numel() != 1:
                    raise RuntimeError(
                        "fresh-initialization AdamW step must be scalar"
                    )
                step_value = float(step.detach().cpu().item())
            elif type(step) in {int, float}:
                step_value = float(step)
            else:
                raise RuntimeError(
                    "fresh-initialization AdamW step has an invalid type"
                )
            state_steps.add(step_value)

            for key in ("exp_avg", "exp_avg_sq"):
                moment = state[key]
                if isinstance(moment, DTensor):
                    moment = moment.to_local()
                if not isinstance(moment, torch.Tensor):
                    raise RuntimeError(
                        "fresh-initialization AdamW moment is not a tensor"
                    )
                local_moment = moment.detach()
                moment_nonzero_count += int(
                    torch.count_nonzero(local_moment).cpu().item()
                )
                if local_moment.numel() > 0:
                    moment_abs_max = max(
                        moment_abs_max,
                        float(local_moment.abs().max().cpu().item()),
                    )

        if state_steps != {0.0}:
            raise RuntimeError(
                "fresh-initialization AdamW materialization steps must all equal zero"
            )
        if moment_nonzero_count != 0 or moment_abs_max != 0.0:
            raise RuntimeError(
                "fresh-initialization AdamW warmup moments must all be zero"
            )
        restore_weight_offload = self.is_weight_offloaded
        if restore_weight_offload:
            self.load_param_and_grad(self.device)
        try:
            startup_fingerprint = _rank_local_full_model_state_fingerprint(
                self.model
            )
        finally:
            if restore_weight_offload:
                self.offload_param_and_grad()
        return {
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "cluster_node_rank": int(self._cluster_node_rank),
            "node_local_rank": int(os.environ["NODE_LOCAL_RANK"]),
            "mesh_shape": list(self._device_mesh.mesh.shape),
            "mesh_names": list(self._device_mesh.mesh_dim_names),
            "version": int(self.version),
            "optimizer_steps": int(self.optimizer_steps),
            "optimizer_group_count": len(self.optimizer.param_groups),
            "optimizer_group_lrs": [
                float(group["lr"]) for group in self.optimizer.param_groups
            ],
            "model_state_key_count": getattr(
                self, "_fresh_model_state_key_count", None
            ),
            "policy_startup_fingerprint": startup_fingerprint,
            "optimizer_parameter_entries": len(optimizer_parameters),
            "optimizer_state_entries": len(self.optimizer.state),
            "optimizer_state_keys": sorted(expected_state_keys),
            "optimizer_state_steps": sorted(state_steps),
            "optimizer_moment_nonzero_count": moment_nonzero_count,
            "optimizer_moment_abs_max": moment_abs_max,
            "scheduler": {
                "last_epoch": int(self.lr_scheduler.last_epoch),
                "step_count": int(self.lr_scheduler._step_count),
                "base_lrs": [float(value) for value in self.lr_scheduler.base_lrs],
                "last_lrs": [float(value) for value in self.lr_scheduler._last_lr],
            },
            "training_checkpoint_restored": bool(
                self._training_checkpoint_restored
            ),
            "rng_restore": bool(self._training_checkpoint_restored),
            "initial_state_dict": dict(self._initial_state_dict_load_receipt),
        }

    def get_rollout_state_dict(self) -> dict:
        return self.get_model_state_dict(cpu_offload=False, full_state_dict=False)

    def _cache_preupdate_sync_fingerprint(self, state_dict: dict) -> None:
        if not self._preupdate_sync_fingerprint_enabled:
            return
        fingerprint_step = getattr(
            self, "_preupdate_sync_fingerprint_step", None
        )
        live_eval_sync_active = bool(
            getattr(self, "_eval_sync_fingerprint_enabled", False)
            and int(self.version) > 0
            and int(self.version)
            % int(getattr(self, "_eval_sync_fingerprint_interval", -1))
            == 0
        )
        if (
            fingerprint_step is not None
            and int(self.version) != fingerprint_step
            and not live_eval_sync_active
        ):
            return
        transport_dtype = torch_dtype_from_precision(
            self.cfg.rollout.model.precision
        )
        model_type = SupportedModel(self.cfg.actor.model.model_type)
        if model_type == SupportedModel.COSMOS3:
            fingerprint = fingerprint_cosmos3_sync_state(
                state_dict,
                self.param_names_need_sync,
                transport_dtype=transport_dtype,
            )
        elif model_type == SupportedModel.GR00T_N2:
            fingerprint = fingerprint_named_state(
                state_dict,
                N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
                transport_dtype=transport_dtype,
            )
            fingerprint.update(fingerprint_vae_scale(self.model))
            fingerprint.update(fingerprint_n2_execution_config(self.model))
            fingerprint["fingerprint_profile"] = (
                N2_PREUPDATE_FINGERPRINT_PROFILE
            )
        else:
            raise RuntimeError(
                f"unsupported preupdate fingerprint model: {model_type.value}"
            )
        fingerprint["policy_version"] = int(self.version)
        self._last_preupdate_sync_fingerprint = fingerprint

    def get_last_preupdate_sync_fingerprint(self) -> dict[str, Any] | None:
        if self._last_preupdate_sync_fingerprint is None:
            return None
        return dict(self._last_preupdate_sync_fingerprint)

    @staticmethod
    def _preupdate_stats_payload(stats, **metadata) -> dict[str, Any]:
        return {
            "count": stats.count,
            "logratio_sum": stats.logratio_sum,
            "logratio_abs_sum": stats.logratio_abs_sum,
            "logratio_abs_max": stats.logratio_abs_max,
            "ratio_clip_count": stats.ratio_clip_count,
            **metadata,
        }

    def _preupdate_denoise_histogram(self, steps: torch.Tensor) -> dict[str, int]:
        if self.cfg.algorithm.get("k_ratio_mode", None) == "per_step":
            num_steps = int(self.cfg.actor.model.get("num_steps", 4))
            rl_head_config = self.cfg.actor.model.get("rl_head_config", {})
            noise_method = rl_head_config.get("noise_method", "flow_sde")
            stochastic_steps = n2_stochastic_denoise_step_count(num_steps, noise_method)
            return {str(step): int(steps.numel()) for step in range(stochastic_steps)}
        unique, counts = torch.unique(steps.detach().cpu().long(), return_counts=True)
        return {
            str(int(step)): int(count)
            for step, count in zip(unique.tolist(), counts.tolist())
        }

    @staticmethod
    def _preupdate_source_index_sha256(indices: torch.Tensor) -> str:
        canonical = indices.detach().cpu().long().sort().values.contiguous()
        return hashlib.sha256(canonical.numpy().tobytes()).hexdigest()

    @staticmethod
    def _update_preupdate_activation_deltas(
        target: dict[str, float],
        output_summaries: dict[str, torch.Tensor],
        forward_inputs: dict[str, torch.Tensor],
    ) -> None:
        self_mask = (
            forward_inputs["__preupdate_self_replay_mask"]
            .reshape(len(forward_inputs["__preupdate_self_replay_mask"]), -1)
            .any(1)
        )
        for name, actor_summary in output_summaries.items():
            actor_summary = actor_summary.detach().float().cpu()
            rollout_summary = (
                forward_inputs[f"__preupdate_rollout_{name}"].detach().float().cpu()
            )
            if actor_summary.shape != rollout_summary.shape:
                raise ValueError(f"preupdate rollout summary shape mismatch: {name}")
            key = f"actor_vs_rollout/{name}"
            delta = float((actor_summary - rollout_summary).abs().max().item())
            target[key] = max(target.get(key, 0.0), delta)

            self_key = f"__preupdate_self_{name}"
            if self_mask.any() and self_key in forward_inputs:
                self_summary = forward_inputs[self_key].detach().float().cpu()
                selected_actor = actor_summary[self_mask.cpu()]
                selected_self = self_summary[self_mask.cpu()]
                if selected_actor.shape != selected_self.shape:
                    raise ValueError(f"preupdate self summary shape mismatch: {name}")
                key = f"actor_vs_rollout_self/{name}"
                delta = float((selected_actor - selected_self).abs().max().item())
                target[key] = max(target.get(key, 0.0), delta)

    def _preupdate_diagnostic_source(self) -> dict[str, Any]:
        source = getattr(self, "_preupdate_capsule_batch", None) or self.rollout_batch
        if source is None:
            raise RuntimeError("preupdate diagnostic requires a cached rollout batch")
        required = ("prev_logprobs", "forward_inputs")
        missing = [key for key in required if key not in source]
        if missing:
            raise KeyError(f"preupdate diagnostic batch is missing: {missing}")
        batch = {
            "prev_logprobs": source["prev_logprobs"],
            "forward_inputs": source["forward_inputs"],
        }
        if source.get("loss_mask") is not None:
            batch["loss_mask"] = source["loss_mask"]
        if source.get("proximal_logprobs") is not None:
            batch["proximal_logprobs"] = source["proximal_logprobs"]
        return batch

    @torch.no_grad()
    def compute_proximal_logprobs(self) -> dict[str, Any]:
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)

        source = getattr(self, "_preupdate_capsule_batch", None) or self.rollout_batch
        if source is None:
            raise RuntimeError("proximal log-probs require a cached rollout batch")
        prev_logprobs = source.get("prev_logprobs")
        forward_inputs = source.get("forward_inputs")
        if not isinstance(prev_logprobs, torch.Tensor) or not isinstance(
            forward_inputs, dict
        ):
            raise RuntimeError(
                "proximal log-probs require prev_logprobs and forward_inputs"
            )

        t_dim, b_dim = prev_logprobs.shape[:2]
        sample_count = t_dim * b_dim
        micro_batch_size = int(self.cfg.actor.micro_batch_size)
        if sample_count % micro_batch_size:
            raise ValueError(
                "proximal log-prob samples must divide actor micro batch size"
            )
        identity = torch.arange(sample_count)
        flat = process_nested_dict_for_train(
            {
                "prev_logprobs": prev_logprobs,
                "forward_inputs": forward_inputs,
            },
            identity,
        )
        micro_batches = split_dict_to_chunk(
            flat,
            sample_count // micro_batch_size,
        )

        actor_model_mode = str(
            self.cfg.runner.preupdate_diagnostic.get("actor_model_mode", "train")
        )
        self.model.train(actor_model_mode == "train")
        proximal = []
        for micro_batch in micro_batches:
            micro_batch = put_tensor_device(micro_batch, self.device)
            with self.amp_context:
                output = self.model(
                    forward_inputs=micro_batch["forward_inputs"],
                    prev_logprobs=micro_batch["prev_logprobs"],
                    compute_logprobs=True,
                    compute_entropy=False,
                    compute_values=False,
                    use_cache=False,
                    k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                )
            proximal.append(output["logprobs"].detach().float().cpu())

        proximal_logprobs = torch.cat(proximal, dim=0).view(
            t_dim,
            b_dim,
            *proximal[0].shape[1:],
        )
        source["proximal_logprobs"] = proximal_logprobs
        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "sample_count": sample_count,
            "shape": list(proximal_logprobs.shape),
        }

    def write_preupdate_capsule(self, root: str) -> dict[str, Any]:
        if self.rollout_batch is None:
            raise RuntimeError("preupdate capsule requires a live rollout batch")
        descriptor = write_preupdate_capsule_file(
            root,
            rank=int(self._rank),
            batch=self.rollout_batch,
            full_training_batch=bool(
                self.cfg.runner.preupdate_diagnostic.get(
                    "full_training_batch", False
                )
            ),
        )
        return {"rank": int(self._rank), **descriptor}

    def load_preupdate_capsule(
        self,
        root: str,
        *,
        expected_sha256: str | dict[str, str],
    ) -> dict[str, Any]:
        if isinstance(expected_sha256, dict):
            expected_sha256 = expected_sha256[str(int(self._rank))]
        batch = load_preupdate_capsule_file(
            root,
            rank=int(self._rank),
            expected_sha256=expected_sha256,
        )
        self._preupdate_capsule_batch = batch
        steps = batch["forward_inputs"]["denoise_inds"].reshape(-1).long()
        return {
            "sha256": expected_sha256,
            "sample_count": int(steps.numel()),
            "denoise_histogram": self._preupdate_denoise_histogram(steps),
        }

    def run_preupdate_on_policy_check(self) -> dict[str, Any]:
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)

        config = self.cfg.runner.preupdate_diagnostic
        actor_model_mode = str(config.get("actor_model_mode", "train"))
        if actor_model_mode not in {"train", "eval"}:
            raise ValueError(
                f"unsupported preupdate actor model mode: {actor_model_mode}"
            )
        if actor_model_mode == "eval":
            if not bool(config.get("diagnostic_only", False)):
                raise ValueError(
                    "preupdate actor eval mode requires diagnostic_only=true"
                )
            self.model.eval()
        else:
            self.model.train()

        required_modes = tuple(str(mode) for mode in config.required_modes)
        unsupported = set(required_modes) - {"original", "mixed", "rollout_self"}
        if unsupported:
            raise ValueError(
                f"unsupported preupdate diagnostic modes: {sorted(unsupported)}"
            )
        require_boundary_summaries = config.get(
            "require_boundary_summaries", True
        )
        if not isinstance(require_boundary_summaries, bool):
            raise ValueError(
                "preupdate require_boundary_summaries must be a boolean"
            )

        source = self._preupdate_diagnostic_source()
        baseline_logprobs = str(config.get("baseline_logprobs", "rollout"))
        if baseline_logprobs not in {"rollout", "actor_proximal"}:
            raise ValueError(
                f"unsupported preupdate log-prob baseline: {baseline_logprobs}"
            )
        if (
            baseline_logprobs == "actor_proximal"
            and source.get("proximal_logprobs") is None
        ):
            raise RuntimeError("actor proximal log-probs are missing before replay")
        prev_logprobs = source["prev_logprobs"]
        if prev_logprobs.ndim < 3:
            raise ValueError("preupdate rollout batch requires chunk and batch axes")
        sample_count = prev_logprobs.shape[0] * prev_logprobs.shape[1]
        denoise_steps = source["forward_inputs"]["denoise_inds"].reshape(
            sample_count, -1
        )[:, 0]
        source_indices = torch.arange(sample_count).reshape(
            prev_logprobs.shape[0],
            prev_logprobs.shape[1],
            1,
        )
        source_with_indices = {**source, "__preupdate_source_index": source_indices}

        native_global_batch_order = None
        native_global_batch_steps = None
        if (
            "original" in required_modes
            and self.cfg.algorithm.get("denoise_step_scope", None) == "global_batch"
        ):
            global_batch_size = int(self.cfg.actor.global_batch_size)
            if global_batch_size % int(self._world_size):
                raise ValueError(
                    "preupdate global batch size must be divisible by the actor "
                    "world size"
                )
            batch_size_per_rank = global_batch_size // int(self._world_size)
            if sample_count % batch_size_per_rank:
                raise ValueError(
                    "preupdate sample count must be divisible by the per-rank "
                    "global batch"
                )
            selected_steps = self._global_batch_denoise_steps(
                sample_count // batch_size_per_rank
            )
            if any(step is None for step in selected_steps):
                raise RuntimeError(
                    "preupdate global-batch replay requires selected denoise steps"
                )
            generator = torch.Generator().manual_seed(
                int(self.cfg.actor.seed) + int(self._rank)
            )
            native_global_batch_order = torch.randperm(
                sample_count, generator=generator
            )
            native_global_batch_steps = torch.repeat_interleave(
                torch.tensor([int(step) for step in selected_steps], dtype=torch.long),
                batch_size_per_rank,
            )

        modes: dict[str, dict[str, Any]] = {}
        modes_without_valid_chunks: list[str] = []
        for mode in required_modes:
            if mode == "rollout_self":
                continue
            native_global_batch_replay = (
                mode == "original" and native_global_batch_order is not None
            )
            if native_global_batch_replay:
                order = native_global_batch_order
                ordered_steps = native_global_batch_steps
            else:
                order = build_replay_permutation(
                    denoise_steps,
                    micro_batch_size=int(self.cfg.actor.micro_batch_size),
                    mode=mode,
                    seed=int(config.get("permutation_seed", 0)) + int(self._rank),
                )
                ordered_steps = denoise_steps[order]
            replay_batch = process_nested_dict_for_train(source_with_indices, order)
            split_count = sample_count // int(self.cfg.actor.micro_batch_size)
            micro_batches = split_dict_to_chunk(replay_batch, split_count)
            mode_stats = []
            behavior_stats = []
            activation_deltas: dict[str, float] = {}
            for micro_batch_index, micro_batch in enumerate(micro_batches):
                loss_mask = micro_batch.get("loss_mask")
                has_valid_chunks = loss_mask is None or loss_mask.bool().any().item()
                micro_batch = put_tensor_device(micro_batch, self.device)
                replay_kwargs = {}
                if native_global_batch_replay:
                    start = micro_batch_index * int(self.cfg.actor.micro_batch_size)
                    micro_batch_steps = ordered_steps[
                        start : start + int(self.cfg.actor.micro_batch_size)
                    ]
                    unique_steps = torch.unique(micro_batch_steps)
                    if unique_steps.numel() != 1:
                        raise RuntimeError(
                            "preupdate native global batch must share one denoise step"
                        )
                    replay_kwargs["selected_denoise_step"] = int(unique_steps.item())
                with torch.no_grad(), self.amp_context:
                    output = self.model(
                        forward_inputs=micro_batch["forward_inputs"],
                        prev_logprobs=micro_batch["prev_logprobs"],
                        compute_logprobs=True,
                        compute_entropy=False,
                        compute_values=False,
                        use_cache=False,
                        k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                        **replay_kwargs,
                    )
                # Every FSDP shard must enter the forward collectives even when
                # this rank's padding-only microbatch contributes no statistics.
                if not has_valid_chunks:
                    continue
                output_prev_logprobs = output["prev_logprobs"].float()
                proximal_logprobs = micro_batch.get("proximal_logprobs")
                replay_baseline = (
                    proximal_logprobs.float()
                    if baseline_logprobs == "actor_proximal"
                    else output_prev_logprobs
                )
                mode_stats.append(
                    compute_preupdate_stats(
                        output["logprobs"].float(),
                        replay_baseline,
                        micro_batch.get("loss_mask"),
                        float(self.cfg.algorithm.clip_ratio_low),
                        float(self.cfg.algorithm.clip_ratio_high),
                        k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                    )
                )
                if proximal_logprobs is not None:
                    behavior_stats.append(
                        compute_preupdate_stats(
                            proximal_logprobs.float(),
                            output_prev_logprobs,
                            micro_batch.get("loss_mask"),
                            float(self.cfg.algorithm.clip_ratio_low),
                            float(self.cfg.algorithm.clip_ratio_high),
                            k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                        )
                    )
                output_summaries = output.get("preupdate_summaries")
                if not isinstance(output_summaries, dict) or not output_summaries:
                    if require_boundary_summaries:
                        raise ValueError(
                            "preupdate actor replay requires boundary summaries"
                        )
                else:
                    self._update_preupdate_activation_deltas(
                        activation_deltas,
                        output_summaries,
                        micro_batch["forward_inputs"],
                    )

            if not mode_stats:
                modes_without_valid_chunks.append(mode)
                continue

            ordered_sources = order.long()
            modes[mode] = self._preupdate_stats_payload(
                merge_preupdate_stats(mode_stats),
                denoise_histogram=self._preupdate_denoise_histogram(ordered_steps),
                source_index_sha256=self._preupdate_source_index_sha256(
                    ordered_sources
                ),
                activation_abs_max=activation_deltas,
            )
            if behavior_stats:
                modes[mode]["behavior"] = self._preupdate_stats_payload(
                    merge_preupdate_stats(behavior_stats)
                )

        if modes_without_valid_chunks:
            raise ValueError(
                "preupdate replay has no valid chunks for modes: "
                f"{modes_without_valid_chunks}"
            )

        if "rollout_self" in required_modes:
            identity = torch.arange(sample_count)
            flat_batch = process_nested_dict_for_train(source_with_indices, identity)
            forward_inputs = flat_batch["forward_inputs"]
            self_mask = (
                forward_inputs["__preupdate_self_replay_mask"]
                .reshape(sample_count, -1)
                .any(1)
            )
            if not self_mask.any():
                modes["rollout_self"] = self._preupdate_stats_payload(
                    PreupdateStats(
                        count=0,
                        logratio_sum=0.0,
                        logratio_abs_sum=0.0,
                        logratio_abs_max=0.0,
                        ratio_clip_count=0,
                    ),
                    denoise_histogram={},
                    source_index_sha256=self._preupdate_source_index_sha256(
                        torch.empty(0, dtype=torch.long)
                    ),
                    activation_abs_max={},
                )
                return {
                    "rank": int(self._rank),
                    "policy_version": int(self.version),
                    "actor_model_training": bool(self.model.training),
                    "baseline_logprobs": baseline_logprobs,
                    "modes": modes,
                }
            self_denoise_steps = forward_inputs.get("__preupdate_self_denoise_steps")
            selected_steps = (
                self_denoise_steps.reshape(sample_count, -1)[:, 0][self_mask]
                if isinstance(self_denoise_steps, torch.Tensor)
                else denoise_steps[self_mask]
            )
            selected_sources = flat_batch["__preupdate_source_index"][self_mask, 0]
            self_stats = compute_preupdate_stats(
                forward_inputs["__preupdate_self_logprobs"][self_mask].float(),
                forward_inputs["__preupdate_self_old_logprobs"][self_mask].float(),
                flat_batch.get("loss_mask")[self_mask]
                if flat_batch.get("loss_mask") is not None
                else None,
                float(self.cfg.algorithm.clip_ratio_low),
                float(self.cfg.algorithm.clip_ratio_high),
                k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
            )
            self_activation_deltas = {}
            for key, rollout_summary in forward_inputs.items():
                prefix = "__preupdate_rollout_"
                if not key.startswith(prefix):
                    continue
                name = key[len(prefix) :]
                self_key = f"__preupdate_self_{name}"
                if self_key not in forward_inputs:
                    raise KeyError(f"preupdate rollout-self summary is missing: {name}")
                selected_rollout = rollout_summary[self_mask].float()
                selected_self = forward_inputs[self_key][self_mask].float()
                if selected_rollout.shape != selected_self.shape:
                    raise ValueError(
                        f"preupdate rollout-self summary shape mismatch: {name}"
                    )
                self_activation_deltas[f"self_vs_rollout/{name}"] = float(
                    (selected_self - selected_rollout).abs().max().item()
                )
            modes["rollout_self"] = self._preupdate_stats_payload(
                self_stats,
                denoise_histogram=self._preupdate_denoise_histogram(selected_steps),
                source_index_sha256=self._preupdate_source_index_sha256(
                    selected_sources
                ),
                activation_abs_max=self_activation_deltas,
            )

        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "actor_model_training": bool(self.model.training),
            "baseline_logprobs": baseline_logprobs,
            "modes": modes,
        }

    @Worker.timer("actor/sync_model_to_rollout")
    async def sync_model_to_rollout(self) -> None:
        if self.enable_offload:
            if not self.is_optimizer_offloaded:
                self.offload_optimizer()

            if self.is_weight_offloaded:
                self.load_param_and_grad(self.device, False)

        state_dict = self.get_rollout_state_dict()
        self._cache_preupdate_sync_fingerprint(state_dict)

        async def send_func(data):
            if not self._is_weight_sender:
                return
            await self.broadcast(
                data,
                groups=[
                    (self._group_name, self._weight_sync_actor_src_rank),
                    (self._rollout_group_name, self._rollout_all_ranks),
                ],
                src=(self._group_name, self._weight_sync_actor_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def recv_func():
            return await self.recv(
                src_group_name=self._rollout_group_name,
                src_rank=0,
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        if not self.weight_syncer.sender_initialized():
            await self.weight_syncer.init_sender(
                state_dict=state_dict,
                send=send_func,
                recv=recv_func,
                param_names_need_sync=self.param_names_need_sync,
            )

        await self.weight_syncer.sync(state_dict, send_func, version=self.version)

        if self.enable_offload:
            assert not self.is_weight_offloaded, (
                "weight should be offloaded in sync_model_to_rollout"
            )
            self.offload_param_and_grad(True)

    def clear_offloaded_sync_memory(self) -> None:
        """Release allocator cache after the weight-sync call frame is gone."""
        if not self.enable_offload:
            raise RuntimeError("actor sync memory cleanup requires actor offload")
        if not self.is_weight_offloaded or not self.is_optimizer_offloaded:
            raise RuntimeError(
                "actor sync memory cleanup requires parameters, gradients, and "
                "optimizer on CPU"
            )
        clear_memory()

    def get_offload_memory_evidence(self) -> dict[str, int]:
        """Return post-sync actor memory only when all training state is on CPU."""
        if not self.enable_offload:
            raise RuntimeError("actor offload memory evidence requires actor offload")
        if not self.is_weight_offloaded or not self.is_optimizer_offloaded:
            raise RuntimeError(
                "actor offload memory evidence requires parameters, gradients, and "
                "optimizer on CPU"
            )
        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "allocated_bytes": int(self.torch_platform.memory_allocated()),
            "reserved_bytes": int(self.torch_platform.memory_reserved()),
        }

    def get_formal_smoke_update_evidence(self) -> dict[str, Any]:
        """Return one consumed PPO-update proof after actor state is offloaded."""
        evidence = self._last_formal_smoke_update_evidence
        if evidence is None or int(evidence["source_policy_version"]) + 1 != int(
            self.version
        ):
            raise RuntimeError("formal smoke actor update evidence is unavailable")
        memory = self.get_offload_memory_evidence()
        self._last_formal_smoke_update_evidence = None
        return {**evidence, **memory}

    @Worker.timer("actor/recv_traj")
    async def recv_rollout_trajectories(
        self,
        input_channel: Channel,
        priority_task_ids: tuple[int, ...] = (),
        active_env_ranks: tuple[int, ...] | None = None,
        rollout_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        """
        Receive rollout trajectories from rollout workers.

        Args:
            input_channel: The input channel to read from.
        """
        clear_memory(sync=False)

        if active_env_ranks is not None:
            if not self._refill_enabled:
                raise ValueError("selective trajectory receive requires node refill")
            env_world_size = self._component_placement.get_world_size("env")
            actor_world_size = self._component_placement.get_world_size("actor")
            active_env_ranks = tuple(active_env_ranks)
            if (
                self.stage_num != 1
                or env_world_size != actor_world_size
                or not active_env_ranks
                or tuple(sorted(set(active_env_ranks))) != active_env_ranks
                or any(rank < 0 or rank >= env_world_size for rank in active_env_ranks)
            ):
                raise ValueError(
                    "selective trajectory receive requires aligned one-stage ranks"
                )
            rank_active = self._rank in active_env_ranks
            if self._refill_node_complete:
                if rank_active:
                    raise RuntimeError("completed refill node was scheduled again")
                return self._refill_last_status
            if not rank_active:
                return self._exchange_node_refill_payload(
                    None,
                    None,
                    priority_task_ids=priority_task_ids,
                )
            split_num = 1
        else:
            send_num = self._component_placement.get_world_size("env") * self.stage_num
            recv_num = self._component_placement.get_world_size("actor")
            split_num = compute_split_num(send_num, recv_num)

        route_keys = [None] * split_num
        if self.cfg.runner.get("deterministic_actor_trajectory_routing", False):
            env_world_size = self._component_placement.get_world_size("env")
            pipeline_stage_num = int(self.cfg.rollout.pipeline_stage_num)
            logical_env_world_size = env_world_size * pipeline_stage_num
            sources = CommMapper.get_src_channel_keys(
                batch_size=int(self.cfg.env.train.total_num_envs),
                src_world_size=logical_env_world_size,
                dst_world_size=self._world_size,
                dst_rank=self._rank,
                extra="actor_trajectory",
            )
            if active_env_ranks is not None:
                if pipeline_stage_num != 1:
                    raise ValueError(
                        "selective deterministic trajectory routing requires one stage"
                    )
                sources = [
                    source for source in sources if source[0] in active_env_ranks
                ]
            if len(sources) != split_num:
                raise RuntimeError(
                    "deterministic actor trajectory source count does not match receives"
                )
            route_keys = [route_key for _, route_key in sources]

        recv_list = []
        for route_key in route_keys:
            work = (
                input_channel.get(async_op=True)
                if route_key is None
                else input_channel.get(key=route_key, async_op=True)
            )
            trajectory: Trajectory = await work.async_wait()
            recv_list.append(trajectory)

        if self._refill_enabled and self._refill_node_complete:
            return self._refill_last_status

        rollout_batch = convert_trajectories_to_batch(recv_list)
        self._extract_group_diagnostic_metadata(rollout_batch)
        rollout_batch = self._process_received_rollout_batch(
            rollout_batch,
            apply_reward_filter=not self._refill_enabled,
            rollout_epoch=rollout_epoch,
        )
        if not self._refill_enabled:
            self.rollout_batch = rollout_batch
            return None

        selection = classify_reward_groups(
            rollout_batch,
            group_size=int(self.cfg.algorithm.group_size),
            lower=float(self.cfg.algorithm.rewards_lower_bound),
            upper=float(self.cfg.algorithm.rewards_upper_bound),
        )
        diagnostics = None
        if self._group_diagnostic_enabled:
            diagnostics = diagnose_reward_groups(
                rollout_batch,
                selection,
                group_size=int(self.cfg.algorithm.group_size),
                success_source=self._group_diagnostic_success_source,
            )
        return self._exchange_node_refill_payload(
            rollout_batch,
            selection,
            diagnostics,
            priority_task_ids=priority_task_ids,
        )

    def _process_received_rollout_batch(
        self,
        rollout_batch: dict[str, torch.Tensor],
        *,
        apply_reward_filter: bool = True,
        rollout_epoch: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        original shape: [rollout_epoch x n_chunk_steps, bsz, num_action_chunks, ...]
        target shape: [n_chunk_steps, rollout_epoch x bsz, num_action_chunks, ...]
        """
        configured_rollout_epoch = int(self.cfg.env.train.rollout_epoch)
        effective_rollout_epoch = (
            configured_rollout_epoch if rollout_epoch is None else rollout_epoch
        )
        if (
            type(effective_rollout_epoch) is not int
            or not 1 <= effective_rollout_epoch <= configured_rollout_epoch
        ):
            raise ValueError(
                "training rollout epoch must be between one and the configured epoch"
            )
        rollout_batch = process_nested_dict_for_adv(
            rollout_batch, effective_rollout_epoch
        )
        if self.cfg.algorithm.get("enforce_single_policy_version", False):
            versions = rollout_batch.get("versions")
            if not isinstance(versions, torch.Tensor):
                raise RuntimeError(
                    "single-policy PPO batch requires rollout policy versions"
                )
            observed_versions = torch.unique(versions.detach().float().cpu())
            if observed_versions.numel() != 1 or float(
                observed_versions.item()
            ) != float(self.version):
                raise RuntimeError(
                    "PPO batch policy-version mismatch: "
                    f"actor={self.version}, rollout={observed_versions.tolist()}"
                )
            self.log_info(
                "PPO_POLICY_VERSION_CONTRACT "
                f"actor={self.version} unique_versions=1 "
                f"samples={versions.numel()}"
            )

        if (
            not self.cfg.env.train.auto_reset
            and not self.cfg.env.train.ignore_terminations
        ):
            dones = rollout_batch[
                "dones"
            ]  # [n_chunk_step, rollout_epoch x bsz, num_action_chunks]
            loss_mask, loss_mask_sum = compute_loss_mask(dones)

            if self.cfg.algorithm.reward_type == "chunk_level":
                loss_mask = loss_mask.any(dim=-1, keepdim=True)
                loss_mask_sum = loss_mask_sum[..., -1:]

            rollout_batch["loss_mask"] = loss_mask
            rollout_batch["loss_mask_sum"] = loss_mask_sum

        task2_smoke_enabled = bool(
            self.cfg.runner.get("task2_disposable_smoke", {}).get(
                "enabled", False
            )
        )
        if task2_smoke_enabled:
            if not apply_reward_filter or effective_rollout_epoch != 1:
                raise RuntimeError(
                    "Task2 disposable smoke cannot enter refill collection"
                )
            rollout_batch, audit = apply_task2_disposable_smoke_reward_mask(
                rollout_batch,
                group_size=int(self.cfg.algorithm.group_size),
            )
            output_root = Path(str(self.cfg.runner.logger.log_path))
            output_root.mkdir(parents=True, exist_ok=True)
            audit.update(
                {
                    "kind": "task2_fd10000_disposable_smoke_reward_mask",
                    "policy_version": int(self.version),
                    "rank": int(self._rank),
                    "schema_version": 1,
                    "status": "diagnostic_only_real_rm_preserved_masked_copy_for_backward",
                    "world_size": int(self._world_size),
                }
            )
            audit_path = output_root / (
                f"disposable_smoke_reward_mask_rank_{int(self._rank):02d}.json"
            )
            encoded = (
                json.dumps(audit, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode("utf-8")
            descriptor = os.open(
                audit_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
            )
            try:
                remaining = memoryview(encoded)
                while remaining:
                    written = os.write(descriptor, remaining)
                    if written <= 0:
                        raise OSError("short write for Task2 smoke reward audit")
                    remaining = remaining[written:]
                os.fsync(descriptor)
            except BaseException:
                os.close(descriptor)
                audit_path.unlink(missing_ok=True)
                raise
            os.close(descriptor)

        # filter data by rewards
        if apply_reward_filter and self.cfg.algorithm.get("filter_rewards", False):
            rewards = rollout_batch[
                "rewards"
            ]  # [n_chunk_step, batch, num_action_chunks]
            if rollout_batch.get("loss_mask", None) is not None:
                rewards = rewards * rollout_batch["loss_mask"]
            n_chunk_step, batch_size, num_action_chunks = rewards.shape

            group_size = self.cfg.algorithm.group_size
            assert batch_size % group_size == 0, (
                f"batch {batch_size} not divisible by group_size {group_size}"
            )
            n_prompts = batch_size // group_size

            # calculate rewards by prompt
            rewards = rewards.transpose(
                0, 1
            )  # [batch, n_chunk_step, num_action_chunks]
            rewards = rewards.reshape(rewards.shape[0], -1)  # [batch, n_step]
            reward_matrix = rewards.reshape(
                n_prompts, group_size, rewards.shape[-1]
            )  # [n_prompts, group_size, n_step]
            reward_matrix = reward_matrix.sum(dim=-1)  # [n_prompts, group_size]
            mean_reward_in_group = reward_matrix.mean(dim=1)  # [n_prompts]

            # mask
            reward_filter_mask = (
                mean_reward_in_group >= self.cfg.algorithm.rewards_lower_bound
            ) & (
                mean_reward_in_group <= self.cfg.algorithm.rewards_upper_bound
            )  # [n_prompts]

            # extend mask dimension
            reward_filter_mask = reward_filter_mask.repeat_interleave(
                group_size
            )  # [batch]
            reward_filter_mask = (
                reward_filter_mask.unsqueeze(0).expand(n_chunk_step, -1).unsqueeze(-1)
            )  # [n_chunk_step, batch, 1]

            # update loss_mask
            if rollout_batch.get("loss_mask", None) is not None:
                rollout_batch["loss_mask"] = (
                    reward_filter_mask & rollout_batch["loss_mask"]
                )
            else:
                rollout_batch["loss_mask"] = reward_filter_mask

        return rollout_batch

    @Worker.timer("actor/compute_adv")
    def compute_advantages_and_returns(self) -> dict[str, torch.Tensor]:
        """
        Compute the advantages and returns.
        """
        kwargs = {
            "task_type": self.cfg.runner.task_type,
            "adv_type": self.cfg.algorithm.adv_type,
            "rewards": self.rollout_batch["rewards"],
            "dones": self.rollout_batch["dones"],
            "values": (
                None
                if self.cfg.algorithm.get("critic_free", False)
                else self.rollout_batch.get("prev_values", None)
            ),
            "gamma": self.cfg.algorithm.get("gamma", 1),
            "chunk_reward_gamma": self.cfg.algorithm.get("chunk_reward_gamma", None),
            "gae_lambda": self.cfg.algorithm.get("gae_lambda", 1),
            "group_size": self.cfg.algorithm.get("group_size", 8),
            "reward_type": self.cfg.algorithm.reward_type,
            "loss_mask": self.rollout_batch.get("loss_mask", None),
            "loss_mask_sum": self.rollout_batch.get("loss_mask_sum", None),
            "grpo_normalize_by_std": self.cfg.algorithm.get(
                "grpo_normalize_by_std", True
            ),
        }

        scope = self.cfg.algorithm.get("advantage_normalization_scope", None)
        normalize_advantages = self.cfg.algorithm.get("normalize_advantages", True)
        advantage_metrics: dict[str, float] = {}
        if scope == "task_global":
            task_global_start_step = self.cfg.algorithm.get(
                "task_global_advantage_start_step", None
            )
            if task_global_start_step is not None:
                if (
                    isinstance(task_global_start_step, bool)
                    or not isinstance(task_global_start_step, int)
                    or task_global_start_step < 0
                ):
                    raise ValueError(
                        "task_global_advantage_start_step must be a nonnegative integer"
                    )
                task_global_active = self.version >= task_global_start_step
                advantage_metrics.update(
                    {
                        "advantage/task_global_active": float(task_global_active),
                        "advantage/task_global_start_step": task_global_start_step,
                    }
                )
                if not task_global_active:
                    scope = "global"
        if scope == "group":
            if self.cfg.algorithm.adv_type != "grpo":
                raise ValueError(
                    "group advantage normalization requires adv_type=grpo"
                )
            advantages_and_returns = calculate_adv_and_returns(**kwargs)
        elif scope is None:
            advantages_and_returns = calculate_adv_and_returns(**kwargs)
        else:
            if scope not in {"local", "global", "task_global"}:
                raise ValueError(
                    "algorithm.advantage_normalization_scope must be group, local, "
                    f"global, or task_global, got {scope!r}"
                )
            if self.cfg.algorithm.adv_type not in {"gae", "discounted_mc"}:
                raise ValueError(
                    "explicit advantage normalization scope currently requires "
                    "adv_type=gae or discounted_mc"
                )

            raw_advantages_and_returns = calculate_adv_and_returns(
                **kwargs,
                normalize_advantages=False,
            )
            raw_advantages = raw_advantages_and_returns["advantages"]
            language_cache_ids = self.rollout_batch.get("forward_inputs", {}).get(
                "language_cache_ids"
            )
            advantage_metrics.update(
                embodied_advantage_diagnostics(
                    raw_advantages,
                    kwargs["loss_mask"],
                    language_cache_ids,
                )
            )

            if not normalize_advantages:
                advantages_and_returns = raw_advantages_and_returns
            elif scope == "local":
                advantages_and_returns = calculate_adv_and_returns(
                    **kwargs,
                    normalize_advantages=True,
                )
            elif scope == "global":
                normalized, global_stats = normalize_embodied_advantages_global(
                    raw_advantages,
                    kwargs["loss_mask"],
                    normalization_weights=(
                        kwargs["loss_mask_sum"].clamp_min(1).reciprocal()
                        if kwargs["loss_mask_sum"] is not None
                        else None
                    ),
                    collective_device=self.device,
                )
                advantages_and_returns = raw_advantages_and_returns
                advantages_and_returns["advantages"] = normalized
                advantage_metrics.update(
                    {
                        f"advantage/global_{key}": value
                        for key, value in global_stats.items()
                    }
                )
            else:
                if language_cache_ids is None:
                    raise ValueError(
                        "task_global advantage normalization requires language cache IDs"
                    )
                task_global_blend = float(
                    self.cfg.algorithm.get("task_global_advantage_blend", 1.0)
                )
                if not np.isfinite(task_global_blend) or not (
                    0.0 <= task_global_blend <= 1.0
                ):
                    raise ValueError(
                        "task_global_advantage_blend must be finite and in [0, 1]"
                    )
                task_normalized, task_global_stats = (
                    normalize_embodied_advantages_task_global(
                        raw_advantages,
                        kwargs["loss_mask"],
                        language_cache_ids,
                        scale=self.cfg.algorithm.get(
                            "task_global_advantage_scale", "per_task"
                        ),
                        normalization_weights=(
                            kwargs["loss_mask_sum"].clamp_min(1).reciprocal()
                            if kwargs["loss_mask_sum"] is not None
                            else None
                        ),
                        collective_device=self.device,
                    )
                )
                normalized = task_normalized
                if task_global_blend < 1.0:
                    global_normalized, global_stats = (
                        normalize_embodied_advantages_global(
                            raw_advantages,
                            kwargs["loss_mask"],
                            normalization_weights=(
                                kwargs["loss_mask_sum"].clamp_min(1).reciprocal()
                                if kwargs["loss_mask_sum"] is not None
                                else None
                            ),
                            collective_device=self.device,
                        )
                    )
                    normalized = torch.lerp(
                        global_normalized,
                        task_normalized,
                        task_global_blend,
                    )
                    advantage_metrics.update(
                        {
                            f"advantage/global_{key}": value
                            for key, value in global_stats.items()
                        }
                    )
                advantages_and_returns = raw_advantages_and_returns
                advantages_and_returns["advantages"] = normalized
                advantage_metrics["advantage/task_global_blend"] = task_global_blend
                advantage_metrics.update(
                    {
                        f"advantage/task_global_{key}": value
                        for key, value in task_global_stats.items()
                    }
                )

        positive_advantages_only = self.cfg.algorithm.get(
            "positive_advantages_only", False
        )
        negative_advantage_scale = float(
            self.cfg.algorithm.get("negative_advantage_scale", 1.0)
        )
        successful_episodes_only = self.cfg.algorithm.get(
            "successful_episodes_only", False
        )
        if positive_advantages_only and negative_advantage_scale != 1.0:
            raise ValueError(
                "positive_advantages_only and negative_advantage_scale are "
                "mutually exclusive"
            )
        if successful_episodes_only and not positive_advantages_only:
            raise ValueError(
                "successful_episodes_only requires positive_advantages_only"
            )
        if positive_advantages_only:
            eligibility_mask = None
            if successful_episodes_only:
                eligibility_mask = successful_embodied_episode_mask(
                    self.rollout_batch["rewards"], self.rollout_batch["dones"]
                )
            positive, positive_metrics = retain_positive_embodied_advantages(
                advantages_and_returns["advantages"],
                kwargs["loss_mask"],
                eligibility_mask,
            )
            advantages_and_returns["advantages"] = positive
            advantage_metrics.update(positive_metrics)
        elif negative_advantage_scale != 1.0:
            scaled, scale_metrics = scale_negative_embodied_advantages(
                advantages_and_returns["advantages"],
                kwargs["loss_mask"],
                negative_advantage_scale,
            )
            advantages_and_returns["advantages"] = scaled
            advantage_metrics.update(scale_metrics)

        if self.cfg.algorithm.adv_type == "grpo":
            diagnostic_success_mask = self.rollout_batch["terminations"]
            if _is_task2_imagined_config(self.cfg):
                success_source = self.cfg.runner.get("group_diagnostic", {}).get(
                    "success_source"
                )
                if success_source != "terminal_reward_equals_5":
                    raise RuntimeError(
                        "Task2 group_k diagnostics require terminal reward==5"
                    )
                diagnostic_success_mask = _task2_terminal_reward_success_mask(
                    self.rollout_batch["rewards"]
                )
            advantage_metrics.update(
                compute_grpo_advantage_diagnostics(
                    advantages_and_returns["advantages"],
                    kwargs["loss_mask"],
                    diagnostic_success_mask,
                    group_size=int(kwargs["group_size"]),
                    collective_device=self.device,
                )
            )

        self.rollout_batch.update(advantages_and_returns)
        if kwargs["loss_mask"] is not None:
            self.rollout_batch.update({"loss_mask": kwargs["loss_mask"]})
        if kwargs["loss_mask_sum"] is not None:
            self.rollout_batch.update({"loss_mask_sum": kwargs["loss_mask_sum"]})

        rollout_metrics = compute_rollout_metrics(self.rollout_batch)
        rollout_metrics.update(advantage_metrics)
        return rollout_metrics

    def _build_sft_data_loader(self):
        if SupportedModel(self.cfg.actor.model.model_type) in [SupportedModel.OPENPI]:
            repo_id = resolve_lerobot_repo_id(self.cfg.actor.get("sft_data_path"))
            if repo_id is None:
                raise ValueError(
                    "actor.sft_data_path must be set to a local dataset path or "
                    "LeRobot repo id when enable_sft_co_train=True."
                )

            import openpi.training.data_loader as _data

            from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

            if "config_name" not in self.cfg.actor:
                raise ValueError(
                    "config_name is required when enable_sft_co_train=True"
                )
            training_config_name = self.cfg.actor.config_name
            data_loader_config = get_openpi_config(
                training_config_name,
                model_path=self.cfg.actor.model.model_path,
                repo_id=repo_id,
                data_kwargs=getattr(self.cfg.actor, "openpi_data", None),
            )
            self.data_loader = _data.create_data_loader(
                data_loader_config, framework="pytorch", shuffle=True
            )
            self.sft_iterator = iter(self.data_loader)
            self.train_epoch = 0
            self.sft_loss_weight = self.cfg.actor.get("sft_loss_weight", 0.1)
        else:
            raise KeyError(
                f"not support such model type {self.cfg.actor.model.model_type} for SFT right now."
            )

    def _train_sft_epoch(
        self, metrics_data: dict[str, torch.Tensor], loss: torch.Tensor
    ):
        """
        Train one epoch of SFT.
        """
        metrics_data["ppo_loss"] = loss.clone().detach().item()

        # Get next data batch
        try:
            observation, actions = next(self.sft_iterator)
        except StopIteration:
            self.train_epoch += 1
            self.data_loader.set_epoch(self.train_epoch)
            self.sft_iterator = iter(self.data_loader)
            observation, actions = next(self.sft_iterator)

        sft_loss = self.model(
            data=(observation, actions),
            forward_type=ForwardType.SFT,
        )
        metrics_data["sft_loss"] = sft_loss.detach().item()
        total_loss = loss + self.sft_loss_weight * sft_loss
        loss = total_loss

        metrics_data["loss_ratio"] = (
            np.abs(metrics_data["sft_loss"]) / np.abs(metrics_data["ppo_loss"])
            if np.abs(metrics_data["ppo_loss"]) > 0
            else float("inf")
        )
        if metrics_data["loss_ratio"] > 1e5:
            self.logger.warning(
                "SFT/PPO loss imbalance detected: "
                f"ratio={metrics_data['loss_ratio']:.3e}, "
                f"sft_loss={metrics_data['sft_loss']:.6f}, "
                f"ppo_loss={metrics_data['ppo_loss']:.6f}, "
                f"sft_loss_weight={self.sft_loss_weight:.6f}"
            )

    def _replay_actor_proximal_batch(
        self,
        flat_batch: dict[str, torch.Tensor],
        *,
        micro_batch_size: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sample_count = int(flat_batch["prev_logprobs"].shape[0])
        if micro_batch_size is None:
            micro_batch_size = int(self.cfg.actor.micro_batch_size)
        if micro_batch_size <= 0:
            raise ValueError("actor-proximal micro batch size must be positive")
        if sample_count % micro_batch_size:
            raise ValueError(
                f"actor-proximal sample count {sample_count} must divide "
                f"micro batch size {micro_batch_size}"
            )
        micro_batches = split_dict_to_chunk(
            flat_batch,
            sample_count // micro_batch_size,
        )
        current_logprobs = []
        behavior_logprobs = []
        for micro_batch in micro_batches:
            micro_batch = put_tensor_device(micro_batch, self.device)
            selected_denoise_step = micro_batch.get("selected_denoise_steps")
            replay_kwargs = {}
            if selected_denoise_step is not None:
                model_cfg = self.cfg.actor.get("model", {})
                model_type = SupportedModel(
                    model_cfg.get("model_type", SupportedModel.GR00T_N2.value)
                )
                if model_type in {
                    SupportedModel.GR00T_N2,
                    SupportedModel.COSMOS3,
                }:
                    replay_kwargs["selected_denoise_step"] = selected_denoise_step
            with self.amp_context:
                output = self.model(
                    forward_inputs=micro_batch["forward_inputs"],
                    prev_logprobs=micro_batch["prev_logprobs"],
                    compute_logprobs=True,
                    compute_entropy=False,
                    compute_values=False,
                    use_cache=False,
                    k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                    **replay_kwargs,
                )
            current_logprobs.append(output["logprobs"].detach().float().cpu())
            behavior_logprobs.append(output["prev_logprobs"].detach().float().cpu())
        return torch.cat(current_logprobs), torch.cat(behavior_logprobs)

    @torch.no_grad()
    def verify_rollout_logprob_contract(self) -> dict[str, object]:
        """Replay the rollout chain under the synchronized actor before update."""
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)

        prev_logprobs = self.rollout_batch.get("prev_logprobs")
        forward_inputs = self.rollout_batch.get("forward_inputs")
        versions = self.rollout_batch.get("versions")
        if not isinstance(prev_logprobs, torch.Tensor) or not isinstance(
            forward_inputs, dict
        ):
            raise RuntimeError(
                "actor logprob contract requires rollout log-probs and forward inputs"
            )
        if not isinstance(versions, torch.Tensor):
            raise RuntimeError(
                "actor logprob contract requires rollout policy versions"
            )
        observed_versions = torch.unique(versions.detach().float().cpu())
        if observed_versions.numel() != 1 or float(observed_versions.item()) != float(
            self.version
        ):
            raise RuntimeError(
                "actor logprob contract policy-version mismatch: "
                f"actor={self.version}, rollout={observed_versions.tolist()}"
            )

        t_dim, b_dim = prev_logprobs.shape[:2]
        sample_count = t_dim * b_dim
        source = {
            "prev_logprobs": prev_logprobs,
            "forward_inputs": forward_inputs,
        }
        if self.rollout_batch.get("loss_mask") is not None:
            source["loss_mask"] = self.rollout_batch["loss_mask"]
        flat_batch = process_nested_dict_for_train(source, torch.arange(sample_count))

        if (
            self.cfg.algorithm.get("denoise_step_scope", None) == "global_batch"
            and SupportedModel(self.cfg.actor.model.model_type)
            in {SupportedModel.GR00T_N2, SupportedModel.COSMOS3}
        ):
            stochastic_steps = _configured_stochastic_denoise_step_count(
                self.cfg.actor.model
            )
            flat_batch["selected_denoise_steps"] = (
                torch.arange(sample_count, dtype=torch.long) % stochastic_steps
            )

        self.model.train()
        replay_micro_batch_size = int(
            self.cfg.algorithm.get(
                "logprob_forward_micro_batch_size",
                self.cfg.actor.micro_batch_size,
            )
        )
        replay_logprobs, rollout_logprobs = self._replay_actor_proximal_batch(
            flat_batch,
            micro_batch_size=replay_micro_batch_size,
        )
        stats = compute_logprob_contract_stats(
            replay_logprobs,
            rollout_logprobs,
            flat_batch.get("loss_mask"),
            float(self.cfg.algorithm.clip_ratio_low),
            float(self.cfg.algorithm.clip_ratio_high),
        )
        steps = flat_batch.get("selected_denoise_steps")
        if steps is None:
            steps = flat_batch["forward_inputs"]["denoise_inds"].reshape(
                sample_count, -1
            )[:, 0]
        unique_steps, counts = torch.unique(
            steps.detach().cpu().long(), return_counts=True
        )
        cpu_steps = steps.detach().cpu().long()
        loss_mask = flat_batch.get("loss_mask")
        if isinstance(loss_mask, torch.Tensor):
            loss_mask = loss_mask.detach().cpu()
        per_denoise_step = {}
        for step in unique_steps.tolist():
            selected = cpu_steps == step
            step_stats = compute_logprob_contract_stats(
                replay_logprobs[selected],
                rollout_logprobs[selected],
                loss_mask[selected] if loss_mask is not None else None,
                float(self.cfg.algorithm.clip_ratio_low),
                float(self.cfg.algorithm.clip_ratio_high),
            )
            per_denoise_step[str(int(step))] = logprob_contract_payload(step_stats)
        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "stats": logprob_contract_payload(stats),
            "per_denoise_step": per_denoise_step,
            "denoise_histogram": {
                str(int(step)): int(count)
                for step, count in zip(unique_steps.tolist(), counts.tolist())
            },
        }

    def compute_proximal_logprobs(
        self,
        verify_preupdate: bool = False,
    ) -> dict[str, float]:
        """Snapshot actor-side log-probs before any optimizer update."""
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)

        prev_logprobs = self.rollout_batch.get("prev_logprobs")
        forward_inputs = self.rollout_batch.get("forward_inputs")
        if not isinstance(prev_logprobs, torch.Tensor) or not isinstance(
            forward_inputs, dict
        ):
            raise RuntimeError(
                "actor-proximal replay requires prev_logprobs and forward_inputs"
            )
        t_dim, b_dim = prev_logprobs.shape[:2]
        sample_count = t_dim * b_dim
        identity = torch.arange(sample_count)
        source = {
            "prev_logprobs": prev_logprobs,
            "forward_inputs": forward_inputs,
        }
        if self.rollout_batch.get("loss_mask") is not None:
            source["loss_mask"] = self.rollout_batch["loss_mask"]
        flat_batch = process_nested_dict_for_train(source, identity)

        self.model.train()
        with torch.no_grad():
            proximal_flat, behavior_flat = self._replay_actor_proximal_batch(flat_batch)
            verified_flat = None
            if verify_preupdate:
                verified_flat, _ = self._replay_actor_proximal_batch(flat_batch)
            reference_flat = None
            if self.kl_beta > 0:
                if self.ref_policy_state_dict is None:
                    raise RuntimeError("embodied reference policy is not initialized")
                with cpu_weight_swap(
                    self.model,
                    self.ref_policy_state_dict,
                    self.offload_model_buffer,
                ):
                    reference_flat, _ = self._replay_actor_proximal_batch(flat_batch)

        loss_mask = flat_batch.get("loss_mask")
        if loss_mask is None:
            valid = torch.ones(sample_count, dtype=torch.bool)
        else:
            valid = loss_mask.reshape(sample_count, -1).any(dim=-1).cpu()
        if not valid.any():
            raise RuntimeError("actor-proximal replay has no valid samples")

        behavior_logratio = (
            (proximal_flat - behavior_flat).reshape(sample_count, -1).sum(dim=-1)
        )
        valid_behavior = behavior_logratio[valid]
        abs_behavior = valid_behavior.abs()
        outside_clip = (
            valid_behavior < np.log(1.0 - self.cfg.algorithm.clip_ratio_low)
        ) | (valid_behavior > np.log(1.0 + self.cfg.algorithm.clip_ratio_high))
        metrics = {
            "actor/behavior_logratio_abs_mean": float(abs_behavior.mean().item()),
            "actor/behavior_logratio_abs_max": float(abs_behavior.max().item()),
            "actor/behavior_ratio_outside_clip_fraction": float(
                outside_clip.float().mean().item()
            ),
        }

        if verified_flat is not None:
            verification_logratio = (
                (verified_flat - proximal_flat).reshape(sample_count, -1).sum(dim=-1)
            )
            abs_max = float(verification_logratio[valid].abs().max().item())
            metrics["actor/preupdate_current_proximal_abs_max"] = abs_max
            tolerance = float(self.cfg.algorithm.get("actor_proximal_tolerance", 1e-6))
            if abs_max > tolerance:
                raise RuntimeError(
                    "actor-proximal pre-update mismatch exceeds tolerance: "
                    f"abs_max={abs_max:.9g}, tolerance={tolerance:.9g}"
                )

        if reference_flat is not None:
            reference_logratio = (
                (proximal_flat - reference_flat).reshape(sample_count, -1).sum(dim=-1)
            )
            valid_reference_logratio = reference_logratio[valid]
            metrics.update(
                {
                    "actor/reference_logratio_abs_mean": float(
                        valid_reference_logratio.abs().mean().item()
                    ),
                    "actor/reference_logratio_abs_max": float(
                        valid_reference_logratio.abs().max().item()
                    ),
                    "actor/preupdate_reference_kl": float(
                        embodied_reference_kl_loss(
                            proximal_flat,
                            reference_flat,
                            loss_mask,
                            self.kl_penalty_type,
                        ).item()
                    ),
                }
            )
            self.rollout_batch["reference_logprobs"] = reference_flat.view(
                t_dim,
                b_dim,
                *reference_flat.shape[1:],
            )

        self.rollout_batch["proximal_logprobs"] = proximal_flat.view(
            t_dim,
            b_dim,
            *proximal_flat.shape[1:],
        )
        return metrics

    def _attach_global_batch_reference_logprobs(
        self,
        global_batches: list[dict[str, torch.Tensor]],
        selected_denoise_steps: list[int],
    ) -> None:
        if self.kl_beta <= 0:
            return
        if self.ref_policy_state_dict is None:
            raise RuntimeError("embodied reference policy is not initialized")
        if len(global_batches) != len(selected_denoise_steps):
            raise RuntimeError("reference replay batch and denoise-step counts differ")

        self.model.train()
        with (
            torch.no_grad(),
            cpu_weight_swap(
                self.model,
                self.ref_policy_state_dict,
                self.offload_model_buffer,
            ),
        ):
            for batch, selected_denoise_step in zip(
                global_batches, selected_denoise_steps
            ):
                sample_count = int(batch["prev_logprobs"].shape[0])
                replay_batch = {
                    "prev_logprobs": batch["prev_logprobs"],
                    "forward_inputs": batch["forward_inputs"],
                    "selected_denoise_steps": torch.full(
                        (sample_count,),
                        selected_denoise_step,
                        dtype=torch.long,
                    ),
                }
                reference_logprobs, _ = self._replay_actor_proximal_batch(replay_batch)
                batch["reference_logprobs"] = reference_logprobs

    @staticmethod
    def _merge_update_epoch_metrics(
        metrics: dict[str, list[Any]],
        epoch_metrics: dict[str, list[Any]],
        *,
        epoch: int,
    ) -> None:
        for key, values in epoch_metrics.items():
            metrics.setdefault(key, []).extend(values)
        for key in ("actor/approx_kl", "actor/clip_fraction"):
            if key not in epoch_metrics or not epoch_metrics[key]:
                raise RuntimeError(f"update epoch is missing required metric {key}")
            suffix = key.removeprefix("actor/")
            metrics[f"actor/update_epoch_{epoch}/{suffix}"] = list(epoch_metrics[key])

    def _optimizer_group_clip_metric_data(self) -> dict[str, float]:
        metrics = {}
        for group_name, stats in getattr(
            self, "last_optimizer_group_clip_stats", {}
        ).items():
            metrics.update(
                {
                    f"{group_name}/raw_grad_norm": stats["raw_norm"],
                    f"{group_name}/grad_clip_coefficient": stats["clip_coefficient"],
                    f"{group_name}/post_clip_grad_norm": stats["post_clip_norm"],
                }
            )
        return metrics

    def _record_ppo_value_diagnostic_batch(
        self,
        *,
        output_values: torch.Tensor,
        returns: torch.Tensor | None,
        previous_values: torch.Tensor | None,
        loss_mask: torch.Tensor | None,
        forward_inputs: dict[str, torch.Tensor] | None,
    ) -> None:
        if not getattr(self, "_ppo_value_diagnostics_enabled", False):
            return
        if returns is None or previous_values is None or forward_inputs is None:
            raise RuntimeError("PPO value diagnostics require critic rollout data")
        task_ids = forward_inputs.get("language_cache_ids")
        if not isinstance(task_ids, torch.Tensor):
            raise RuntimeError("PPO value diagnostics require language cache IDs")
        self._ppo_value_diagnostic_batches.append(
            {
                "returns": returns.detach().cpu(),
                "previous_values": previous_values.detach().cpu(),
                "replay_values": output_values.detach().cpu(),
                "loss_mask": (None if loss_mask is None else loss_mask.detach().cpu()),
                "task_ids": task_ids.detach().cpu(),
            }
        )

    def _finalize_ppo_value_diagnostics(self) -> dict[str, float]:
        batches = self._ppo_value_diagnostic_batches
        if not batches:
            raise RuntimeError("PPO value diagnostics did not observe any samples")
        loss_masks = [batch["loss_mask"] for batch in batches]
        if any(mask is None for mask in loss_masks) and not all(
            mask is None for mask in loss_masks
        ):
            raise RuntimeError("PPO value diagnostics have inconsistent loss masks")
        return distributed_ppo_value_diagnostics(
            torch.cat([batch["returns"] for batch in batches], dim=0),
            torch.cat([batch["previous_values"] for batch in batches], dim=0),
            torch.cat([batch["replay_values"] for batch in batches], dim=0),
            (None if loss_masks[0] is None else torch.cat(loss_masks, dim=0)),
            torch.cat([batch["task_ids"] for batch in batches], dim=0),
            value_clip=float(self.cfg.algorithm.value_clip),
            collective_device=self.device,
        )

    @staticmethod
    def _postshuffle_logprob_pair_payload(
        replay_logprobs: torch.Tensor,
        behavior_logprobs: torch.Tensor,
        source_indices: torch.Tensor,
        *,
        clip_ratio_low: float,
        clip_ratio_high: float,
    ) -> dict[str, Any]:
        replay = replay_logprobs.detach().float().cpu()
        behavior = behavior_logprobs.detach().float().cpu()
        if replay.shape != behavior.shape or replay.shape[0] != source_indices.numel():
            raise ValueError("post-shuffle replay/behavior comparison shape mismatch")
        delta = replay - behavior
        logratio = delta.reshape(delta.shape[0], -1).sum(dim=-1)
        approx_kl = torch.expm1(logratio) - logratio
        clip_low = float(np.log(1.0 - clip_ratio_low))
        clip_high = float(np.log(1.0 + clip_ratio_high))
        clipped = (logratio < clip_low) | (logratio > clip_high)
        source_values = source_indices.detach().cpu().long().reshape(-1)
        per_sample = []
        for index, source_index in enumerate(source_values.tolist()):
            sample_delta = delta[index]
            per_sample.append(
                {
                    "batch_index": index,
                    "source_index": int(source_index),
                    "logratio": float(logratio[index].item()),
                    "approx_kl": float(approx_kl[index].item()),
                    "outside_clip": bool(clipped[index].item()),
                    "element_abs_max": float(sample_delta.abs().max().item()),
                    "element_abs_mean": float(sample_delta.abs().mean().item()),
                    "behavior_sha256": _tensor_digest(behavior[index]),
                    "replay_sha256": _tensor_digest(replay[index]),
                }
            )
        return {
            "shape": list(replay.shape),
            "logratio_abs_max": float(logratio.abs().max().item()),
            "logratio_abs_mean": float(logratio.abs().mean().item()),
            "approx_kl_mean": float(approx_kl.mean().item()),
            "clip_fraction": float(clipped.float().mean().item()),
            "element_abs_max": float(delta.abs().max().item()),
            "per_sample": per_sample,
        }

    @staticmethod
    def _postshuffle_replay_invariance_payload(
        candidate_logprobs: torch.Tensor,
        reference_logprobs: torch.Tensor,
        source_indices: torch.Tensor,
    ) -> dict[str, Any]:
        candidate = candidate_logprobs.detach().float().cpu()
        reference = reference_logprobs.detach().float().cpu()
        if candidate.shape != reference.shape:
            raise ValueError("post-shuffle replay invariance shape mismatch")
        delta = candidate - reference
        flat = delta.reshape(delta.shape[0], -1)
        source_values = source_indices.detach().cpu().long().reshape(-1)
        return {
            "element_abs_max": float(delta.abs().max().item()),
            "element_abs_mean": float(delta.abs().mean().item()),
            "per_sample": [
                {
                    "batch_index": index,
                    "source_index": int(source_index),
                    "element_abs_max": float(flat[index].abs().max().item()),
                    "element_abs_mean": float(flat[index].abs().mean().item()),
                    "signed_sum": float(flat[index].sum().item()),
                }
                for index, source_index in enumerate(source_values.tolist())
            ],
        }

    @torch.no_grad()
    def _cosmos3_postshuffle_replay_forward(
        self,
        micro_batch: dict[str, Any],
        *,
        selected_denoise_step: int,
        replay_prefix_mode: str,
    ) -> dict[str, torch.Tensor]:
        with self.amp_context:
            output = self.model(
                forward_inputs=micro_batch["forward_inputs"],
                prev_logprobs=micro_batch["prev_logprobs"],
                compute_logprobs=True,
                compute_entropy=False,
                compute_values=False,
                use_cache=False,
                k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                selected_denoise_step=selected_denoise_step,
                replay_prefix_mode=replay_prefix_mode,
            )
        return {
            "logprobs": output["logprobs"].detach().float().cpu(),
            "prev_logprobs": output["prev_logprobs"].detach().float().cpu(),
        }

    def _snapshot_cosmos3_policy_gradients(
        self,
    ) -> tuple[list[str], list[torch.Tensor | None], str]:
        parameters = list(self.optimizer.param_groups[0]["params"])
        names_by_id = {
            id(parameter): name for name, parameter in self.model.named_parameters()
        }
        names = [
            names_by_id.get(id(parameter), f"optimizer_parameter_{index:04d}")
            for index, parameter in enumerate(parameters)
        ]
        gradients: list[torch.Tensor | None] = []
        for parameter in parameters:
            gradient = parameter.grad
            if gradient is None:
                gradients.append(None)
                continue
            local = gradient.detach()
            if isinstance(local, DTensor):
                local = local.to_local()
            gradients.append(local.float().cpu().contiguous())
        return names, gradients, _bounded_policy_gradient_digest(parameters)

    def _compare_cosmos3_policy_gradients(
        self,
        names: list[str],
        detached_gradients: list[torch.Tensor | None],
        full_gradients: list[torch.Tensor | None],
    ) -> dict[str, Any]:
        if not (
            len(names) == len(detached_gradients) == len(full_gradients)
        ):
            raise ValueError("Cosmos3 gradient comparison inventory mismatch")
        local = torch.zeros((len(names), 7), dtype=torch.float64)
        for index, (detached, full) in enumerate(
            zip(detached_gradients, full_gradients, strict=True)
        ):
            detached_flat = (
                torch.empty(0, dtype=torch.float32)
                if detached is None
                else detached.reshape(-1).float()
            )
            full_flat = (
                torch.empty(0, dtype=torch.float32)
                if full is None
                else full.reshape(-1).float()
            )
            if detached_flat.numel() and full_flat.numel():
                if detached_flat.shape != full_flat.shape:
                    raise ValueError(
                        f"Cosmos3 gradient shape mismatch for {names[index]}"
                    )
                difference = full_flat - detached_flat
                local[index, 0] = detached_flat.double().square().sum()
                local[index, 1] = full_flat.double().square().sum()
                local[index, 2] = (
                    detached_flat.double() * full_flat.double()
                ).sum()
                local[index, 3] = difference.double().square().sum()
            elif detached_flat.numel():
                local[index, 0] = detached_flat.double().square().sum()
                local[index, 3] = detached_flat.double().square().sum()
            elif full_flat.numel():
                local[index, 1] = full_flat.double().square().sum()
                local[index, 3] = full_flat.double().square().sum()
            local[index, 4] = max(detached_flat.numel(), full_flat.numel())
            local[index, 5] = float(detached is not None)
            local[index, 6] = float(full is not None)

        distributed = local.to(self.device)
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                distributed,
                op=torch.distributed.ReduceOp.SUM,
                group=self._dp_group,
            )
        distributed = distributed.cpu()

        def payload(values: torch.Tensor) -> dict[str, Any]:
            detached_squared = float(values[0].item())
            full_squared = float(values[1].item())
            dot = float(values[2].item())
            difference_squared = float(values[3].item())
            denominator = (detached_squared * full_squared) ** 0.5
            detached_norm = detached_squared**0.5
            return {
                "detached_norm": detached_norm,
                "full_norm": full_squared**0.5,
                "cosine": None if denominator == 0.0 else dot / denominator,
                "difference_norm": difference_squared**0.5,
                "relative_difference_norm": (
                    None
                    if detached_norm == 0.0
                    else difference_squared**0.5 / detached_norm
                ),
                "element_count": int(values[4].item()),
                "detached_grad_rank_count": int(values[5].item()),
                "full_grad_rank_count": int(values[6].item()),
            }

        layer_values: dict[str, torch.Tensor] = {}
        parameter_payload = []
        for index, name in enumerate(names):
            values = distributed[index]
            parameter_payload.append({"name": name, **payload(values)})
            layer = _cosmos3_gradient_layer_name(name)
            if layer not in layer_values:
                layer_values[layer] = torch.zeros_like(values)
            layer_values[layer] += values
        total = distributed.sum(dim=0)
        return {
            "total": payload(total),
            "layers": [
                {"name": name, **payload(values)}
                for name, values in sorted(layer_values.items())
            ],
            "parameters": parameter_payload,
        }

    @staticmethod
    def _postshuffle_metric_payload(
        metrics: dict[str, list[float]],
    ) -> dict[str, float]:
        payload = {}
        for name, values in sorted(metrics.items()):
            if not values:
                continue
            value = values[-1]
            if isinstance(value, torch.Tensor):
                value = value.detach().float().cpu().item()
            payload[name] = float(value)
        return payload

    def _run_cosmos3_postshuffle_replay_diagnostic(
        self,
        train_global_batch: dict[str, Any],
        *,
        selected_denoise_step: Optional[int],
        shuffle_id: torch.Tensor,
    ) -> dict[str, float]:
        if SupportedModel(self.cfg.actor.model.model_type) != SupportedModel.COSMOS3:
            raise RuntimeError("post-shuffle replay diagnostic requires Cosmos3")
        if int(self.version) != 0:
            raise RuntimeError("post-shuffle replay diagnostic requires policy version 0")
        if selected_denoise_step != 2:
            raise RuntimeError(
                "post-shuffle replay diagnostic requires the first global batch "
                "to select denoise step 2"
            )
        micro_batch_size = int(self.cfg.actor.micro_batch_size)
        if micro_batch_size != 8:
            raise RuntimeError(
                "post-shuffle replay diagnostic requires actor micro batch size 8"
            )
        global_batch_size = int(train_global_batch["prev_logprobs"].shape[0])
        if global_batch_size % micro_batch_size:
            raise RuntimeError("post-shuffle global batch does not divide batch size 8")
        first_micro_batch = split_dict_to_chunk(
            train_global_batch,
            global_batch_size // micro_batch_size,
        )[0]
        source_indices = first_micro_batch.get("__postshuffle_source_index")
        if not isinstance(source_indices, torch.Tensor):
            raise RuntimeError("post-shuffle source indices are missing")
        source_indices = source_indices.detach().cpu().long().reshape(-1)
        if source_indices.numel() != micro_batch_size:
            raise RuntimeError("post-shuffle source-index count is not eight")

        parameter_digest_before = _distributed_policy_parameter_digest(
            self.optimizer.param_groups[0]["params"],
            device=self.device,
        )
        device_batch = put_tensor_device(first_micro_batch, self.device)
        reverse = torch.arange(
            micro_batch_size - 1,
            -1,
            -1,
            device=self.device,
        )
        alternate = torch.tensor(
            [2, 5, 0, 7, 1, 6, 3, 4],
            device=self.device,
            dtype=torch.long,
        )

        full_identity = self._cosmos3_postshuffle_replay_forward(
            device_batch,
            selected_denoise_step=2,
            replay_prefix_mode="full",
        )
        detached_identity = self._cosmos3_postshuffle_replay_forward(
            device_batch,
            selected_denoise_step=2,
            replay_prefix_mode="detached",
        )

        batch1_logprobs = []
        batch1_behavior = []
        for sample_index in range(micro_batch_size):
            one = _index_nested_batch(
                device_batch,
                torch.tensor([sample_index], device=self.device),
                batch_size=micro_batch_size,
            )
            output = self._cosmos3_postshuffle_replay_forward(
                one,
                selected_denoise_step=2,
                replay_prefix_mode="full",
            )
            batch1_logprobs.append(output["logprobs"])
            batch1_behavior.append(output["prev_logprobs"])
        full_batch1 = {
            "logprobs": torch.cat(batch1_logprobs, dim=0),
            "prev_logprobs": torch.cat(batch1_behavior, dim=0),
        }

        restored_outputs = {}
        for name, permutation in (
            ("reverse", reverse),
            ("alternate", alternate),
        ):
            permuted_batch = _index_nested_batch(
                device_batch,
                permutation,
                batch_size=micro_batch_size,
            )
            output = self._cosmos3_postshuffle_replay_forward(
                permuted_batch,
                selected_denoise_step=2,
                replay_prefix_mode="full",
            )
            inverse = torch.argsort(permutation).cpu()
            restored_outputs[name] = {
                key: value.index_select(0, inverse)
                for key, value in output.items()
            }

        full_repeat = self._cosmos3_postshuffle_replay_forward(
            device_batch,
            selected_denoise_step=2,
            replay_prefix_mode="full",
        )

        input_fingerprints = []
        for batch_index, source_index in enumerate(source_indices.tolist()):
            input_fingerprints.append(
                {
                    "batch_index": batch_index,
                    "source_index": int(source_index),
                    "action_chain_sha256": _tensor_digest(
                        first_micro_batch["forward_inputs"]["action_chain"][
                            batch_index
                        ]
                    ),
                    "joint_latent_chain_sha256": _tensor_digest(
                        first_micro_batch["forward_inputs"]["joint_latent_chain"][
                            batch_index
                        ]
                    ),
                    "flow_velocity_chain_sha256": _tensor_digest(
                        first_micro_batch["forward_inputs"]["flow_velocity_chain"][
                            batch_index
                        ]
                    ),
                    "behavior_chain_sha256": _tensor_digest(
                        first_micro_batch["prev_logprobs"][batch_index]
                    ),
                }
            )

        self.optimizer.zero_grad()
        detached_metrics: dict[str, list[float]] = {}
        detached_train_output: dict[str, torch.Tensor] = {}
        self.train_micro_batch(
            micro_batch=first_micro_batch,
            metrics=detached_metrics,
            is_last=True,
            selected_denoise_step=2,
            replay_prefix_mode="detached",
            replay_output_capture=detached_train_output,
        )
        (
            detached_names,
            detached_gradients,
            detached_gradient_sha256,
        ) = self._snapshot_cosmos3_policy_gradients()

        self.optimizer.zero_grad()
        clear_memory()
        full_metrics: dict[str, list[float]] = {}
        full_train_output: dict[str, torch.Tensor] = {}
        self.train_micro_batch(
            micro_batch=first_micro_batch,
            metrics=full_metrics,
            is_last=True,
            selected_denoise_step=2,
            replay_prefix_mode="full",
            replay_output_capture=full_train_output,
        )
        full_names, full_gradients, full_gradient_sha256 = (
            self._snapshot_cosmos3_policy_gradients()
        )
        if detached_names != full_names:
            raise RuntimeError("detached/full policy gradient names do not match")
        gradient_comparison = self._compare_cosmos3_policy_gradients(
            detached_names,
            detached_gradients,
            full_gradients,
        )
        del detached_gradients
        del full_gradients
        self.optimizer.zero_grad()
        clear_memory()

        parameter_digest_after = _distributed_policy_parameter_digest(
            self.optimizer.param_groups[0]["params"],
            device=self.device,
        )
        parameter_changed = _distributed_policy_parameter_changed(
            parameter_digest_before,
            parameter_digest_after,
            device=self.device,
        )
        if parameter_changed != 0.0:
            raise RuntimeError(
                "post-shuffle replay diagnostic changed actor parameters"
            )

        clip_ratio_low = float(self.cfg.algorithm.clip_ratio_low)
        clip_ratio_high = float(self.cfg.algorithm.clip_ratio_high)
        logprob_comparisons = {
            "full_batch8_vs_behavior": self._postshuffle_logprob_pair_payload(
                full_identity["logprobs"],
                full_identity["prev_logprobs"],
                source_indices,
                clip_ratio_low=clip_ratio_low,
                clip_ratio_high=clip_ratio_high,
            ),
            "full_batch1_vs_behavior": self._postshuffle_logprob_pair_payload(
                full_batch1["logprobs"],
                full_batch1["prev_logprobs"],
                source_indices,
                clip_ratio_low=clip_ratio_low,
                clip_ratio_high=clip_ratio_high,
            ),
            "detached_batch8_vs_behavior": self._postshuffle_logprob_pair_payload(
                detached_identity["logprobs"],
                detached_identity["prev_logprobs"],
                source_indices,
                clip_ratio_low=clip_ratio_low,
                clip_ratio_high=clip_ratio_high,
            ),
            "detached_grad_enabled_vs_behavior": (
                self._postshuffle_logprob_pair_payload(
                    detached_train_output["logprobs"],
                    detached_train_output["prev_logprobs"],
                    source_indices,
                    clip_ratio_low=clip_ratio_low,
                    clip_ratio_high=clip_ratio_high,
                )
            ),
            "full_grad_enabled_vs_behavior": (
                self._postshuffle_logprob_pair_payload(
                    full_train_output["logprobs"],
                    full_train_output["prev_logprobs"],
                    source_indices,
                    clip_ratio_low=clip_ratio_low,
                    clip_ratio_high=clip_ratio_high,
                )
            ),
        }
        invariance = {
            "batch1_vs_batch8": self._postshuffle_replay_invariance_payload(
                full_batch1["logprobs"],
                full_identity["logprobs"],
                source_indices,
            ),
            "reverse_vs_identity": self._postshuffle_replay_invariance_payload(
                restored_outputs["reverse"]["logprobs"],
                full_identity["logprobs"],
                source_indices,
            ),
            "alternate_vs_identity": self._postshuffle_replay_invariance_payload(
                restored_outputs["alternate"]["logprobs"],
                full_identity["logprobs"],
                source_indices,
            ),
            "identity_repeat": self._postshuffle_replay_invariance_payload(
                full_repeat["logprobs"],
                full_identity["logprobs"],
                source_indices,
            ),
        }

        tensor_payload = {
            "source_indices": source_indices,
            "advantages": first_micro_batch["advantages"].detach().float().cpu(),
            "loss_mask": (
                None
                if first_micro_batch.get("loss_mask") is None
                else first_micro_batch["loss_mask"].detach().cpu()
            ),
            "behavior": full_identity["prev_logprobs"],
            "full_batch8": full_identity["logprobs"],
            "full_batch1": full_batch1["logprobs"],
            "full_reverse_restored": restored_outputs["reverse"]["logprobs"],
            "full_alternate_restored": restored_outputs["alternate"]["logprobs"],
            "full_identity_repeat": full_repeat["logprobs"],
            "detached_batch8": detached_identity["logprobs"],
            "detached_grad_enabled": detached_train_output["logprobs"],
            "full_grad_enabled": full_train_output["logprobs"],
        }
        output_root = Path(self.cfg.runner.logger.log_path)
        output_root.mkdir(parents=True, exist_ok=True)
        stem = (
            "cosmos3_postshuffle_replay_diagnostic_"
            f"version_{int(self.version):08d}_rank_{int(self._rank):02d}"
        )
        tensor_path = output_root / f"{stem}.pt"
        temporary_tensor_path = output_root / f".{stem}.{os.getpid()}.tmp.pt"
        torch.save(tensor_payload, temporary_tensor_path)
        os.replace(temporary_tensor_path, tensor_path)
        tensor_digest = hashlib.sha256(tensor_path.read_bytes()).hexdigest()

        payload = {
            "format": "rlinf_cosmos3_postshuffle_replay_diagnostic",
            "format_version": 1,
            "rank": int(self._rank),
            "world_size": int(self._world_size),
            "policy_version": int(self.version),
            "selected_denoise_step": 2,
            "optimizer_frozen": True,
            "optimizer_updates": 0,
            "gradient_accumulation_scale": int(self.gradient_accumulation),
            "grad_scaler_enabled": bool(self.grad_scaler.is_enabled()),
            "grad_scaler_scale": float(self.grad_scaler.get_scale()),
            "shuffle_id_sha256": _tensor_digest(shuffle_id),
            "source_indices": source_indices.tolist(),
            "tested_permutations": {
                "identity": list(range(micro_batch_size)),
                "reverse": reverse.detach().cpu().tolist(),
                "alternate": alternate.detach().cpu().tolist(),
            },
            "input_fingerprints": input_fingerprints,
            "advantages_sha256": _tensor_digest(
                first_micro_batch["advantages"]
            ),
            "logprob_comparisons": logprob_comparisons,
            "invariance": invariance,
            "gradients": {
                "detached_sha256": detached_gradient_sha256,
                "full_sha256": full_gradient_sha256,
                "detached_metrics": self._postshuffle_metric_payload(
                    detached_metrics
                ),
                "full_metrics": self._postshuffle_metric_payload(full_metrics),
                "comparison": gradient_comparison,
            },
            "parameters": {
                "sha256_before": parameter_digest_before,
                "sha256_after": parameter_digest_after,
                "changed": False,
            },
            "tensor_artifact": {
                "path": str(tensor_path),
                "sha256": tensor_digest,
            },
        }
        output_path = output_root / f"{stem}.json"
        temporary_output_path = output_root / f".{stem}.{os.getpid()}.tmp.json"
        temporary_output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_output_path, output_path)

        full_metric_payload = self._postshuffle_metric_payload(full_metrics)
        cosine = gradient_comparison["total"]["cosine"]
        result = {
            "actor/optimizer_updates": 0.0,
            "actor/postshuffle_replay_diagnostic": 1.0,
            "actor/postshuffle_full_batch8_logratio_abs_max": float(
                logprob_comparisons["full_batch8_vs_behavior"][
                    "logratio_abs_max"
                ]
            ),
            "actor/postshuffle_full_batch8_clip_fraction": float(
                logprob_comparisons["full_batch8_vs_behavior"]["clip_fraction"]
            ),
            "actor/postshuffle_full_gradient_norm": float(
                gradient_comparison["total"]["full_norm"]
            ),
            "actor/postshuffle_detached_gradient_norm": float(
                gradient_comparison["total"]["detached_norm"]
            ),
            "actor/postshuffle_gradient_cosine": (
                float("nan") if cosine is None else float(cosine)
            ),
            "actor/approx_kl": float(
                full_metric_payload.get("actor/approx_kl", float("nan"))
            ),
        }
        return all_reduce_dict(result, op=torch.distributed.ReduceOp.AVG)

    @Worker.timer("run_training")
    def run_training(self) -> None:
        """
        Run the training process using the received rollout batch.
        """
        # Model initialization can mutate cuDNN backend flags after worker seeding.
        # Re-apply the explicitly gated contract at the optimizer boundary without
        # altering any RNG state.
        configure_torch_determinism_from_environment()

        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)

        task2_training = _is_task2_imagined_config(self.cfg)
        task2_parameter_sample_before = None
        task2_policy_local_elements = 0
        task2_adamw_step_evidence: list[int] = []
        if task2_training:
            task2_parameter_sample_before, task2_policy_local_elements = (
                _sample_policy_parameter_shards(
                    self.optimizer.param_groups[0]["params"]
                )
            )
            task2_adamw_step_evidence.append(
                _task2_adamw_state_step(self.optimizer, int(self.optimizer_steps))
            )

        bit_repro_update_diagnostic = (
            os.getenv(_BIT_REPRO_UPDATE_DIAGNOSTIC_ENV, "") == "1"
            and int(self.version) == 0
        )
        postshuffle_replay_diagnostic = (
            os.getenv(_COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC_ENV, "") == "1"
            and int(self.version) == 0
        )
        bit_repro_update_evidence = None
        if bit_repro_update_diagnostic:
            bit_repro_update_evidence = {
                "format": "rlinf_cosmos3_bit_repro_update",
                "format_version": 1,
                "rank": int(self._rank),
                "runtime_determinism": _runtime_determinism_evidence(),
                "source_policy_version": int(self.version),
                "rollout_batch_sha256_before_shuffle": (
                    _bounded_nested_tensor_digest(self.rollout_batch)
                ),
                "rng_before_shuffle": _torch_rng_fingerprint(self.device),
                "parameter_local_elements": (
                    _policy_parameter_local_element_count(
                        self.optimizer.param_groups[0]["params"]
                    )
                ),
                "parameter_sha256_before": (
                    _distributed_policy_parameter_digest(
                        self.optimizer.param_groups[0]["params"],
                        device=self.device,
                    )
                ),
                "parameter_sha256_after_optimizer_steps": [],
                "gradient_sha256_before_optimizer_steps": [],
                "micro_batches": [],
            }

        smoke_artifact_cfg = self.cfg.runner.get("dreamdojo_smoke_artifacts", {})
        formal_smoke_enabled = bool(
            self.cfg.runner.get("dreamdojo_formal_smoke_evidence", {}).get(
                "enabled", False
            )
        )
        prove_policy_parameter_change = bool(
            smoke_artifact_cfg.get("enabled", False) or formal_smoke_enabled
        )
        policy_parameter_digest_before = None
        if prove_policy_parameter_change:
            if len(self.optimizer.param_groups) != 2:
                raise RuntimeError(
                    "DreamDojo smoke parameter evidence requires policy and critic "
                    "optimizer groups"
                )
            policy_parameter_digest_before = _distributed_policy_parameter_digest(
                self.optimizer.param_groups[0]["params"], device=self.device
            )

        self.model.train()
        value_diagnostic_cfg = self.cfg.runner.get("distributed_value_diagnostics", {})
        self._ppo_value_diagnostics_enabled = bool(
            value_diagnostic_cfg.get("enabled", False)
        )
        self._ppo_value_diagnostic_batches = []
        if self._ppo_value_diagnostics_enabled:
            if self.cfg.algorithm.adv_type != "gae":
                raise ValueError("distributed value diagnostics require PPO GAE")
            if int(self.cfg.algorithm.get("update_epoch", 1)) != 1:
                raise ValueError(
                    "distributed value diagnostics currently require update_epoch=1"
                )
            if self.cfg.algorithm.get("value_clip", None) is None:
                raise ValueError("distributed value diagnostics require value clipping")
        rollout_size = (
            self.rollout_batch["prev_logprobs"].shape[0]
            * self.rollout_batch["prev_logprobs"].shape[1]
        )
        if postshuffle_replay_diagnostic:
            prev_logprobs = self.rollout_batch["prev_logprobs"]
            self.rollout_batch["__postshuffle_source_index"] = torch.arange(
                rollout_size,
                dtype=torch.long,
            ).reshape(prev_logprobs.shape[0], prev_logprobs.shape[1], 1)
        batch_size_per_rank = self.cfg.actor.global_batch_size // self._world_size
        if rollout_size % batch_size_per_rank:
            raise ValueError(
                f"{rollout_size} is not divisible by {batch_size_per_rank}"
            )
        g = torch.Generator()
        g.manual_seed(self.cfg.actor.seed + self._rank)
        shuffle_id = torch.randperm(rollout_size, generator=g)
        if bit_repro_update_evidence is not None:
            bit_repro_update_evidence["shuffle_id_sha256"] = _tensor_digest(
                shuffle_id
            )

        with torch.no_grad():
            self.rollout_batch = process_nested_dict_for_train(
                self.rollout_batch, shuffle_id
            )
        if bit_repro_update_evidence is not None:
            bit_repro_update_evidence.update(
                {
                    "rollout_batch_sha256_after_shuffle": (
                        _bounded_nested_tensor_digest(self.rollout_batch)
                    ),
                    "rng_before_forward_backward": _torch_rng_fingerprint(
                        self.device
                    ),
                }
            )

        # Split to make minibatch iterator for updating the actor
        # See PPO paper for details. https://arxiv.org/abs/1707.06347
        rollout_size = self.rollout_batch["prev_logprobs"].size(0)
        assert rollout_size % batch_size_per_rank == 0, (
            f"{rollout_size} is not divisible by {batch_size_per_rank}"
        )
        if self.cfg.algorithm.adv_type == "grpo":
            _validate_grpo_training_loss_masks(
                self.rollout_batch.get("loss_mask"),
                batch_size_per_rank,
                self.device,
            )
        metrics = {}
        optimizer_updates = 0
        stopped_for_target_kl = False
        update_epoch = self.cfg.algorithm.get("update_epoch", 1)
        optimizer_step_scope = self.cfg.algorithm.get(
            "optimizer_step_scope", "global_batch"
        )
        outer_step_optimizer = optimizer_step_scope == "outer_step"
        for epoch in range(1, update_epoch + 1):
            epoch_metrics = {}
            rollout_dataloader_iter = split_dict_to_chunk(
                self.rollout_batch,
                rollout_size // batch_size_per_rank,
            )
            if (
                self.kl_beta > 0
                and self.cfg.algorithm.get("denoise_step_scope") == "global_batch"
            ) or self.cfg.algorithm.get(
                "denoise_step_sampling", "random"
            ) == "stratified":
                global_batches = list(rollout_dataloader_iter)
                selected_denoise_steps = self._global_batch_denoise_steps(
                    len(global_batches)
                )
                if postshuffle_replay_diagnostic:
                    if epoch != 1 or not global_batches:
                        raise RuntimeError(
                            "post-shuffle replay diagnostic requires the first "
                            "nonempty update epoch"
                        )
                    return self._run_cosmos3_postshuffle_replay_diagnostic(
                        global_batches[0],
                        selected_denoise_step=selected_denoise_steps[0],
                        shuffle_id=shuffle_id,
                    )
                if self.kl_beta > 0:
                    if any(step is None for step in selected_denoise_steps):
                        raise RuntimeError(
                            "global-batch reference replay requires denoise steps"
                        )
                    self._attach_global_batch_reference_logprobs(
                        global_batches,
                        selected_denoise_steps,
                    )
                global_batch_iter = zip(global_batches, selected_denoise_steps)
                global_batch_count = len(global_batches)
            else:
                global_batch_iter = (
                    (batch, self._sample_global_batch_denoise_step())
                    for batch in rollout_dataloader_iter
                )
                global_batch_count = None

            if outer_step_optimizer:
                stochastic_steps = _configured_stochastic_denoise_step_count(
                    self.cfg.actor.model
                )
                if not global_batch_count or global_batch_count % stochastic_steps:
                    raise RuntimeError(
                        "outer_step optimizer scope requires complete stratified "
                        "denoise-step cycles"
                    )
                self.optimizer.zero_grad()

            for global_batch_index, (
                train_global_batch,
                selected_denoise_step,
            ) in enumerate(global_batch_iter):
                approx_kl_start = len(epoch_metrics.get("actor/approx_kl", ()))
                clip_fraction_start = len(epoch_metrics.get("actor/clip_fraction", ()))
                denoise_step_actor_lr_scales = self.cfg.algorithm.get(
                    "denoise_step_actor_lr_scales"
                )
                actor_lr_scale = 1.0
                if selected_denoise_step is not None:
                    stochastic_steps = _configured_stochastic_denoise_step_count(
                        self.cfg.actor.model
                    )
                    actor_lr_scale = _denoise_step_actor_lr_scale(
                        denoise_step_actor_lr_scales,
                        selected_denoise_step,
                        stochastic_steps,
                    )
                    append_to_dict(
                        epoch_metrics,
                        {
                            "actor/selected_denoise_step": selected_denoise_step,
                            "actor/denoise_step_actor_lr_scale": actor_lr_scale,
                            **{
                                f"actor/selected_denoise_step_{step}_fraction": float(
                                    step == selected_denoise_step
                                )
                                for step in range(stochastic_steps)
                            },
                        },
                    )
                # split batch into micro_batches
                train_global_batch_size = train_global_batch["prev_logprobs"].shape[0]
                assert (
                    train_global_batch_size
                    == self.cfg.actor.global_batch_size
                    // torch.distributed.get_world_size()
                )
                assert train_global_batch_size % self.cfg.actor.micro_batch_size == 0, (
                    f"{train_global_batch_size=}, {self.cfg.actor.micro_batch_size}"
                )

                train_micro_batch = split_dict_to_chunk(
                    train_global_batch,
                    train_global_batch_size // self.cfg.actor.micro_batch_size,
                )

                if not outer_step_optimizer:
                    self.optimizer.zero_grad()
                for idx, batch in enumerate(train_micro_batch):
                    micro_batch_evidence = None
                    if bit_repro_update_evidence is not None:
                        micro_batch_evidence = {
                            "epoch": int(epoch),
                            "global_batch_index": int(global_batch_index),
                            "micro_batch_index": int(idx),
                            "selected_denoise_step": (
                                None
                                if selected_denoise_step is None
                                else int(selected_denoise_step)
                            ),
                        }
                        bit_repro_update_evidence["micro_batches"].append(
                            micro_batch_evidence
                        )
                    try:
                        self.train_micro_batch(
                            micro_batch=batch,
                            metrics=epoch_metrics,
                            is_last=(idx + 1) == self.gradient_accumulation
                            and (
                                not outer_step_optimizer
                                or global_batch_index + 1 == global_batch_count
                            ),
                            selected_denoise_step=selected_denoise_step,
                            loss_divisor=(
                                global_batch_count if outer_step_optimizer else 1
                            ),
                            bit_repro_evidence=micro_batch_evidence,
                        )
                    except Exception as exc:
                        raise serializable_training_error(
                            exc,
                            rank=int(self._rank),
                            stage="train_micro_batch",
                        ) from None
                    # avoid gpu memory leak
                    train_micro_batch[idx] = None
                    del batch

                if selected_denoise_step is not None:
                    for metric_name, start in (
                        ("actor/approx_kl", approx_kl_start),
                        ("actor/clip_fraction", clip_fraction_start),
                    ):
                        batch_values = epoch_metrics.get(metric_name, ())[start:]
                        if batch_values:
                            value = torch.stack(
                                [
                                    torch.as_tensor(
                                        item,
                                        device=self.device,
                                        dtype=torch.float32,
                                    )
                                    for item in batch_values
                                ]
                            ).mean()
                            append_to_dict(
                                epoch_metrics,
                                {
                                    f"actor/denoise_step_{selected_denoise_step}_"
                                    f"{metric_name.removeprefix('actor/')}": (
                                        _host_metric_scalar(value)
                                    )
                                },
                            )

                if self.target_kl is not None:
                    batch_approx_kl = distributed_scalar_mean(
                        epoch_metrics.get("actor/approx_kl", ())[approx_kl_start:],
                        device=self.device,
                        group=self._dp_group,
                    )
                    append_to_dict(
                        epoch_metrics,
                        {
                            "actor/target_kl": self.target_kl,
                            "actor/target_kl_batch": batch_approx_kl,
                        },
                    )
                    if batch_approx_kl > self.target_kl:
                        self.optimizer.zero_grad()
                        append_to_dict(
                            epoch_metrics, {"actor/target_kl_early_stop": 1.0}
                        )
                        stopped_for_target_kl = True
                        break

                if outer_step_optimizer:
                    continue
                if bit_repro_update_evidence is not None:
                    bit_repro_update_evidence[
                        "gradient_sha256_before_optimizer_steps"
                    ].append(
                        _bounded_policy_gradient_digest(
                            self.optimizer.param_groups[0]["params"]
                        )
                    )
                if denoise_step_actor_lr_scales is None:
                    grad_norm, lr_list = self.optimizer_step()
                    base_actor_lr = lr_list[0]
                else:
                    optimizer = self.optimizer
                    base_actor_lr = optimizer.param_groups[0]["lr"]
                    optimizer.param_groups[0]["lr"] = base_actor_lr * actor_lr_scale
                    try:
                        grad_norm, lr_list = self.optimizer_step()
                    finally:
                        if self.optimizer is optimizer:
                            optimizer.param_groups[0]["lr"] = base_actor_lr
                optimizer_updates += 1
                if task2_training:
                    task2_adamw_step_evidence.append(
                        _task2_adamw_state_step(
                            self.optimizer, int(self.optimizer_steps)
                        )
                    )
                if bit_repro_update_evidence is not None:
                    bit_repro_update_evidence[
                        "parameter_sha256_after_optimizer_steps"
                    ].append(
                        _distributed_policy_parameter_digest(
                            self.optimizer.param_groups[0]["params"],
                            device=self.device,
                        )
                    )
                data = {
                    "actor/grad_norm": grad_norm,
                    "actor/lr": lr_list[0],
                    "actor/base_lr": base_actor_lr,
                }
                if selected_denoise_step is not None:
                    data[f"actor/denoise_step_{selected_denoise_step}_grad_norm"] = (
                        grad_norm
                    )
                if len(lr_list) > 1:
                    data["critic/lr"] = lr_list[1]
                if self.last_optimizer_group_grad_norms:
                    data["actor/policy_grad_norm"] = (
                        self.last_optimizer_group_grad_norms["actor"]
                    )
                    data["critic/grad_norm"] = self.last_optimizer_group_grad_norms[
                        "critic"
                    ]
                    if selected_denoise_step is not None:
                        data[
                            f"actor/denoise_step_{selected_denoise_step}_"
                            "policy_grad_norm"
                        ] = self.last_optimizer_group_grad_norms["actor"]
                        data[
                            f"critic/denoise_step_{selected_denoise_step}_grad_norm"
                        ] = self.last_optimizer_group_grad_norms["critic"]
                data.update(self._optimizer_group_clip_metric_data())
                append_to_dict(epoch_metrics, data)
            if outer_step_optimizer and not stopped_for_target_kl:
                if bit_repro_update_evidence is not None:
                    bit_repro_update_evidence[
                        "gradient_sha256_before_optimizer_steps"
                    ].append(
                        _bounded_policy_gradient_digest(
                            self.optimizer.param_groups[0]["params"]
                        )
                    )
                grad_norm, lr_list = self.optimizer_step()
                optimizer_updates += 1
                if task2_training:
                    task2_adamw_step_evidence.append(
                        _task2_adamw_state_step(
                            self.optimizer, int(self.optimizer_steps)
                        )
                    )
                if bit_repro_update_evidence is not None:
                    bit_repro_update_evidence[
                        "parameter_sha256_after_optimizer_steps"
                    ].append(
                        _distributed_policy_parameter_digest(
                            self.optimizer.param_groups[0]["params"],
                            device=self.device,
                        )
                    )
                data = {
                    "actor/grad_norm": grad_norm,
                    "actor/lr": lr_list[0],
                    "actor/base_lr": self.optimizer.param_groups[0]["lr"],
                }
                if len(lr_list) > 1:
                    data["critic/lr"] = lr_list[1]
                if self.last_optimizer_group_grad_norms:
                    data["actor/policy_grad_norm"] = (
                        self.last_optimizer_group_grad_norms["actor"]
                    )
                    data["critic/grad_norm"] = self.last_optimizer_group_grad_norms[
                        "critic"
                    ]
                data.update(self._optimizer_group_clip_metric_data())
                append_to_dict(epoch_metrics, data)
            self._merge_update_epoch_metrics(
                metrics,
                epoch_metrics,
                epoch=epoch,
            )
            if stopped_for_target_kl:
                break
        append_to_dict(
            metrics,
            {
                "actor/optimizer_updates": float(optimizer_updates),
                "actor/target_kl_early_stop": float(stopped_for_target_kl),
            },
        )
        if task2_training:
            if len(task2_adamw_step_evidence) != optimizer_updates + 1:
                raise RuntimeError("Task2 AdamW step evidence count differs")
            append_to_dict(
                metrics,
                {
                    "actor/adamw_state_step_start": float(
                        task2_adamw_step_evidence[0]
                    ),
                    "actor/adamw_state_step_first_update": float(
                        task2_adamw_step_evidence[1]
                    ),
                    "actor/adamw_state_step_final": float(
                        task2_adamw_step_evidence[-1]
                    ),
                },
            )
        if task2_parameter_sample_before is not None:
            task2_parameter_sample_after, local_elements_after = (
                _sample_policy_parameter_shards(
                    self.optimizer.param_groups[0]["params"]
                )
            )
            if local_elements_after != task2_policy_local_elements:
                raise RuntimeError(
                    "Task2 policy parameter shard size changed during update"
                )
            append_to_dict(
                metrics,
                _distributed_policy_parameter_sample_delta(
                    task2_parameter_sample_before,
                    task2_parameter_sample_after,
                    local_parameter_elements=task2_policy_local_elements,
                    device=self.device,
                ),
            )
        if prove_policy_parameter_change:
            assert policy_parameter_digest_before is not None
            policy_parameter_digest_after = _distributed_policy_parameter_digest(
                self.optimizer.param_groups[0]["params"], device=self.device
            )
            append_to_dict(
                metrics,
                {
                    "actor/policy_parameter_changed": (
                        _distributed_policy_parameter_changed(
                            policy_parameter_digest_before,
                            policy_parameter_digest_after,
                            device=self.device,
                        )
                    )
                },
            )
        # put LR scheduler step here
        self.lr_scheduler.step()
        self.optimizer.zero_grad()
        clear_memory()
        explained_variance = metrics.pop("critic/explained_variance", None)
        mean_metric_dict = {key: np.mean(value) for key, value in metrics.items()}
        if self._ppo_value_diagnostics_enabled:
            mean_metric_dict.update(self._finalize_ppo_value_diagnostics())
        if explained_variance is not None:
            (
                mean_metric_dict["critic/explained_variance"],
                mean_metric_dict["critic/explained_variance_valid_fraction"],
            ) = _distributed_finite_metric_mean(
                explained_variance,
                device=self.device,
                group=self._dp_group,
            )
        mean_metric_dict = all_reduce_dict(
            mean_metric_dict, op=torch.distributed.ReduceOp.AVG
        )
        if bit_repro_update_evidence is not None:
            bit_repro_update_evidence.update(
                {
                    "optimizer_updates": int(optimizer_updates),
                    "result_policy_version": int(self.version) + 1,
                    "rng_after_forward_backward": _torch_rng_fingerprint(
                        self.device
                    ),
                    "training_metrics": {
                        key: float(value)
                        for key, value in sorted(mean_metric_dict.items())
                        if key.startswith("actor/")
                    },
                }
            )
            output_root = Path(self.cfg.runner.logger.log_path)
            output_root.mkdir(parents=True, exist_ok=True)
            output_path = output_root / (
                "bit_repro_update_"
                f"version_{int(self.version):08d}_rank_{int(self._rank):02d}.json"
            )
            temporary_path = output_path.with_suffix(
                f".tmp-{os.getpid()}.json"
            )
            temporary_path.write_text(
                json.dumps(
                    bit_repro_update_evidence,
                    indent=2,
                    sort_keys=True,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, output_path)

        if formal_smoke_enabled:
            assert policy_parameter_digest_before is not None
            self._last_formal_smoke_update_evidence = {
                "rank": int(self._rank),
                "source_policy_version": int(self.version),
                "policy_grad_norm": float(
                    mean_metric_dict.get("actor/policy_grad_norm", float("nan"))
                ),
                "optimizer_updates": int(
                    mean_metric_dict.get("actor/optimizer_updates", 0)
                ),
                "parameter_fingerprint_before": policy_parameter_digest_before,
                "parameter_fingerprint_after": policy_parameter_digest_after,
            }

        return mean_metric_dict

    def _sample_global_batch_denoise_step(self) -> Optional[int]:
        if self.cfg.algorithm.get("denoise_step_scope", None) != "global_batch":
            return None

        stochastic_steps = _configured_stochastic_denoise_step_count(
            self.cfg.actor.model
        )
        step = torch.zeros(1, device=self.device, dtype=torch.long)
        if not torch.distributed.is_initialized() or self._rank == 0:
            step.random_(0, stochastic_steps)
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(step, src=0)
        selected = int(step.item())
        if selected not in range(stochastic_steps):
            raise RuntimeError(
                f"broadcast invalid N2 denoise step {selected}; "
                f"expected [0, {stochastic_steps})"
            )
        return selected

    def _global_batch_denoise_steps(
        self, num_global_batches: int
    ) -> list[Optional[int]]:
        if num_global_batches < 0:
            raise ValueError("num_global_batches must be nonnegative")
        if self.cfg.algorithm.get("denoise_step_scope", None) != "global_batch":
            return [None] * num_global_batches
        denoise_step_sampling = self.cfg.algorithm.get(
            "denoise_step_sampling", "random"
        )
        stochastic_steps = _configured_stochastic_denoise_step_count(
            self.cfg.actor.model
        )
        configured_order = _validated_denoise_step_order(
            self.cfg.algorithm.get("denoise_step_order", None),
            stochastic_steps,
        )
        if denoise_step_sampling == "random":
            if configured_order is not None:
                raise ValueError("denoise_step_order requires stratified sampling")
            return [
                self._sample_global_batch_denoise_step()
                for _ in range(num_global_batches)
            ]

        if configured_order is None:
            schedule = torch.arange(
                num_global_batches, device=self.device, dtype=torch.long
            ).remainder(stochastic_steps)
        else:
            repeats = (num_global_batches + stochastic_steps - 1) // stochastic_steps
            schedule = torch.tensor(
                configured_order, device=self.device, dtype=torch.long
            ).repeat(repeats)[:num_global_batches]
        if (
            configured_order is None
            and num_global_batches
            and (not torch.distributed.is_initialized() or self._rank == 0)
        ):
            schedule = schedule[torch.randperm(num_global_batches, device=self.device)]
        if torch.distributed.is_initialized():
            torch.distributed.broadcast(schedule, src=0)
        selected = [int(step) for step in schedule.tolist()]
        if any(step not in range(stochastic_steps) for step in selected):
            raise RuntimeError(
                f"broadcast invalid N2 denoise schedule {selected}; "
                f"expected steps in [0, {stochastic_steps})"
            )
        return selected

    def train_micro_batch(
        self,
        micro_batch: dict[str, torch.Tensor],
        metrics: dict[str, list[float]],
        *,
        is_last: bool,
        selected_denoise_step: Optional[int] = None,
        loss_divisor: int = 1,
        bit_repro_evidence: Optional[dict[str, object]] = None,
        replay_prefix_mode: Optional[str] = None,
        replay_output_capture: Optional[dict[str, torch.Tensor]] = None,
    ) -> None:
        micro_batch = put_tensor_device(micro_batch, self.device)
        backward_ctx = self.before_micro_batch(self.model, is_last_micro_batch=is_last)
        advantages = micro_batch["advantages"]
        prev_logprobs = micro_batch["prev_logprobs"]
        proximal_logprobs = micro_batch.get("proximal_logprobs", None)
        if (
            self.cfg.algorithm.get("recompute_logprobs", False)
            and proximal_logprobs is None
        ):
            raise RuntimeError(
                "recompute_logprobs=true requires proximal log-probs before training"
            )
        returns = micro_batch.get("returns", None)
        prev_values = micro_batch.get("prev_values", None)
        loss_mask = micro_batch.get("loss_mask", None)
        loss_mask_sum = micro_batch.get("loss_mask_sum", None)
        empty_actor_micro_batch = (
            self.cfg.algorithm.loss_type in {"actor", "decoupled_actor"}
            and loss_mask is not None
            and not bool(loss_mask.any().item())
        )
        forward_inputs = micro_batch.get("forward_inputs", None)
        reference_logprobs = micro_batch.get("reference_logprobs")
        if self.kl_beta > 0 and reference_logprobs is None:
            raise RuntimeError("embodied reference KL requires reference_logprobs")

        model_type = SupportedModel(self.cfg.actor.model.model_type)
        kwargs = {}
        if model_type in [
            SupportedModel.OPENVLA,
            SupportedModel.OPENVLA_OFT,
        ]:
            kwargs["temperature"] = self.cfg.rollout.sampling_params.temperature_train
            kwargs["top_k"] = self.cfg.rollout.sampling_params.top_k
        elif model_type in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.GR00T_N2,
            SupportedModel.COSMOS3,
            SupportedModel.ABOT_M0,
        ]:
            kwargs["prev_logprobs"] = prev_logprobs
            if model_type in {
                SupportedModel.GR00T_N2,
                SupportedModel.COSMOS3,
            }:
                kwargs["k_ratio_mode"] = self.cfg.algorithm.get("k_ratio_mode", None)
                if selected_denoise_step is not None:
                    kwargs["selected_denoise_step"] = selected_denoise_step
                elif (
                    self.cfg.algorithm.get("denoise_step_scope", None) == "global_batch"
                ):
                    raise RuntimeError(
                        "global_batch denoise-step scope requires one shared step"
                    )
                if replay_prefix_mode is not None:
                    if model_type != SupportedModel.COSMOS3:
                        raise ValueError(
                            "replay_prefix_mode is only supported by Cosmos3"
                        )
                    kwargs["replay_prefix_mode"] = replay_prefix_mode

        compute_values = self.cfg.algorithm.adv_type == "gae"
        with self.amp_context:
            output_dict = self.model(
                forward_inputs=forward_inputs,
                compute_logprobs=True,
                compute_entropy=(
                    self.cfg.algorithm.entropy_bonus > 0
                    or _is_task2_imagined_config(self.cfg)
                ),
                compute_values=compute_values,
                use_cache=False,
                **kwargs,
            )
        if replay_output_capture is not None:
            replay_output_capture.update(
                {
                    key: output_dict[key].detach().float().cpu()
                    for key in ("logprobs", "prev_logprobs")
                }
            )
        if bit_repro_evidence is not None:
            loss_relevant_output = {
                key: output_dict.get(key)
                for key in ("entropy", "logprobs", "prev_logprobs", "values")
                if key in output_dict
            }
            bit_repro_evidence["loss_relevant_output_sha256"] = (
                _bounded_nested_tensor_digest(loss_relevant_output)
            )

        if compute_values and getattr(self, "_ppo_value_diagnostics_enabled", False):
            self._record_ppo_value_diagnostic_batch(
                output_values=output_dict["values"],
                returns=returns,
                previous_values=prev_values,
                loss_mask=loss_mask,
                forward_inputs=forward_inputs,
            )

        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.GR00T_N2,
            SupportedModel.COSMOS3,
            SupportedModel.ABOT_M0,
        ]:
            prev_logprobs = output_dict["prev_logprobs"]

        loss_kwargs = {
            "loss_type": self.cfg.algorithm.loss_type,
            "logprob_type": self.cfg.algorithm.logprob_type,
            "reward_type": self.cfg.algorithm.reward_type,
            "single_action_dim": self.cfg.actor.model.get(
                "logprob_action_dim",
                self.cfg.actor.model.get("action_dim", 7),
            ),
            "logprobs": output_dict["logprobs"],
            "values": output_dict.get("values", None),
            "old_logprobs": prev_logprobs,
            "proximal_logprobs": proximal_logprobs,
            "advantages": advantages,
            "returns": returns,
            "prev_values": prev_values,
            "clip_ratio_high": self.cfg.algorithm.clip_ratio_high,
            "clip_ratio_low": self.cfg.algorithm.clip_ratio_low,
            "value_clip": self.cfg.algorithm.get("value_clip", None),
            "huber_delta": self.cfg.algorithm.get("huber_delta", None),
            "value_loss_coef": self.cfg.algorithm.get("value_loss_coef", 1.0),
            "loss_mask": loss_mask,
            "loss_mask_sum": loss_mask_sum,
            "max_episode_steps": self.cfg.env.train.max_episode_steps,
            "task_type": self.cfg.runner.task_type,
            "critic_warmup": self.optimizer_steps < self.critic_warmup_steps,
            "k_ratio_mode": self.cfg.algorithm.get("k_ratio_mode", None),
            "use_behavior_importance": self.cfg.algorithm.get(
                "use_behavior_importance", True
            ),
            "allow_empty_grpo_micro_batch": empty_actor_micro_batch,
        }

        if SupportedModel(self.cfg.actor.model.model_type) in [
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.GR00T_N2,
            SupportedModel.COSMOS3,
        ]:
            loss_kwargs["clip_ratio_c"] = self.cfg.algorithm.get("clip_ratio_c", 3.0)
            if self.cfg.algorithm.get("clip_log_ratio_min") is not None:
                loss_kwargs["clip_log_ratio_min"] = (
                    self.cfg.algorithm.clip_log_ratio_min
                )
            if self.cfg.algorithm.get("clip_log_ratio_max") is not None:
                loss_kwargs["clip_log_ratio_max"] = (
                    self.cfg.algorithm.clip_log_ratio_max
                )

        loss, metrics_data = policy_loss(**loss_kwargs)
        reference_kl_loss = torch.tensor(
            0.0, device=Worker.torch_platform.current_device()
        )
        if reference_logprobs is not None and not empty_actor_micro_batch:
            reference_kl_loss = embodied_reference_kl_loss(
                output_dict["logprobs"],
                reference_logprobs,
                loss_mask,
                self.kl_penalty_type,
            )
            loss = loss + self.kl_beta * reference_kl_loss
        metrics_data["actor/reference_kl_loss"] = reference_kl_loss.detach().item()
        metrics_data["actor/reference_kl_beta"] = self.kl_beta
        entropy_loss = torch.tensor(0.0, device=Worker.torch_platform.current_device())
        if (
            self.cfg.algorithm.entropy_bonus > 0
            and not loss_kwargs["critic_warmup"]
            and not empty_actor_micro_batch
        ):
            entropy = output_dict["entropy"]
            entropy = reshape_entropy(
                entropy,
                entropy_type=self.cfg.algorithm.entropy_type,
                action_dim=self.cfg.actor.model.get("action_dim", 7),
                batch_size=output_dict["logprobs"].shape[0],
            )
            entropy_loss = masked_mean(entropy, mask=loss_mask)
            loss -= self.cfg.algorithm.entropy_bonus * entropy_loss
        metrics_data["actor/entropy_loss"] = entropy_loss.detach().item()
        if _is_task2_imagined_config(self.cfg):
            if "entropy" not in output_dict:
                raise RuntimeError("Task2 policy omitted requested entropy diagnostic")
            diagnostic_entropy = reshape_entropy(
                output_dict["entropy"],
                entropy_type=self.cfg.algorithm.entropy_type,
                action_dim=self.cfg.actor.model.get("action_dim", 7),
                batch_size=output_dict["logprobs"].shape[0],
            )
            metrics_data["actor/entropy_mean"] = masked_mean(
                diagnostic_entropy.detach(), mask=loss_mask
            ).item()

        if self.enable_sft_co_train:
            self._train_sft_epoch(metrics_data, loss)

        if self.cfg.algorithm.get("fail_on_nonfinite_update", False) and not bool(
            torch.isfinite(loss).all()
        ):
            raise FloatingPointError("non-finite policy loss detected before backward")

        if bit_repro_evidence is not None:
            bit_repro_evidence["loss_sha256_before_scale"] = _tensor_digest(
                loss.detach()
            )
        loss /= self.gradient_accumulation * loss_divisor
        if bit_repro_evidence is not None:
            bit_repro_evidence["loss_sha256_after_scale"] = _tensor_digest(
                loss.detach()
            )
        with backward_ctx:
            self.grad_scaler.scale(loss).backward()

        metrics_data["actor/total_loss"] = loss.detach().item()
        append_to_dict(metrics, metrics_data)

    def set_global_step(self, global_step: int) -> None:
        """
        Set the global step for the model, if needed.
        """
        self.version = global_step
        self._reset_node_refill_state()
        if hasattr(self.model, "set_global_step"):
            self.model.set_global_step(global_step)

    def finish_global_batch(self, metrics: dict[str, list[float]]) -> None:
        self.torch_platform.empty_cache()
        grad_norm, lr_list = self.optimizer_step()
        self.optimizer.zero_grad()
        metric_data = {
            "actor/grad_norm": grad_norm,
            "actor/lr": lr_list[0],
        }
        if len(lr_list) > 1:
            metric_data["critic/lr"] = lr_list[1]
        if self.last_optimizer_group_grad_norms:
            metric_data["actor/policy_grad_norm"] = (
                self.last_optimizer_group_grad_norms["actor"]
            )
            metric_data["critic/grad_norm"] = self.last_optimizer_group_grad_norms[
                "critic"
            ]
        metric_data.update(self._optimizer_group_clip_metric_data())
        append_to_dict(metrics, metric_data)
