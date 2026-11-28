"""Fixed-batch one-update parity probe for N2 FullShard and HSDP."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any

import torch
from omegaconf import DictConfig

from rlinf.config import torch_dtype_from_precision
from rlinf.hybrid_engines.fsdp.utils import to_local_if_dtensor
from rlinf.utils.embodied_on_policy import (
    N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
    fingerprint_n2_execution_config,
    fingerprint_named_state,
    fingerprint_vae_scale,
    n2_stochastic_denoise_step_count,
)
from rlinf.utils.fsdp_actor_restore_probe import (
    assert_same_dcp_inventory,
    inspect_actor_dcp,
    verify_runtime_components,
)
from rlinf.utils.nested_dict_process import (
    put_tensor_device,
    split_dict_to_chunk,
)
from rlinf.utils.utils import get_rng_state
from rlinf.workers.actor.fsdp_actor_worker import (
    EmbodiedFSDPActor,
    _denoise_step_actor_lr_scale,
    process_nested_dict_for_train,
)


def _tensor_report(value: torch.Tensor) -> dict[str, Any]:
    tensor = value.detach().float().cpu().contiguous()
    flat = tensor.reshape(-1)
    if not flat.numel() or not torch.isfinite(flat).all():
        raise RuntimeError("parity probe output must be nonempty and finite")
    indices = tuple(
        dict.fromkeys(
            (
                0,
                flat.numel() // 4,
                flat.numel() // 2,
                3 * flat.numel() // 4,
                flat.numel() - 1,
            )
        )
    )
    return {
        "shape": list(tensor.shape),
        "sum": float(flat.double().sum().item()),
        "square_sum": float(flat.double().square().sum().item()),
        "abs_max": float(flat.abs().max().item()),
        "sample_indices": list(indices),
        "samples": [float(item) for item in flat[list(indices)].tolist()],
    }


def _fingerprint_full_state(
    state_dict: Mapping[str, Any],
    *,
    transport_dtype: torch.dtype,
    hash_contents: bool,
) -> dict[str, Any] | None:
    digest = hashlib.sha256() if hash_contents else None
    manifest_digest = hashlib.sha256() if hash_contents else None
    tensor_sha256: dict[str, str] = {}
    key_count = 0
    total_bytes = 0
    for name in sorted(state_dict):
        value = state_dict[name]
        if hasattr(value, "full_tensor"):
            value = value.full_tensor()
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"rollout state value is not a tensor: {name}")
        tensor = value.detach().to(dtype=transport_dtype).contiguous()
        record = {
            "name": name,
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
            "num_bytes": tensor.numel() * tensor.element_size(),
        }
        record_bytes = json.dumps(
            record, sort_keys=True, separators=(",", ":")
        ).encode()
        key_count += 1
        total_bytes += int(record["num_bytes"])
        if hash_contents:
            assert digest is not None and manifest_digest is not None
            tensor_digest = hashlib.sha256()
            digest.update(record_bytes)
            manifest_digest.update(record_bytes)
            byte_tensor = tensor.view(torch.uint8).reshape(-1)
            for start in range(0, byte_tensor.numel(), 8 * 1024 * 1024):
                stop = min(start + 8 * 1024 * 1024, byte_tensor.numel())
                payload = byte_tensor[start:stop].cpu().numpy().tobytes()
                digest.update(payload)
                tensor_digest.update(payload)
            tensor_sha256[name] = tensor_digest.hexdigest()
        del tensor

    if not hash_contents:
        return None
    assert digest is not None and manifest_digest is not None
    return {
        "state_sha256": digest.hexdigest(),
        "manifest_sha256": manifest_digest.hexdigest(),
        "key_count": key_count,
        "total_bytes": total_bytes,
        "transport_dtype": str(transport_dtype),
        "tensor_sha256": tensor_sha256,
    }


class N2ShardingParityProbe(EmbodiedFSDPActor):
    """Restore a complete DCP and apply one update to a fixed rollout batch."""

    def __init__(self, cfg: DictConfig, source_receipt: dict[str, Any]):
        self._restore_source_receipt = source_receipt
        super().__init__(cfg)

    def restore_checkpoint(self, load_path: str) -> dict[str, Any]:
        local_receipt = inspect_actor_dcp(
            load_path, expected_shards=32, load_source_values=False
        )
        assert_same_dcp_inventory(self._restore_source_receipt, local_receipt)
        super().load_checkpoint(load_path)
        rng_state = get_rng_state()

        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_state_dict,
        )

        model_state, optimizer_state = get_state_dict(
            model=self.model,
            optimizers=self.optimizer,
            options=StateDictOptions(full_state_dict=False, cpu_offload=False),
        )
        components = verify_runtime_components(
            self._restore_source_receipt,
            model_state=model_state,
            optimizer_state=optimizer_state,
            scheduler_state=self.lr_scheduler.state_dict(),
            rng_state=rng_state,
            gather_device=next(self.model.parameters()).device,
            rank=int(self._rank),
        )
        return {
            "rank": int(self._rank),
            "mesh_shape": list(self._device_mesh.mesh.shape),
            "mesh_names": list(self._device_mesh.mesh_dim_names),
            "components": components,
            "transport_fingerprint": self._transport_fingerprint(),
            "full_transport_fingerprint": self._full_transport_fingerprint(),
        }

    def load_training_capsule(
        self,
        root: str,
        *,
        expected_sha256: str | dict[str, str],
    ) -> dict[str, Any]:
        loaded = self.load_preupdate_capsule(
            root,
            expected_sha256=expected_sha256,
        )
        batch = self._preupdate_capsule_batch
        required = {
            "prev_logprobs",
            "prev_values",
            "rewards",
            "dones",
            "terminations",
            "forward_inputs",
        }
        missing = sorted(required - set(batch or {}))
        if missing:
            raise RuntimeError(f"training capsule is missing fields: {missing}")
        self.rollout_batch = batch
        return loaded

    def _transport_fingerprint(self) -> dict[str, Any]:
        state_dict = self.get_rollout_state_dict()
        fingerprint = fingerprint_named_state(
            state_dict,
            N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
            transport_dtype=torch_dtype_from_precision(
                self.cfg.rollout.model.precision
            ),
        )
        fingerprint.update(fingerprint_vae_scale(self.model))
        fingerprint.update(fingerprint_n2_execution_config(self.model))
        return fingerprint

    def _full_transport_fingerprint(self) -> dict[str, Any] | None:
        fsdp_group = self._device_mesh["fsdp"].get_group()
        is_shard_leader = torch.distributed.get_rank(group=fsdp_group) == 0
        fingerprint = _fingerprint_full_state(
            self.get_rollout_state_dict(),
            transport_dtype=torch_dtype_from_precision(
                self.cfg.rollout.model.precision
            ),
            hash_contents=is_shard_leader,
        )
        if fingerprint is not None:
            fingerprint.update(fingerprint_vae_scale(self.model))
            fingerprint.update(fingerprint_n2_execution_config(self.model))
        return fingerprint

    def _parameter_snapshot(self) -> list[list[torch.Tensor]]:
        return [
            [
                to_local_if_dtensor(parameter.detach()).cpu().clone()
                for parameter in group["params"]
            ]
            for group in self.optimizer.param_groups
        ]

    def _parameter_delta_report(
        self, before: list[list[torch.Tensor]]
    ) -> list[dict[str, float]]:
        reports = []
        reduction_group = getattr(self, "_optimizer_grad_norm_group", self._dp_group)
        for group, group_before in zip(
            self.optimizer.param_groups, before, strict=True
        ):
            local_square_sum = torch.zeros((), device=self.device, dtype=torch.float64)
            local_abs_max = torch.zeros((), device=self.device, dtype=torch.float32)
            for parameter, previous in zip(group["params"], group_before, strict=True):
                current = to_local_if_dtensor(parameter.detach()).reshape(-1)
                previous = previous.reshape(-1)
                if current.numel() != previous.numel():
                    raise RuntimeError("parameter shard changed shape during update")
                for start in range(0, current.numel(), 1 << 20):
                    stop = min(start + (1 << 20), current.numel())
                    delta = current[start:stop].float() - previous[start:stop].to(
                        device=current.device, dtype=torch.float32
                    )
                    local_square_sum += delta.double().square().sum()
                    local_abs_max = torch.maximum(local_abs_max, delta.abs().max())
            if reduction_group is not None:
                torch.distributed.all_reduce(
                    local_square_sum,
                    op=torch.distributed.ReduceOp.SUM,
                    group=reduction_group,
                )
                torch.distributed.all_reduce(
                    local_abs_max,
                    op=torch.distributed.ReduceOp.MAX,
                    group=reduction_group,
                )
            reports.append(
                {
                    "l2_norm": math.sqrt(float(local_square_sum.item())),
                    "abs_max": float(local_abs_max.item()),
                }
            )
        return reports

    @torch.no_grad()
    def _forward_report(
        self,
        micro_batches: list[dict[str, Any]],
        *,
        selected_denoise_step: int,
    ) -> dict[str, Any]:
        logprobs = []
        old_logprobs = []
        values = []
        for batch in micro_batches:
            batch = put_tensor_device(batch, self.device)
            with self.amp_context:
                output = self.model(
                    forward_inputs=batch["forward_inputs"],
                    prev_logprobs=batch["prev_logprobs"],
                    compute_logprobs=True,
                    compute_entropy=False,
                    compute_values=True,
                    use_cache=False,
                    k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode"),
                    selected_denoise_step=selected_denoise_step,
                )
            logprobs.append(output["logprobs"].detach().cpu())
            old_logprobs.append(output["prev_logprobs"].detach().cpu())
            values.append(output["values"].detach().cpu())

        logprobs = torch.cat(logprobs)
        old_logprobs = torch.cat(old_logprobs)
        values = torch.cat(values)
        return {
            "logprobs": _tensor_report(logprobs),
            "old_logprobs": _tensor_report(old_logprobs),
            "values": _tensor_report(values),
            "copyprob_abs_max": float(
                (logprobs.float() - old_logprobs.float()).abs().max().item()
            ),
        }

    def run_one_update(self) -> dict[str, Any]:
        if self.rollout_batch is None:
            raise RuntimeError("parity probe requires a training capsule")
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)
        self.model.train()

        self.compute_advantages_and_returns()
        rollout_size = (
            self.rollout_batch["prev_logprobs"].shape[0]
            * self.rollout_batch["prev_logprobs"].shape[1]
        )
        generator = torch.Generator().manual_seed(
            int(self.cfg.actor.seed) + int(self._rank)
        )
        shuffled = process_nested_dict_for_train(
            self.rollout_batch,
            torch.randperm(rollout_size, generator=generator),
        )
        rollout_size = int(shuffled["prev_logprobs"].shape[0])
        batch_size_per_rank = int(self.cfg.actor.global_batch_size) // int(
            self._world_size
        )
        global_batches = split_dict_to_chunk(
            shuffled, rollout_size // batch_size_per_rank
        )
        selected_steps = self._global_batch_denoise_steps(len(global_batches))
        selected_step = selected_steps[0]
        if selected_step is None:
            raise RuntimeError("parity probe requires a shared denoise step")
        first_batch = global_batches[0]
        micro_batches = split_dict_to_chunk(
            first_batch,
            batch_size_per_rank // int(self.cfg.actor.micro_batch_size),
        )
        if len(micro_batches) != int(self.gradient_accumulation):
            raise RuntimeError("parity probe micro-batch accumulation mismatch")

        initial_fingerprint = self._transport_fingerprint()
        initial_full_fingerprint = self._full_transport_fingerprint()
        forward = self._forward_report(
            micro_batches,
            selected_denoise_step=int(selected_step),
        )
        before = self._parameter_snapshot()
        metrics: dict[str, list[float]] = {}
        self.optimizer.zero_grad()
        for index, batch in enumerate(micro_batches):
            self.train_micro_batch(
                batch,
                metrics,
                is_last=index + 1 == len(micro_batches),
                selected_denoise_step=int(selected_step),
            )

        base_actor_lr = float(self.optimizer.param_groups[0]["lr"])
        actor_lr_scale = _denoise_step_actor_lr_scale(
            self.cfg.algorithm.get("denoise_step_actor_lr_scales"),
            int(selected_step),
            n2_stochastic_denoise_step_count(
                int(self.cfg.actor.model.get("num_steps", 4)),
                self.cfg.actor.model.rl_head_config.get("noise_method"),
            ),
        )
        self.optimizer.param_groups[0]["lr"] = base_actor_lr * actor_lr_scale
        try:
            total_grad_norm, learning_rates = self.optimizer_step()
        finally:
            self.optimizer.param_groups[0]["lr"] = base_actor_lr
        parameter_delta = self._parameter_delta_report(before)
        self.optimizer.zero_grad()
        updated_fingerprint = self._transport_fingerprint()
        updated_full_fingerprint = self._full_transport_fingerprint()

        return {
            "rank": int(self._rank),
            "hostname": os.uname().nodename,
            "mesh_shape": list(self._device_mesh.mesh.shape),
            "mesh_names": list(self._device_mesh.mesh_dim_names),
            "selected_denoise_step": int(selected_step),
            "actor_lr_scale": float(actor_lr_scale),
            "learning_rates": [float(value) for value in learning_rates],
            "forward": forward,
            "group_clip": self.last_optimizer_group_clip_stats,
            "total_raw_grad_norm": float(total_grad_norm),
            "parameter_delta": parameter_delta,
            "initial_transport_fingerprint": initial_fingerprint,
            "updated_transport_fingerprint": updated_fingerprint,
            "initial_full_transport_fingerprint": initial_full_fingerprint,
            "updated_full_transport_fingerprint": updated_full_fingerprint,
        }
