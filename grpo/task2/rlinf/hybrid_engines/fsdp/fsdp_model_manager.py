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

import math
import os
import traceback
import warnings
from typing import ContextManager, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.tensor import DTensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import AutoConfig, AutoModelForCausalLM

try:  # transformers<5
    from transformers import AutoModelForVision2Seq
except ImportError:  # transformers>=5 renamed Vision2Seq -> ImageTextToText
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq

from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.tokenizers import hf_tokenizer
from rlinf.hybrid_engines.fsdp import (
    FSDP,
    FSDPModule,
)
from rlinf.hybrid_engines.fsdp.strategy.base import FSDPStrategyBase
from rlinf.hybrid_engines.fsdp.utils import (
    clip_grad_groups_by_global_norm_,
    create_device_mesh,
    get_grad_norm,
    get_lr_scheduler,
)
from rlinf.scheduler import Worker
from rlinf.utils.logging import get_logger
from rlinf.utils.utils import (
    collect_param_names_need_sync,
    warmup_optimizer_state,
)

warnings.filterwarnings(
    "ignore",
    message=".*NO_SHARD.*full_state_dict.*",
    category=UserWarning,
)

_ASYNC_CHECKPOINT_ERROR_MESSAGE_LIMIT = 8 * 1024
_ASYNC_CHECKPOINT_ERROR_TRACEBACK_LIMIT = 16 * 1024


def _bounded_async_checkpoint_error(error: BaseException) -> dict[str, str]:
    """Convert a background writer failure to bounded Ray-safe strings."""

    error_type = type(error).__name__
    try:
        error_message = str(error)
    except BaseException as formatting_error:
        error_message = (
            f"<failed to format {error_type}: "
            f"{type(formatting_error).__name__}>"
        )
    try:
        error_traceback = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
    except BaseException as formatting_error:
        error_traceback = (
            f"<failed to format {error_type} traceback: "
            f"{type(formatting_error).__name__}>"
        )
    return {
        "error_type": error_type,
        "error_message": error_message[:_ASYNC_CHECKPOINT_ERROR_MESSAGE_LIMIT],
        "error_traceback": error_traceback[
            :_ASYNC_CHECKPOINT_ERROR_TRACEBACK_LIMIT
        ],
    }


class FSDPModelManager:
    """
    FSDP Model Manager for RL training
    """

    def __init__(self, cfg: DictConfig, world_size: int, rank: int) -> None:
        """
        Initialize FSDP Model Manager.

        Args:
            cfg: actor config in yaml file.
            world_size: total number of FSDP actor processes.
        """
        self._cfg = cfg
        self._logger = get_logger()
        self.torch_dtype = torch_dtype_from_precision(self._cfg.model.precision)
        if self.torch_dtype != torch.float32:
            self._logger.warning(
                "Provided there is sufficient GPU memory, "
                "set the actor.model.precision parameter to fp32 "
                "to allow the optimizer to run in fp32 for better convergence. "
                "Meanwhile, setting mixed_precision.param_dtype to 16-bit dtype "
                "can help maximize speed, as it will automatically "
                "convert fp32 to fp16 during operator execution."
            )

        self.optimizer_steps = 0
        self.critic_warmup_steps = 0
        self.last_optimizer_group_grad_norms: dict[str, float] = {}
        self.last_optimizer_group_clip_stats: dict[str, dict[str, float]] = {}
        if self._cfg.get("optim", {}).get(
            "critic_warmup_steps", None
        ) and self._cfg.model.get("add_value_head", False):
            self.critic_warmup_steps = self._cfg.optim.critic_warmup_steps
        self.store_requires_grad_param_name = []

        if cfg.get("tokenizer", {}).get("tokenizer_model", None) is not None:
            self.tokenizer = hf_tokenizer(cfg.tokenizer.tokenizer_model)

        sharding_strategy = str(self._cfg.fsdp_config.sharding_strategy).lower()
        fsdp_size = int(self._cfg.fsdp_config.get("fsdp_size", -1))
        self._device_mesh = create_device_mesh(
            world_size,
            sharding_strategy=sharding_strategy,
            fsdp_size=fsdp_size,
        )
        # HSDP gradients are replicated across ``ddp`` and partitioned across
        # ``fsdp``. Gradient-norm reduction must therefore cover the shard group
        # exactly once, not multiply the norm by the replica count.
        self._dp_group = (
            self._device_mesh["fsdp"].get_group()
            if "ddp" in self._device_mesh.mesh_dim_names
            else None
        )
        self._optimizer_grad_norm_group = self._dp_group
        if sharding_strategy in {"full_shard", "shard_grad_op"}:
            self._optimizer_grad_norm_group = torch.distributed.group.WORLD

        self._logger.info(
            "[FSDP] device mesh shape=%s names=%s sharding_strategy=%s",
            tuple(self._device_mesh.mesh.shape),
            tuple(self._device_mesh.mesh_dim_names),
            sharding_strategy,
        )

        self._strategy = FSDPStrategyBase.create(
            self._cfg, world_size, self._dp_group, self._logger
        )
        self.amp_context = self._create_amp_context()

        Worker.torch_platform.set_device(int(os.environ["LOCAL_RANK"]))
        self.device = Worker.torch_platform.current_device()

        self.is_weight_offloaded = False
        self.is_optimizer_offloaded = False
        self._async_checkpoint_handle = None
        self._async_checkpoint_step: int | None = None
        self._async_checkpoint_failure: dict[str, str] | None = None

        # Bucket capacity for weight sync (in bytes), default 128MB
        self.bucket_capacity = cfg.get("sync_bucket_capacity", 128 * 1024 * 1024)

        self.param_names_need_sync: list[str] = None

    def _create_amp_context(self) -> ContextManager:
        """
        Create AMP context manager based on configuration.

        Returns:
            A context manager for automatic mixed precision (AMP) if enabled,
            otherwise a null context manager.
        """
        from contextlib import nullcontext

        if not self._cfg.fsdp_config.amp_autocast.enabled:
            self._logger.info("[FSDP] AMP is disabled.")
            return nullcontext()

        precision = torch_dtype_from_precision(
            self._cfg.fsdp_config.amp_autocast.precision
        )

        self._logger.info(f"[FSDP] AMP is enabled with precision: {precision}.")

        return torch.amp.autocast(device_type="cuda", dtype=precision)

    def model_provider_func(self) -> torch.nn.Module:
        """
        Initialize model used by FSDP actor

        Returns:
            model: the initialized model.
        """
        cfg = self._cfg
        use_gptq = cfg.model.get("gptq_model", False)
        load_in_8bit = cfg.model.get("load_in_8bit", False)

        use_triton = cfg.get("use_triton", True)

        assert Worker.torch_platform.is_available(), (
            f"Accelerator type {Worker.torch_device_type} is not available."
        )
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device = torch.device(f"{Worker.torch_device_type}:{local_rank}")

        model_config = AutoConfig.from_pretrained(
            cfg.model.model_path,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )

        if use_gptq:
            from auto_gptq import AutoGPTQForCausalLM  # type: ignore[import-not-found]

            model_wrapper = AutoGPTQForCausalLM.from_quantized(
                cfg.model.model_path,
                device=device,
                use_triton=use_triton,
            )
            model = model_wrapper.model
        elif load_in_8bit:
            model = AutoModelForCausalLM.from_pretrained(
                cfg.model.model_path,
                config=model_config,
                load_in_8bit=True,
            )
        else:
            if type(model_config) in AutoModelForVision2Seq._model_mapping.keys():
                auto_model_class = AutoModelForVision2Seq
            else:
                auto_model_class = AutoModelForCausalLM

            model = auto_model_class.from_pretrained(
                cfg.model.model_path,
                torch_dtype=self.torch_dtype,
                config=model_config,
                trust_remote_code=True,
            )

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if cfg.fsdp_config.use_liger_kernel:
            self._optimize_with_liger_kernel(model)

        return model

    def _optimize_with_liger_kernel(self, model: torch.nn.Module) -> None:
        """
        Replace model modules with liger-kernel optimized modules.

        Args:
            model: the model to be optimized.
        """
        if self._cfg.model.get("gptq_model", False) or self._cfg.model.get(
            "load_in_8bit", False
        ):
            self._logger.info(
                "[FSDP] Skip using liger-kernel optimized modules for GPTQ/8bit models."
            )
            return
        try:
            from liger_kernel.transformers import (
                apply_liger_kernel_to_qwen2,
                apply_liger_kernel_to_qwen2_5_vl,
                apply_liger_kernel_to_qwen3_moe,
                apply_liger_kernel_to_qwen3_vl,
                apply_liger_kernel_to_qwen3_vl_moe,
            )

            LIGER_COMMON_KWARGS = {
                "rope": True,
                "rms_norm": True,
                "swiglu": True,
                "fused_linear_cross_entropy": True,
            }

            _liger_func_by_model = {
                SupportedModel.QWEN2_5: apply_liger_kernel_to_qwen2,
                SupportedModel.QWEN2_5_VL: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN2_5_VL_SFT: apply_liger_kernel_to_qwen2_5_vl,
                SupportedModel.QWEN3_VL_SFT: apply_liger_kernel_to_qwen3_vl,
                SupportedModel.QWEN3_MOE: apply_liger_kernel_to_qwen3_moe,
                SupportedModel.QWEN3_VL_MOE_SFT: apply_liger_kernel_to_qwen3_vl_moe,
            }

            MODEL_LIGER_KERNEL_APPLY_FUNC = {
                model_type: (apply_fn, dict(LIGER_COMMON_KWARGS))
                for model_type, apply_fn in _liger_func_by_model.items()
            }

            model_type = SupportedModel(self._cfg.model.get("model_type", "").lower())
            if model_type in MODEL_LIGER_KERNEL_APPLY_FUNC:
                apply_func, apply_kwargs = MODEL_LIGER_KERNEL_APPLY_FUNC[model_type]
                apply_func(
                    model=model,
                    **apply_kwargs,
                )
                self._logger.info(
                    f"[FSDP] Applied liger-kernel optimizations for model_type: {model_type.value}, used kwargs: {apply_kwargs}"
                )
            else:
                self._logger.info(
                    f"[FSDP] No liger-kernel optimizations applied for model_type: {model_type.value}"
                )
                return
        except Exception as e:
            self._logger.warning(f"[FSDP] Liger kernels not applied: {e}")

    def setup_model_and_optimizer(self) -> None:
        """
        Setup model, lr_scheduler, optimizer and grad_scaler.
        """
        module = self.model_provider_func()

        # Enable gradient checkpointing if configured
        if self._cfg.fsdp_config.get("gradient_checkpointing", False):
            use_reentrant = self._cfg.fsdp_config.get(
                "gradient_checkpointing_use_reentrant", True
            )
            self._logger.info(
                f"[FSDP] Enabling gradient checkpointing with use_reentrant={use_reentrant}"
            )
            if use_reentrant:
                # use_reentrant=True is the default for HuggingFace models.
                # We pass no arguments to stay compatible with openpi's
                # PI0Pytorch.gradient_checkpointing_enable, which takes none.
                module.gradient_checkpointing_enable()
            else:
                module.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": use_reentrant}
                )
        else:
            disable_gradient_checkpointing = getattr(
                module, "gradient_checkpointing_disable", None
            )
            if callable(disable_gradient_checkpointing):
                disable_gradient_checkpointing()
            self._logger.info("[FSDP] Gradient checkpointing is disabled")

        # here record the original trainable parameters' names before FSDP wrapping
        # persist buffers' names are also recorded, which will be used for weight syncing.
        self.param_names_need_sync = collect_param_names_need_sync(module)

        # build model, optimizer, lr_scheduler, grad_scaler
        self.model = self._strategy.wrap_model(
            model=module, device_mesh=self._device_mesh
        )
        self.optimizer = self.build_optimizer(
            model=self.model, enable_critic_warmup=self.critic_warmup_steps > 0
        )

        self.lr_scheduler = self.build_lr_scheduler(
            optimizer=self.optimizer, optim_config=self._cfg.optim
        )

        assert self._cfg.fsdp_config.get("grad_scaler") is not None, (
            "fsdp_config.grad_scaler must be initialized before this step."
        )

        kwargs = {}
        for key in ["init_scale", "growth_interval"]:
            value = self._cfg.fsdp_config.grad_scaler.get(key, None)
            if value is not None:
                kwargs[key] = value
        self.grad_scaler = self.build_grad_scaler(
            self._cfg.fsdp_config.grad_scaler.get("enabled", False), **kwargs
        )

    def get_model_state_dict(self, cpu_offload: bool, full_state_dict: bool) -> dict:
        """
        Get the model state dict according to the specified options.

        Args:
            - cpu_offload (bool): Whether returned state_dict's value will be offloaded to CPU
                If true, will be copied to CPU memory, or just keep a reference to the original GPU tensor.
            - full_state_dict (bool): Whether to get the full state dict.

        Returns:
            - dict: The state dict of the FSDP wrapped model according to the specified options
        """
        state_dict = self._strategy.get_model_state_dict(
            self.model, cpu_offload, full_state_dict
        )
        return state_dict

    def load_checkpoint(self, load_path: str) -> None:
        """
        Load checkpoint from local path.

        Args:
            load_path: the directory to load checkpoint.
        """
        if self.is_weight_offloaded:
            self.load_param_and_grad(self.device)
            self.is_weight_offloaded = False
        if self.is_optimizer_offloaded:
            self.load_optimizer(self.device)
            self.is_optimizer_offloaded = False

        self._strategy.load_checkpoint(
            self.model,
            self.optimizer,
            self.lr_scheduler,
            load_path,
            allow_rank_local_rng_subset=bool(
                self._cfg.fsdp_config.get(
                    "allow_rank_local_rng_subset_on_resume", False
                )
            ),
            allow_optimizer_fqn_fsdp_wrapper_remap=bool(
                self._cfg.fsdp_config.get(
                    "allow_optimizer_fqn_fsdp_wrapper_remap_on_resume", False
                )
            ),
        )

    def save_checkpoint(self, save_path: str, step: int = 0) -> None:
        """
        Save checkpoint to local path.
        Every rank will save its own model and optim shard.

        Args:
            save_path: the directory to save checkpoint.
        """
        restore_weight_offload = self.is_weight_offloaded
        restore_optimizer_offload = self.is_optimizer_offloaded

        if restore_weight_offload:
            self.load_param_and_grad(self.device)
        if restore_optimizer_offload:
            self.load_optimizer(self.device)

        self._strategy.save_checkpoint(
            self.model,
            self.optimizer,
            self.lr_scheduler,
            save_path,
            save_full_model_weights=self._cfg.fsdp_config.get(
                "save_full_model_weights", True
            ),
        )

        if restore_weight_offload:
            self.offload_param_and_grad()
        if restore_optimizer_offload:
            self.offload_optimizer()

    def start_async_checkpoint(
        self,
        save_path: str,
        step: int,
        *,
        prevalidated_empty: bool = False,
    ) -> dict:
        """Stage a full-resume checkpoint and continue its S3 writes asynchronously."""

        rank = torch.distributed.get_rank()
        existing_failure = getattr(self, "_async_checkpoint_failure", None)
        if self._async_checkpoint_handle is not None or existing_failure is not None:
            protocol_error = RuntimeError(
                "cannot start a checkpoint while another DCP save is in flight"
            )
            return {
                "active": self._async_checkpoint_handle is not None,
                "done": False,
                "global_step": self._async_checkpoint_step,
                "rank": rank,
                "status": "failed",
                **_bounded_async_checkpoint_error(protocol_error),
            }

        self._async_checkpoint_step = step
        self._async_checkpoint_failure = None
        restore_weight_offload = self.is_weight_offloaded
        restore_optimizer_offload = self.is_optimizer_offloaded
        primary_error = None
        try:
            if isinstance(step, bool) or not isinstance(step, int) or step < 0:
                raise ValueError("checkpoint step must be a nonnegative integer")
            if restore_weight_offload:
                self.load_param_and_grad(self.device)
            if restore_optimizer_offload:
                self.load_optimizer(self.device)
            handle = self._strategy.start_async_checkpoint(
                self.model,
                self.optimizer,
                self.lr_scheduler,
                save_path,
                prevalidated_empty=prevalidated_empty,
            )
            # Register before restoring offload state so a restoration failure
            # remains associated with the active writer until every rank is
            # terminal and the driver can safely join the process groups.
            self._async_checkpoint_handle = handle
            if handle.done():
                primary_error = handle.exception()
        except BaseException as start_error:
            primary_error = start_error

        for restore, label in (
            (
                self.offload_param_and_grad if restore_weight_offload else None,
                "parameter offload restoration",
            ),
            (
                self.offload_optimizer if restore_optimizer_offload else None,
                "optimizer offload restoration",
            ),
        ):
            if restore is None:
                continue
            try:
                restore()
            except BaseException as restore_error:
                if primary_error is None:
                    primary_error = restore_error
                else:
                    try:
                        primary_error.add_note(
                            f"{label} also failed: {restore_error!r}"
                        )
                    except BaseException:
                        pass

        if primary_error is not None:
            failure = _bounded_async_checkpoint_error(primary_error)
            self._async_checkpoint_failure = failure
            handle = self._async_checkpoint_handle
            done = handle is None
            if handle is not None:
                try:
                    done = handle.done()
                except BaseException:
                    done = False
            return {
                "active": handle is not None,
                "done": done,
                "global_step": step,
                "rank": rank,
                "status": "failed",
                **failure,
            }

        return {
            "active": True,
            "done": False,
            "global_step": step,
            "rank": rank,
            "status": "staged",
        }

    def poll_async_checkpoint(self) -> dict:
        """Return writer state without sending background exceptions through Ray."""

        handle = self._async_checkpoint_handle
        step = self._async_checkpoint_step
        rank = torch.distributed.get_rank()
        failure = getattr(self, "_async_checkpoint_failure", None)
        if handle is None:
            if failure is not None:
                return {
                    "active": False,
                    "done": True,
                    "global_step": step,
                    "rank": rank,
                    "status": "failed",
                    **failure,
                }
            return {
                "active": False,
                "done": False,
                "global_step": None,
                "rank": rank,
                "status": "idle",
            }
        try:
            done = handle.done()
        except BaseException as query_error:
            done = False
            if failure is None:
                failure = _bounded_async_checkpoint_error(query_error)
                self._async_checkpoint_failure = failure
        if done and failure is None:
            try:
                writer_error = handle.exception()
            except BaseException as query_error:
                writer_error = query_error
            if writer_error is not None:
                failure = _bounded_async_checkpoint_error(writer_error)
                self._async_checkpoint_failure = failure
        if failure is not None:
            return {
                "active": True,
                "done": done,
                "global_step": step,
                "rank": rank,
                "status": "failed",
                **failure,
            }
        return {
            "active": True,
            "done": done,
            "global_step": step,
            "rank": rank,
            "status": "written" if done else "uploading",
        }

    def wait_async_checkpoint(self) -> dict:
        """Join the active DCP writer and release its temporary process group."""

        handle = self._async_checkpoint_handle
        step = self._async_checkpoint_step
        rank = torch.distributed.get_rank()
        failure = getattr(self, "_async_checkpoint_failure", None)
        if handle is None:
            self._async_checkpoint_step = None
            self._async_checkpoint_failure = None
            if failure is not None:
                return {
                    "active": False,
                    "done": True,
                    "global_step": step,
                    "rank": rank,
                    "status": "failed",
                    **failure,
                }
            return {
                "active": False,
                "done": True,
                "global_step": step,
                "rank": rank,
                "status": "idle",
            }
        try:
            handle.wait()
        except BaseException as writer_error:
            if failure is None:
                failure = _bounded_async_checkpoint_error(writer_error)
        finally:
            self._async_checkpoint_handle = None
            self._async_checkpoint_step = None
            self._async_checkpoint_failure = None
        if failure is not None:
            return {
                "active": False,
                "done": True,
                "global_step": step,
                "rank": rank,
                "status": "failed",
                **failure,
            }
        return {
            "active": False,
            "done": True,
            "global_step": step,
            "rank": rank,
            "status": "written",
        }

    def drain_async_checkpoint(self) -> dict:
        """Idempotently join an active writer after a partial staging failure."""

        handle = self._async_checkpoint_handle
        step = self._async_checkpoint_step
        rank = torch.distributed.get_rank()
        failure = getattr(self, "_async_checkpoint_failure", None)
        if handle is None:
            self._async_checkpoint_step = None
            self._async_checkpoint_failure = None
            if failure is not None:
                return {
                    "active": False,
                    "done": True,
                    "global_step": step,
                    "rank": rank,
                    "status": "failed",
                    **failure,
                }
            return {
                "active": False,
                "done": True,
                "global_step": None,
                "rank": rank,
                "status": "idle",
            }
        try:
            handle.wait()
        except BaseException as writer_error:
            if failure is None:
                failure = _bounded_async_checkpoint_error(writer_error)
        finally:
            self._async_checkpoint_handle = None
            self._async_checkpoint_step = None
            self._async_checkpoint_failure = None
        if failure is not None:
            return {
                "active": False,
                "done": True,
                "global_step": step,
                "rank": rank,
                "status": "failed",
                **failure,
            }
        return {
            "active": False,
            "done": True,
            "global_step": step,
            "rank": rank,
            "status": "drained",
        }

    def save_model_weights(self, save_path: str) -> None:
        """Save eval-loadable model weights without resumable training state."""
        restore_weight_offload = self.is_weight_offloaded
        if restore_weight_offload:
            self.load_param_and_grad(self.device)

        self._strategy.save_model_weights(self.model, save_path)

        if restore_weight_offload:
            self.offload_param_and_grad()

    def offload_param_and_grad(self, offload_grad: bool = False) -> None:
        """
        Offload FSDP parameters and gradients(options) to CPU.

        Args:
            offload_grad: whether to offload gradients.
        """
        self._strategy.offload_param_and_grad(self.model, offload_grad)
        self.is_weight_offloaded = True

    def load_param_and_grad(self, device_id: int, load_grad: bool = False) -> None:
        """
        Load FSDP parameters and gradients(options) to the specified device.

        Args:
            device_id: the target device id to load parameters and gradients.
            load_grad: whether to load gradients.
        """
        self._strategy.onload_param_and_grad(self.model, device_id, load_grad)
        self.is_weight_offloaded = False

    def offload_optimizer(self) -> None:
        """
        Offload optimizer states to CPU.
        """
        self._strategy.offload_optimizer(self.optimizer)
        self.is_optimizer_offloaded = True

    def load_optimizer(self, device_id: int) -> None:
        """
        Load optimizer states to the specified device.

        Args:
            device_id: the target device id to load optimizer states.
        """
        self._strategy.onload_optimizer(self.optimizer, device_id)
        self.is_optimizer_offloaded = False

    def optimizer_step(self) -> tuple[float, list[float]]:
        """
        Perform optimizer step using its optimizer, lr_scheduler and grad_scaler.

        Returns:
            A tuple of (grad_norm, lr_list), lr_list contains learning rates for all param groups.
        """
        fail_on_nonfinite_grad = bool(
            self._cfg.optim.get("fail_on_nonfinite_grad", False)
        )
        if not fail_on_nonfinite_grad:
            self.optimizer_steps += 1
        self.grad_scaler.unscale_(self.optimizer)
        self.last_optimizer_group_grad_norms = {}
        self.last_optimizer_group_clip_stats = {}
        actor_grad_clip = self._cfg.optim.get("actor_grad_clip", None)
        critic_grad_clip = self._cfg.optim.get("critic_grad_clip", None)
        separate_group_clipping = (
            actor_grad_clip is not None or critic_grad_clip is not None
        )
        if separate_group_clipping and (
            actor_grad_clip is None or critic_grad_clip is None
        ):
            raise ValueError(
                "actor_grad_clip and critic_grad_clip must be configured together"
            )
        log_group_norms = self._cfg.optim.get("log_param_group_grad_norms", False)
        critic_grad_norm = None
        critic_only_warmup = False
        if separate_group_clipping:
            if self.critic_warmup_steps > 0 or len(self.optimizer.param_groups) != 2:
                raise RuntimeError(
                    "separate actor/critic clipping requires two optimizer groups "
                    "without critic warmup"
                )
            group_stats = clip_grad_groups_by_global_norm_(
                [
                    list(self.optimizer.param_groups[0]["params"]),
                    list(self.optimizer.param_groups[1]["params"]),
                ],
                [float(actor_grad_clip), float(critic_grad_clip)],
                dp_group=getattr(self, "_optimizer_grad_norm_group", self._dp_group),
            )
            self.last_optimizer_group_clip_stats = dict(
                zip(("actor", "critic"), group_stats)
            )
            self.last_optimizer_group_grad_norms = {
                name: stats["raw_norm"]
                for name, stats in self.last_optimizer_group_clip_stats.items()
            }
            grad_norm = math.sqrt(sum(stats["raw_norm"] ** 2 for stats in group_stats))
        elif log_group_norms:
            critic_only_warmup = (
                self.critic_warmup_steps > 0 and len(self.optimizer.param_groups) == 1
            )
            if len(self.optimizer.param_groups) != 2 and not critic_only_warmup:
                raise RuntimeError(
                    "group grad norms require actor and critic optimizer groups"
                )
            critic_group = 0 if critic_only_warmup else 1
            critic_grad_norm = get_grad_norm(
                self.optimizer.param_groups[critic_group]["params"],
                dp_group=getattr(self, "_optimizer_grad_norm_group", self._dp_group),
            )
        if not separate_group_clipping:
            grad_norm = self._strategy.clip_grad_norm_(
                model=self.model,
            )

        if critic_grad_norm is not None:
            total_grad_norm = float(torch.as_tensor(grad_norm).item())
            actor_grad_norm = (
                0.0
                if critic_only_warmup
                else (
                    math.sqrt(
                        max(
                            total_grad_norm * total_grad_norm
                            - critic_grad_norm * critic_grad_norm,
                            0.0,
                        )
                    )
                    if math.isfinite(total_grad_norm)
                    and math.isfinite(critic_grad_norm)
                    else float("nan")
                )
            )
            self.last_optimizer_group_grad_norms = {
                "actor": actor_grad_norm,
                "critic": critic_grad_norm,
            }

        if not torch.isfinite(torch.as_tensor(grad_norm)):
            if fail_on_nonfinite_grad:
                raise FloatingPointError(
                    f"[FSDP] Non-finite grad norm {grad_norm} detected"
                )
            self._logger.warning(
                f"[FSDP] Non-finite grad norm {grad_norm} detected. Skipping optimizer step."
            )
        else:
            self.grad_scaler.step(optimizer=self.optimizer)
            if fail_on_nonfinite_grad:
                self.optimizer_steps += 1

        self.grad_scaler.update()

        if self.critic_warmup_steps > 0:
            critic_lr = self.optimizer.param_groups[0]["lr"]
            lr_list = [0.0, critic_lr]
            if self.optimizer_steps >= self.critic_warmup_steps:
                self.optimizer = self.build_optimizer(model=self.model)
                self.critic_warmup_steps = 0
        else:
            lr_list = [group["lr"] for group in self.optimizer.param_groups]

        return grad_norm, lr_list

    def build_lr_scheduler(
        self, optimizer: Optimizer, optim_config: DictConfig
    ) -> LRScheduler:
        """
        Build the learning rate scheduler based on the configuration.
        Currently only support LambdaLR scheduler with various warmup styles.

        Args:
            optimizer (Optimizer): The optimizer for which to schedule the learning rate.
            optim_config (DictConfig): The optimizer config.

        Returns:
            LRScheduler: The learning rate scheduler.
        """
        total_steps = optim_config.get("total_training_steps", 0)
        num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
        lr_scheduler = optim_config.get("lr_scheduler", "constant")
        num_cycles = optim_config.get("num_cycles", 0.5)
        min_lr = optim_config.get("min_lr", 0.0)
        min_lr_rate = optim_config.get("min_lr_rate", None)
        if num_warmup_steps < 0:
            num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
            num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

        return get_lr_scheduler(
            lr_scheduler=lr_scheduler,
            optimizer=optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=total_steps,
            num_cycles=num_cycles,
            min_lr=min_lr,
            min_lr_rate=min_lr_rate,
        )

    def build_optimizer(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        enable_critic_warmup: bool = False,
    ) -> Optimizer:
        """
        Build the optimizer based on the configuration, currently only support Adam optimizer.

        Args:
            model: The model to optimize, can be nn.Module, FSDPModule (used in FSDP2) or FSDP.
            enable_critic_warmup: Whether to enable critic warmup used for value network.

        Returns:
            Optimizer: The constructed optimizer.
        """
        betas = (self._cfg.optim.adam_beta1, self._cfg.optim.adam_beta2)
        adam_eps = self._cfg.optim.get("adam_eps", 1e-8)
        weight_decay = self._cfg.optim.get("weight_decay", 1e-2)

        params_actor = []
        params_critic = []

        if enable_critic_warmup:
            self._logger.info("[FSDP] Enable critic warmup for value head.")
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.store_requires_grad_param_name.append(name)
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                        continue
                    param.requires_grad = False

        else:
            for name, param in model.named_parameters():
                if name in self.store_requires_grad_param_name:
                    param.requires_grad = True
                if param.requires_grad:
                    if "value_head" in name or "model.value_head" in name:
                        params_critic.append(param)
                    else:
                        params_actor.append(param)

        param_groups = []
        if len(params_actor) > 0:
            param_groups.append(
                {
                    "params": params_actor,
                    "lr": self._cfg.optim.lr,
                    "betas": betas,
                }
            )
        if len(params_critic) > 0:
            param_groups.append(
                {
                    "params": params_critic,
                    "lr": self._cfg.optim.value_lr,
                    "betas": betas,
                }
            )
        optimizer = torch.optim.AdamW(
            param_groups,
            eps=adam_eps,
            weight_decay=weight_decay,
        )

        # run optimizer empty step to initialize optimizer.state
        # to avoid KeyError during get_state_dict/set_state_dict
        # in save/load_checkpoint calls
        warmup_optimizer_state(optimizer)
        return optimizer

    def build_optimizers(
        self,
        model: Union[nn.Module, FSDPModule, FSDP],
        main_optim_config: DictConfig,
        param_filters: dict[str, list[str]],
        filtered_optim_config: dict[str, DictConfig],
    ):
        main_betas = (
            main_optim_config.get("adam_beta1", 0.9),
            main_optim_config.get("adam_beta2", 0.999),
        )
        main_adam_eps = main_optim_config.get("adam_eps", 1e-8)
        main_lr = main_optim_config.lr

        filtered_optim_batas_map = {}
        filtered_optim_adam_eps_map = {}
        filtered_optim_lr_map = {}
        for key, config in filtered_optim_config.items():
            filtered_optim_batas_map[key] = (
                config.get("adam_beta1", 0.9),
                config.get("adam_beta2", 0.999),
            )
            filtered_optim_adam_eps_map[key] = config.get("adam_eps", 1e-8)
            filtered_optim_lr_map[key] = config.lr

        main_optim_params = []

        filtered_params_dict = {}
        for key in param_filters.keys():
            filtered_params_dict[key] = []

        # ISSUE: currently the net weight still bind with the actor.
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            is_matched = False
            for key, filters in param_filters.items():
                for f in filters:
                    if f in name:
                        filtered_params_dict[key].append(param)
                        is_matched = True
                        break
                if is_matched:
                    break

            if is_matched:
                continue

            main_optim_params.append(param)

        assert len(main_optim_params) > 0
        main_optimizer = torch.optim.Adam(
            [
                {
                    "params": main_optim_params,
                    "lr": main_lr,
                    "betas": main_betas,
                    "eps": main_adam_eps,
                },
            ]
        )
        optimizers = [main_optimizer]

        for key, params in filtered_params_dict.items():
            assert len(params) > 0, (
                f"optimer {key=} is not match any params, with {param_filters[key]=}"
            )
        for key, params in filtered_params_dict.items():
            optimizers.append(
                torch.optim.Adam(
                    [
                        {
                            "params": params,
                            "lr": filtered_optim_lr_map[key],
                            "betas": filtered_optim_batas_map[key],
                            "eps": filtered_optim_adam_eps_map[key],
                        },
                    ]
                )
            )
        return optimizers

    def build_grad_scaler(self, enabled: bool, **kwargs) -> ShardedGradScaler:
        """
        Build the gradient scaler based on the configuration.

        Args:
            enabled (bool): Whether to enable gradient scaling.
            kwargs: Optional parameters for ShardedGradScaler.

        Returns:
            ShardedGradScaler: The gradient scaler.
        """
        return ShardedGradScaler(enabled=enabled, **kwargs)

    def before_micro_batch(
        self, model: Union[FSDP, FSDPModule], is_last_micro_batch: bool
    ) -> ContextManager:
        """
            Setup context manager before processing a micro-batch.
            This is used to control gradient synchronization behavior.
            Depending on the specific FSDP strategy being used, if using
            FSDP, it will return model.no_sync() for non-last micro-batches to
            avoid gradient synchronization, and nullcontext() for the last
            micro-batch to ensure gradients are synchronized and updated.
            If using FSDP2, it will set requires_gradient_sync flag
            on the model accordingly.

        Args:
            model: The FSDP or FSDPModule model.
            is_last_micro_batch: A boolean indicating if this is the last micro-batch.

        Returns:
            A context manager for the micro-batch processing.
        """
        return self._strategy.before_micro_batch(
            model=model, is_last_micro_batch=is_last_micro_batch
        )

    def divide_model_to_bucket(self, state_dict, agent_and_has_visual=False):
        bucket_capacity = self.bucket_capacity
        model_bucket_list = []
        current_capacity = 0
        model_bucket = {}
        for key, val in state_dict.items():
            name = key
            if "_extra_state" in name:
                continue
            if agent_and_has_visual:
                # for agent, we use sglang backend so the name mapping is needed
                if name.startswith("model.language_model."):
                    name = "model." + name[21:]

            model_bucket[name] = val
            if isinstance(val, DTensor):
                current_capacity += (
                    val.numel()
                    * val.element_size()
                    * torch.distributed.get_world_size()
                )
            else:
                current_capacity += val.numel() * val.element_size()

            if current_capacity >= bucket_capacity:
                model_bucket_list.append(model_bucket)
                current_capacity = 0
                model_bucket = {}

        if len(model_bucket) > 0:
            model_bucket_list.append(model_bucket)
        return model_bucket_list
