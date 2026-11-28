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

import asyncio
import copy
import gc
import hashlib
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from tqdm import tqdm

from rlinf.config import SupportedModel, torch_dtype_from_precision
from rlinf.data.embodied_io_struct import (
    RolloutResult,
)
from rlinf.hybrid_engines.weight_syncer import WeightSyncer, resolve_broadcast_group
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import BasePolicy
from rlinf.scheduler import Channel, Cluster, Worker, split_channel_message
from rlinf.utils.checkpoint_storage import is_s3_checkpoint_uri
from rlinf.utils.embodied_on_policy import (
    N2_PREUPDATE_FINGERPRINT_PROFILE,
    N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
    compute_preupdate_stats,
    fingerprint_cosmos3_sync_state,
    fingerprint_n2_execution_config,
    fingerprint_named_state,
    fingerprint_vae_scale,
    load_preupdate_capsule,
    merge_preupdate_stats,
    n2_stochastic_denoise_step_count,
)
from rlinf.utils.n2_logprob_contract import (
    compute_logprob_contract_stats,
    logprob_contract_payload,
    merge_logprob_contract_stats,
)
from rlinf.utils.nested_dict_process import (
    put_tensor_device,
    split_dict,
    split_dict_to_chunk,
)
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import (
    collect_param_names_need_sync,
    configure_torch_determinism_from_environment,
    seed_everything,
)


def _flatten_preupdate_capsule(value: Any, order: torch.Tensor) -> Any:
    if isinstance(value, torch.Tensor):
        if value.ndim < 2:
            raise ValueError("preupdate capsule tensor requires two batch axes")
        return value.reshape(-1, *value.shape[2:])[order]
    if isinstance(value, dict):
        return {
            key: _flatten_preupdate_capsule(item, order) for key, item in value.items()
        }
    if value is None:
        return None
    raise TypeError(f"unsupported preupdate capsule value: {type(value)}")


def _derive_n2_rollout_seed(
    base_seed: int,
    rollout_rank: int,
    policy_version: int,
) -> int:
    payload = f"n2-rollout-v1:{base_seed}:{rollout_rank}:{policy_version}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & ((1 << 63) - 1)


def _derive_n2_stateless_policy_seed(base_seed: int, policy_version: int) -> int:
    payload = f"n2-stateless-rollout-v1:{base_seed}:{policy_version}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") & ((1 << 63) - 1)


def _uses_n2_stateless_chunk_rng(model_cfg: Any) -> bool:
    rl_head_cfg = model_cfg.get("rl_head_config", {})
    return bool(
        rl_head_cfg.get("joint_denoise_rollout", False)
        and rl_head_cfg.get("joint_stateless_chunk_rng", False)
    )


def _uses_cosmos3_stateless_trajectory_rng(model_cfg: Any) -> bool:
    if model_cfg.get("model_type") != SupportedModel.COSMOS3.value:
        return False
    policy_options = model_cfg.get("cosmos3", {}).get("policy_options", {})
    return bool(policy_options.get("stateless_trajectory_rng", False))


def _uses_stateless_policy_rng(model_cfg: Any) -> bool:
    if model_cfg.get("model_type") == SupportedModel.COSMOS3.value:
        return _uses_cosmos3_stateless_trajectory_rng(model_cfg)
    return _uses_n2_stateless_chunk_rng(model_cfg)


class MultiStepRolloutWorker(Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)

        self.cfg = cfg
        self.should_stop = False

        self.only_eval = cfg.runner.get("only_eval", False)
        self.algorithm_cfg = cfg.get("algorithm", {})
        self.model_cfg = cfg.rollout.model if self.only_eval else cfg.actor.model
        self.actor_group_name = (
            cfg.actor.get("group_name", None)
            if cfg.get("actor", None) is not None
            else None
        )
        self.device = self.torch_platform.current_device()

        self.num_pipeline_stages = cfg.rollout.pipeline_stage_num
        self.enable_offload = self.cfg.rollout.get("enable_offload", False)

        self.placement = HybridComponentPlacement(cfg, Cluster())

        rollout_world_size = self.placement.get_world_size("rollout")
        weight_syncer_cfg = OmegaConf.select(cfg, "weight_syncer", default=None)
        self.actor_weight_src_rank = 0
        self._weight_sync_rollout_ranks = list(range(rollout_world_size))
        if not self.only_eval and weight_syncer_cfg is not None:
            broadcast_group_size = OmegaConf.select(
                weight_syncer_cfg, "broadcast_group_size", default=None
            )
            if broadcast_group_size is not None:
                actor_world_size = self.placement.get_world_size("actor")
                if actor_world_size != rollout_world_size:
                    raise ValueError(
                        "partitioned weight broadcast requires equal actor and rollout "
                        "world sizes"
                    )
                self.actor_weight_src_rank, self._weight_sync_rollout_ranks = (
                    resolve_broadcast_group(
                        self._rank,
                        rollout_world_size,
                        broadcast_group_size,
                    )
                )
        self._weight_sync_is_sender = self._rank == 0
        train_env_cfg = cfg.env.get("train", None)
        eval_env_cfg = cfg.env.get("eval", None)
        self.enable_train = not self.only_eval and train_env_cfg is not None
        self.enable_eval = (
            cfg.runner.get("val_check_interval", -1) > 0 or self.only_eval
        )
        self.rollout_epoch = (
            train_env_cfg.rollout_epoch if train_env_cfg is not None else 1
        )
        self.eval_rollout_epoch = eval_env_cfg.rollout_epoch if self.enable_eval else 1
        self.collect_transitions = self.cfg.rollout.get("collect_transitions", False)
        self.expert_model = None

        self.total_num_train_envs = (
            cfg.env.train.total_num_envs if self.enable_train else 0
        )
        self.total_num_eval_envs = (
            cfg.env.eval.total_num_envs if self.enable_eval else 0
        )
        self.num_pipeline_stages = cfg.rollout.pipeline_stage_num

        self.train_batch_size = self.total_num_train_envs // self.num_pipeline_stages
        self.eval_batch_size = self.total_num_eval_envs // self.num_pipeline_stages

        self.per_node_train_batch_size = (
            self.train_batch_size // self._world_size if self.enable_train else 0
        )
        self.per_node_eval_batch_size = (
            self.eval_batch_size // self._world_size if self.enable_eval else 0
        )

        self.enable_cuda_graph = cfg.rollout.get("enable_cuda_graph", False)

        self.n_train_chunk_steps = (
            cfg.env.train.max_steps_per_rollout_epoch
            // self.model_cfg.num_action_chunks
            if self.enable_train
            else 0
        )
        self.n_eval_chunk_steps = 0
        if self.enable_eval:
            self.n_eval_chunk_steps = (
                cfg.env.eval.max_steps_per_rollout_epoch
                // self.model_cfg.num_action_chunks
            )
        self.collect_prev_infos = self.cfg.rollout.get("collect_prev_infos", True)
        gate_cfg = self.cfg.runner.get("logprob_contract_gate", {})
        self._logprob_contract_enabled = bool(gate_cfg.get("enabled", False))
        self._logprob_contract_step = int(gate_cfg.get("step", 0))
        self._global_step = 0
        self._logprob_contract_self_stats = []
        self._logprob_contract_self_denoise_histogram: dict[str, int] = {}
        self._preupdate_self_replay_enabled = bool(
            self.cfg.rollout.get("preupdate_self_replay", False)
        )
        self._preupdate_self_replayed_steps: set[int] = set()
        self._preupdate_self_summary_templates: dict[str, torch.Tensor] = {}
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
        self.version = 0
        self.finished_episodes = None
        rollout_seed = self.cfg.rollout.get("seed", None)
        if rollout_seed is not None and (
            isinstance(rollout_seed, bool)
            or not isinstance(rollout_seed, int)
            or rollout_seed < 0
        ):
            raise ValueError("rollout.seed must be a non-negative integer")
        self._n2_rollout_base_seed = rollout_seed
        self._n2_rollout_seed_version: int | None = None
        if _uses_stateless_policy_rng(self.model_cfg) and rollout_seed is None:
            raise ValueError("stateless policy RNG requires rollout.seed")

        self.weight_syncer = None
        self._sync_weight_comm_options = None
        if not self.only_eval:
            assert weight_syncer_cfg is not None, (
                "rollout.weight_syncer config must be provided"
            )
            self.weight_syncer = WeightSyncer.create(weight_syncer_cfg)
            self._sync_weight_comm_options = self.weight_syncer.comm_options

        self.env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)

        if self.env_decoupled_mode:
            # save the run-time imformation in communicate channel for decoupled mode
            # The batch_router is a dictionary that maps the tag to the list of batch_index.
            self.batch_router = {
                "rollout_results": [],
            }
        self.rollout_queue_size = self.cfg.rollout.get("rollout_queue_size", 0)

    def init_worker(self):
        rollout_model_config = copy.deepcopy(self.model_cfg)
        with open_dict(rollout_model_config):
            rollout_model_config.precision = self.cfg.rollout.model.precision
            rollout_model_config.model_path = self.cfg.rollout.model.model_path
            rollout_head_config = self.cfg.rollout.model.get("rl_head_config", None)
            if (
                rollout_head_config is not None
                and "uncached_interleaved_replay" in rollout_head_config
            ):
                if "rl_head_config" not in rollout_model_config:
                    raise RuntimeError(
                        "rollout replay mode requires actor rl_head_config"
                    )
                rollout_model_config.rl_head_config.uncached_interleaved_replay = (
                    rollout_head_config.uncached_interleaved_replay
                )
            if "inductor_max_autotune" in self.cfg.rollout.model:
                rollout_model_config.inductor_max_autotune = (
                    self.cfg.rollout.model.inductor_max_autotune
                )
            if "compile_flex_attention" in self.cfg.rollout.model:
                rollout_model_config.compile_flex_attention = (
                    self.cfg.rollout.model.compile_flex_attention
                )
            if "eval_policy_mode" in self.cfg.rollout.model:
                rollout_model_config.eval_policy_mode = (
                    self.cfg.rollout.model.eval_policy_mode
                )

        deterministic_training_rng = self.cfg.get("algorithm", {}).get(
            "deterministic_training_rng", False
        )
        if deterministic_training_rng:
            seed_everything(int(self.cfg.actor.seed))
        self.hf_model: BasePolicy = get_model(rollout_model_config)
        if getattr(self, "_n2_rollout_base_seed", None) is not None:
            self._reset_n2_rollout_rng(self.version)
        elif deterministic_training_rng:
            set_training_seed = getattr(self.hf_model, "set_training_seed", None)
            if not callable(set_training_seed):
                raise RuntimeError(
                    "deterministic training RNG requires model.set_training_seed"
                )
            set_training_seed(int(self.cfg.actor.seed) + int(self._rank))

        if self.cfg.runner.get("ckpt_path", None):
            checkpoint_value = str(self.cfg.runner.ckpt_path)
            if is_s3_checkpoint_uri(checkpoint_value):
                gate_cfg = self.cfg.runner.get("fresh_initialization_gate", {})
                if not bool(gate_cfg.get("enabled", False)):
                    raise RuntimeError(
                        "S3 weights-only initialization requires the fresh gate"
                    )
                # The actor group is the single node-local initializer consumer.
                # Rollout weights are populated by the mandatory actor sync before
                # startup evaluation or the first training rollout.
            else:
                checkpoint = Path(checkpoint_value).resolve(strict=True)
                model_dict = torch.load(
                    checkpoint, map_location="cpu", weights_only=True
                )
                if not isinstance(model_dict, dict):
                    raise RuntimeError(
                        "initial state dict payload must be a dictionary"
                    )
                self.hf_model.load_state_dict(model_dict, strict=True)

        if self.cfg.rollout.get("expert_model", None):
            expert_model_config = copy.deepcopy(self.model_cfg)
            with open_dict(expert_model_config):
                expert_model_config.precision = self.cfg.rollout.expert_model.precision
                expert_model_config.model_path = (
                    self.cfg.rollout.expert_model.model_path
                )
            self.expert_model = get_model(expert_model_config)

            if self.cfg.runner.get("expert_ckpt_path", None):
                expert_model_dict = torch.load(self.cfg.runner.expert_ckpt_path)
                self.expert_model.load_state_dict(expert_model_dict)

        # Cosmos model loading applies its trainer's cuDNN defaults after worker
        # seeding. Restore the explicitly gated deterministic contract before any
        # evaluation, VAE encoding, compilation, or rollout.
        configure_torch_determinism_from_environment()

        self.hf_model.eval()
        if self.expert_model is not None:
            self.expert_model.eval()

        if self.cfg.rollout.get("enable_torch_compile", False):
            mode = self.cfg.rollout.get(
                "torch_compile_mode", "max-autotune-no-cudagraphs"
            )
            self.hf_model.enable_torch_compile(mode=mode)
        if self.enable_cuda_graph and not self.enable_offload:
            self.hf_model.capture_cuda_graph(
                train_batch_size=self.per_node_train_batch_size,
                eval_batch_size=self.per_node_eval_batch_size,
            )

        self.setup_sample_params()
        if self.enable_offload:
            self.offload_model()

    def _reset_n2_rollout_rng(self, policy_version: int) -> None:
        base_seed = getattr(self, "_n2_rollout_base_seed", None)
        if (
            base_seed is None
            or getattr(self, "_n2_rollout_seed_version", None) == policy_version
            or SupportedModel(self.model_cfg.model_type)
            not in (SupportedModel.GR00T_N2, SupportedModel.COSMOS3)
        ):
            return
        set_training_seed = getattr(self.hf_model, "set_training_seed", None)
        if not callable(set_training_seed):
            raise RuntimeError("seeded rollout requires model.set_training_seed")
        seed = (
            _derive_n2_stateless_policy_seed(base_seed, policy_version)
            if _uses_stateless_policy_rng(self.model_cfg)
            else _derive_n2_rollout_seed(base_seed, self._rank, policy_version)
        )
        set_training_seed(seed)
        self._n2_rollout_seed_version = policy_version

    def _reset_evaluation_rng(self) -> None:
        if _uses_stateless_policy_rng(getattr(self, "model_cfg", {})):
            base_seed = self.cfg.rollout.get("seed", None)
            if base_seed is None:
                raise RuntimeError("stateless policy RNG requires rollout.seed")
            set_evaluation_seed = getattr(self.hf_model, "set_evaluation_seed", None)
            if not callable(set_evaluation_seed):
                raise RuntimeError(
                    "stateless policy RNG requires model.set_evaluation_seed"
                )
            set_evaluation_seed(int(base_seed))
            return
        if not self.cfg.get("algorithm", {}).get("deterministic_evaluation_rng", False):
            return
        set_evaluation_seed = getattr(self.hf_model, "set_evaluation_seed", None)
        if not callable(set_evaluation_seed):
            raise RuntimeError(
                "deterministic evaluation RNG requires model.set_evaluation_seed"
            )
        model_cfg = getattr(self, "model_cfg", {})
        model_type = model_cfg.get("model_type")
        if (
            model_type is not None
            and SupportedModel(model_type) == SupportedModel.COSMOS3
        ):
            cosmos3_cfg = model_cfg.get("cosmos3", {})
            policy_options = cosmos3_cfg.get("policy_options", {})
            eval_seed = policy_options.get("eval_seed")
            if eval_seed is not None:
                if (
                    isinstance(eval_seed, bool)
                    or not isinstance(eval_seed, int)
                    or eval_seed < 0
                ):
                    raise ValueError(
                        "Cosmos3 policy_options.eval_seed must be a "
                        "nonnegative integer"
                    )
                set_evaluation_seed(eval_seed)
                return
        set_evaluation_seed(int(self.cfg.actor.seed) + int(self._rank))

    def setup_sample_params(self):
        # sampling parameters for rollout
        sampling_params = self.cfg.rollout.get("sampling_params", None)
        if sampling_params is not None:
            sampling_params = OmegaConf.to_container(sampling_params, resolve=True)
            self._train_sampling_params = {
                "do_sample": sampling_params["do_sample"],
                "temperature": sampling_params["temperature_train"]
                if sampling_params["do_sample"]
                else 1.0,
                "top_k": sampling_params["top_k"],
                "top_p": sampling_params["top_p"],
                "max_new_tokens": sampling_params["max_new_tokens"],
            }
            self._eval_sampling_params = {
                "do_sample": True
                if sampling_params.get("temperature_eval", -1) > 0
                else False,
                "temperature": sampling_params["temperature_eval"],
                "top_k": sampling_params["top_k"],
                "top_p": sampling_params["top_p"],
                "max_new_tokens": sampling_params["max_new_tokens"],
            }
        else:
            self._train_sampling_params = {}
            self._eval_sampling_params = {}

        if self.expert_model is not None:
            self._dagger_sampling_params = {
                "beta": self.algorithm_cfg.get("dagger", {}).get("init_beta", 0.5),
                "beta_schedule": self.algorithm_cfg.get("dagger", {}).get(
                    "beta_schedule", "exponential"
                ),
                "beta_min": self.algorithm_cfg.get("dagger", {}).get("beta_min", 0.05),
                "beta_decay": self.algorithm_cfg.get("dagger", {}).get(
                    "beta_decay", 0.99
                ),
            }

    def send_rollout_result(
        self,
        output_channel: Channel,
        rollout_result: Any,
        *,
        tag: str,
        batch_size: int,
        split_fn: Optional[Callable[[Any, list[int]], list[Any]]] = None,
    ):
        self.send_to(
            group_name=self.cfg.env.group_name,
            channel=output_channel,
            data=rollout_result,
            tag=tag,
            async_op=True,
            batch_size=batch_size,
            split_fn=split_fn,
        )

    async def recv_from_and_record_batch_routes_with_timeout(
        self,
        group_name: str,
        channel: Any | None,
        *,
        route_key: Any = None,
        tag: str | None = None,
        batch_size: int | None = None,
        merge_fn: Optional[Callable[[list[Any]], Any]] = None,
        infer_batch_size_fn: Optional[Callable[[Any], int]] = None,
        timeout_time: float = 0.02,
        recv_queue_size: int = 0,
    ):
        """Receive routed batch shards and record their return routes.

        This method is used in env-decoupled mode. It builds a receive plan for the
        source worker group, receives shard messages from ``channel`` one by one, and
        stops when all planned items are received or ``timeout_time`` is reached.

        Each received channel item must be a dict with ``batch_index`` (route
        metadata) and ``batch`` (payload shard).

        The ``batch_index`` values are stored in ``self.batch_router[tag]`` so a
        later send call can split the response and send each shard back to the original
        source rank. The received payload shards are validated, then merged with
        ``merge_fn`` or the default ``merge_batches``.

        Args:
            group_name: Source worker group name.
            channel: Channel used to receive routed batch shards.
            route_key: Optional key used to separate independent routed streams.
            tag: Routing tag used to build receive keys and index recorded routes.
            batch_size: Expected batch size for each planned receive entry.
            merge_fn: Optional custom function for merging received shards.
            infer_batch_size_fn: Optional function used to infer shard batch size during
                validation.
            timeout_time: Maximum time in seconds to wait before finalizing partial
                results.
            recv_queue_size: Number of receive queue entries used when building the
                receive plan.

        Returns:

            A merged payload and its split sizes. If only one shard is received, the
            current implementation returns that shard directly.
        """
        from rlinf.scheduler import (
            decoupled_build_recv_plan,
            get_batch_size,
            get_group_world_size,
            merge_batches,
        )

        world_size = get_group_world_size(self._manager_proxy, group_name)
        plan = decoupled_build_recv_plan(
            src_group_name=group_name,
            dst_group_name=self.worker_address.root_group_name,
            recv_rank=None,
            src_world_size=self._world_size,
            dst_world_size=world_size,
            tag=tag,
            route_key=route_key,
            batch_size=batch_size,
            recv_queue_size=recv_queue_size,
        )

        def _finalize(received_items: list[Any]):
            if not received_items:
                assert False, "received_items is empty"

            # get the tag from the received_items
            _, _, _, tag = split_channel_message(received_items[0]["batch_index"])

            assert tag in self.batch_router, (
                f"{tag=} need to be already in the batch_router"
            )
            # Save the batch_index to the batch_router.
            list_received_items = []
            for item in received_items:
                batch_index = item["batch_index"]
                received_item = item["batch"]
                list_received_items.append(received_item)
                # Save the batch_index to the batch_router.
                self.batch_router[tag].append(batch_index)
            received_items = list_received_items
            split_sizes = [
                get_batch_size(item, infer_batch_size_fn) for item in received_items
            ]

            if merge_fn is not None:
                return merge_fn(received_items), split_sizes
            if len(received_items) == 1:
                return received_items[0]
            return merge_batches(received_items), split_sizes

        timeout_time = timeout_time + time.time()
        get_items = None
        max_item_num = len(plan.entries)
        get_item_num = 0
        received_items = []
        while get_item_num < max_item_num:
            # get the items
            if get_items is None:
                get_items = channel.get(
                    key=plan.entries[get_item_num].key, async_op=True
                )
            else:
                # Now, the worker is getting a item, sleep to wait
                await asyncio.sleep(0.0001)

            # handle the get_items finish
            if get_items.done():
                # save the data and init the get_items to get next data
                received_items.append(await get_items.async_wait())
                get_items = None
                get_item_num = get_item_num + 1

            # handle the timeout case
            if time.time() >= timeout_time:
                max_item_num = get_item_num
                if get_items is not None:
                    received_items.append(await get_items.async_wait())
                    get_items = None
                    get_item_num = get_item_num + 1

        return _finalize(received_items)

    def send_to_recorded_batch_routes(
        self,
        group_name: str,
        channel: Any | None,
        data: Any,
        *,
        route_key: Any = None,
        tag: str | None = None,
        split_fn: Optional[Callable[[Any, list[int]], list[Any]]] = None,
        split_sizes: list[int],
    ):
        """Send split batch results back using recorded batch routes.

        This method is used after a previous receive call has populated
        ``self.batch_router[tag]`` with batch indices from incoming messages.
        The outgoing ``data`` is split according to ``split_sizes`` and each shard is
        sent to the rank encoded in the corresponding recorded batch index.

        Each outgoing channel item is a dict with ``batch_index`` (recorded batch
        index) and ``batch`` (payload shard).

        After all shards are queued, the recorded batch indices for ``tag`` are cleared
        to avoid reusing stale routes.

        Args:
            group_name: Destination worker group name.
            channel: Channel used to send the split payloads.
            data: Payload to split and send.
            route_key: Optional key used to separate independent routed streams.
            tag: Routing tag whose recorded batch indices should be consumed.
            split_fn: Optional custom splitter. If omitted, ``split_batch`` is used.
            split_sizes: Batch sizes used to split ``data``. Must have the same length
                as ``self.batch_router[tag]``.

        Returns:

            AsyncRouteWork wrapping the async channel put operations.
        """
        from rlinf.scheduler import build_send_key, split_batch
        from rlinf.scheduler.collective import AsyncRouteWork

        assert tag in self.batch_router, (
            f"{tag=} need to be already in the batch_router"
        )

        assert len(self.batch_router[tag]) > 0, f"{self.batch_router[tag]=} is empty"
        assert len(self.batch_router[tag]) == len(split_sizes), (
            f"{self.batch_router[tag]=} length should equal {split_sizes=} length"
        )

        payloads = (
            split_fn(data, split_sizes)
            if split_fn is not None
            else split_batch(data, split_sizes)
        )

        works = []
        for i, payload in enumerate(payloads):
            batch_index = self.batch_router[tag][i]
            send_rank, _, mode, _ = split_channel_message(batch_index)
            # After enabling env_decoupled_mode, the data sending format is as follows:
            # {
            #     "batch_index": batch_index,
            #     "batch": batch,
            # }
            # The batch_index is the index of the batch in the data.
            # The batch is the data to send.
            # batch_index: {send_rank}_{batch_idx}_{mode}_{tag}
            # The send_rank is the rank of the worker that originally sent the data.
            # The batch_idx is the index of the batch in the data.
            # The tag is the tag of the data.
            senditem = {
                "batch_index": batch_index,
                "batch": payload,
            }
            key = build_send_key(
                src_group_name=self.worker_address.root_group_name,
                dst_group_name=group_name,
                src_rank=None,
                dst_rank=send_rank,
                tag=tag if mode is None else f"{mode}_{tag}",
                route_key=route_key,
            )
            work = channel.put(
                item=senditem,
                key=key,
                async_op=True,
            )
            works.append(work)

        # clear the batch_router for the next send
        self.batch_router[tag] = []
        return AsyncRouteWork(works, lambda _: None)

    async def recv_env_output(
        self,
        input_channel: Channel,
        *,
        tag: str,
        batch_size: int,
    ):
        return await self.recv_from(
            group_name=self.cfg.env.group_name,
            channel=input_channel,
            tag=tag,
            async_op=True,
            batch_size=batch_size,
            merge_fn=self._merge_obs_batches,
            infer_batch_size_fn=self._infer_env_batch_size,
        ).async_wait()

    def update_dagger_beta(self):
        if self.expert_model is None:
            return

        if self._dagger_sampling_params["beta_schedule"] == "exponential":
            self._dagger_sampling_params["beta"] = max(
                self._dagger_sampling_params["beta_min"],
                self._dagger_sampling_params["beta"]
                * self._dagger_sampling_params["beta_decay"],
            )
        else:
            raise NotImplementedError(
                f"Beta schedule {self._dagger_sampling_params['beta_schedule']} is not implemented"
            )

    @Worker.timer("predict")
    def predict(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval", "task2_imagined_eval"] = "train",
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        kwargs = (
            self._train_sampling_params
            if mode == "train"
            else self._eval_sampling_params
        )

        if SupportedModel(self.model_cfg.model_type) in [
            SupportedModel.OPENPI,
            SupportedModel.MLP_POLICY,
            SupportedModel.GR00T,
            SupportedModel.GR00T_N1D6,
            SupportedModel.GR00T_N1D7,
            SupportedModel.GR00T_N2,
            SupportedModel.COSMOS3,
            SupportedModel.ABOT_M0,
            SupportedModel.DREAMZERO,
            SupportedModel.CNN_POLICY,
            SupportedModel.CFG_MODEL,
        ]:
            loss_type = self.algorithm_cfg.get("loss_type", "actor")
            if loss_type == "embodied_dagger":
                kwargs = {"mode": "eval"}
            else:
                kwargs = {"mode": mode}

        if (
            mode == "train"
            and SupportedModel(self.model_cfg.model_type)
            in {SupportedModel.GR00T_N2, SupportedModel.COSMOS3}
            and self.algorithm_cfg.get("critic_free", False)
            and self.algorithm_cfg.get("adv_type") in {"discounted_mc", "grpo"}
        ):
            kwargs["compute_values"] = False

        if SupportedModel(self.model_cfg.model_type) in [
            SupportedModel.CNN_POLICY,
            SupportedModel.FLOW_POLICY,
            SupportedModel.MLP_POLICY,
        ]:
            kwargs["return_obs"] = not hasattr(self.hf_model, "q_head")

        only_save_expert = self.algorithm_cfg.get("dagger", {}).get(
            "only_save_expert", True
        )

        if mode == "train" and self.expert_model is not None:
            # training with expert model. Beta-probability acting.
            use_expert = torch.rand(1).item() < self._dagger_sampling_params["beta"]
        else:
            use_expert = False

        with torch.no_grad():
            expert_label_flag = False
            # Decide which model to act via use_expert
            if use_expert:
                actions, result = self.expert_model.predict_action_batch(
                    env_obs=env_obs,
                    **kwargs,
                )
                expert_label_flag = True
            else:
                actions, result = self.hf_model.predict_action_batch(
                    env_obs=env_obs,
                    **kwargs,
                )

            # Decide re-label or not
            if (
                not only_save_expert  # only re-label in classic dagger mode
                and not use_expert  # only re-label if not using expert
                and self.expert_model is not None  # only re-label if expert exists
                and mode == "train"  # only re-label in train mode
            ):
                _, expert_result = self.expert_model.predict_action_batch(
                    env_obs=env_obs,
                    **kwargs,
                )
                expert_forward_inputs = expert_result["forward_inputs"]
                expert_target = expert_forward_inputs.get(
                    "model_action", expert_forward_inputs.get("action")
                )
                if expert_target is not None:
                    result["forward_inputs"]["model_action"] = expert_target
                expert_label_flag = True

        if isinstance(actions, np.ndarray):
            actions = torch.from_numpy(actions)

        result["expert_label_flag"] = bool(expert_label_flag)
        return actions, result

    def get_bootstrap_values(
        self, final_obs: dict[str, Any] | None
    ) -> torch.Tensor | None:
        if (
            self.algorithm_cfg.get("critic_free", False)
            and self.algorithm_cfg.get("adv_type") in {"discounted_mc", "grpo"}
        ):
            return None
        if final_obs is None:
            return None
        if not (
            hasattr(self.hf_model, "value_head") or hasattr(self.hf_model, "q_head")
        ):
            return None
        with torch.no_grad():
            actions, result = self.predict(final_obs)
            if "prev_values" in result and result["prev_values"] is not None:
                final_values = result["prev_values"]
            else:
                final_values = torch.zeros_like(actions[:, :1], dtype=torch.float32)
        return final_values[:, :1].cpu().contiguous()

    def _logprob_contract_active(self) -> bool:
        return (
            self._logprob_contract_enabled
            and self._global_step == self._logprob_contract_step
        )

    def _maybe_record_rollout_self_replay(self, result: dict[str, Any]) -> None:
        if not self._logprob_contract_active():
            return
        model_type = SupportedModel(self.model_cfg.model_type)
        if model_type not in {SupportedModel.GR00T_N2, SupportedModel.COSMOS3}:
            raise ValueError("logprob contract gate requires GR00T_N2 or Cosmos3")

        prev_logprobs = result.get("prev_logprobs")
        forward_inputs = result.get("forward_inputs")
        if not isinstance(prev_logprobs, torch.Tensor) or not isinstance(
            forward_inputs, dict
        ):
            raise ValueError(
                "rollout self-replay requires log-probs and forward inputs"
            )
        shared_global_batch_step = (
            self.algorithm_cfg.get("k_ratio_mode", None) == "onestep_denoise_log"
            and self.algorithm_cfg.get("denoise_step_scope", None) == "global_batch"
        )
        selected_denoise_step = None
        if shared_global_batch_step:
            missing_steps = [
                step
                for step in range(self._stochastic_denoise_step_count())
                if str(step) not in self._logprob_contract_self_denoise_histogram
            ]
            if not missing_steps:
                return
            step = missing_steps[0]
            selected_denoise_step = step
        else:
            denoise_inds = forward_inputs.get("denoise_inds")
            if not isinstance(denoise_inds, torch.Tensor):
                raise ValueError("rollout self-replay requires denoise indices")
            unique_steps = torch.unique(denoise_inds[:, 0].detach().cpu())
            if unique_steps.numel() != 1:
                raise ValueError("rollout self-replay batch must use one denoise step")
            step = int(unique_steps.item())
            if step not in range(self._stochastic_denoise_step_count()):
                raise ValueError(
                    f"invalid stochastic denoise step for self-replay: {step}"
                )
        step_key = str(step)
        if step_key in self._logprob_contract_self_denoise_histogram:
            return

        replay_kwargs = {}
        if selected_denoise_step is not None:
            replay_kwargs["selected_denoise_step"] = selected_denoise_step
        with torch.no_grad():
            replay = self.hf_model(
                forward_inputs=forward_inputs,
                prev_logprobs=prev_logprobs,
                compute_logprobs=True,
                compute_entropy=False,
                compute_values=False,
                use_cache=False,
                k_ratio_mode=self.algorithm_cfg.get("k_ratio_mode", None),
                **replay_kwargs,
            )
        replay_logprobs = replay["logprobs"].detach().float()
        replay_rollout_logprobs = replay["prev_logprobs"].detach().float()
        stats = compute_logprob_contract_stats(
            replay_logprobs,
            replay_rollout_logprobs,
            None,
            float(self.algorithm_cfg.clip_ratio_low),
            float(self.algorithm_cfg.clip_ratio_high),
        )
        self._logprob_contract_self_stats.append(stats)
        self._logprob_contract_self_denoise_histogram[step_key] = stats.count

    def get_rollout_logprob_contract_result(self) -> dict[str, Any]:
        if not self._logprob_contract_active():
            raise RuntimeError(
                "rollout logprob contract result requested off gate step"
            )
        merged = merge_logprob_contract_stats(self._logprob_contract_self_stats)
        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "stats": logprob_contract_payload(merged),
            "denoise_histogram": dict(self._logprob_contract_self_denoise_histogram),
        }

    def _stochastic_denoise_step_count(self) -> int:
        direct_count = getattr(self.hf_model, "stochastic_denoise_step_count", None)
        if callable(direct_count):
            return int(direct_count())
        rl_head = getattr(self.hf_model, "rl_head", None)
        if rl_head is not None and hasattr(rl_head, "stochastic_denoise_step_count"):
            return int(rl_head.stochastic_denoise_step_count())
        model_cfg = getattr(self, "model_cfg", None)
        if model_cfg is None:
            model_cfg = self.cfg.get("actor", {}).get("model", {})
        num_steps = int(model_cfg.get("num_steps", 4))
        rl_head_cfg = model_cfg.get("rl_head_config", {})
        return n2_stochastic_denoise_step_count(
            num_steps, rl_head_cfg.get("noise_method", "flow_sde")
        )

    def _maybe_attach_preupdate_self_replay(self, result: dict[str, Any]) -> None:
        if not self._preupdate_self_replay_enabled:
            return
        if not isinstance(result.get("prev_logprobs"), torch.Tensor):
            raise ValueError("preupdate self-replay requires rollout log-probs")
        forward_inputs = result.get("forward_inputs")
        if not isinstance(forward_inputs, dict):
            raise ValueError("preupdate self-replay requires forward inputs")
        denoise_inds = forward_inputs.get("denoise_inds")
        if not isinstance(denoise_inds, torch.Tensor):
            raise ValueError("preupdate self-replay requires denoise indices")
        require_boundary_summaries = bool(
            self.cfg.get("runner", {})
            .get("preupdate_diagnostic", {})
            .get("require_boundary_summaries", True)
        )

        k_ratio_mode = self.algorithm_cfg.get("k_ratio_mode", None)
        per_step = k_ratio_mode == "per_step"
        shared_global_batch_step = (
            k_ratio_mode == "onestep_denoise_log"
            and self.algorithm_cfg.get("denoise_step_scope", None) == "global_batch"
        )
        stochastic_steps = set(range(self._stochastic_denoise_step_count()))
        selected_denoise_step = None
        if per_step:
            old_reduced = self.hf_model._per_step_logprobs(
                result["prev_logprobs"]
            ).float()
            selected = not stochastic_steps.issubset(
                self._preupdate_self_replayed_steps
            )
        elif shared_global_batch_step:
            missing_steps = sorted(
                stochastic_steps - self._preupdate_self_replayed_steps
            )
            selected = bool(missing_steps)
            selected_denoise_step = missing_steps[0] if selected else 0
            replay_denoise_inds = torch.full(
                (result["prev_logprobs"].shape[0], 1),
                selected_denoise_step,
                dtype=torch.long,
                device=result["prev_logprobs"].device,
            )
            old_reduced = self.hf_model._onestep_denoise_logprobs(
                result["prev_logprobs"],
                replay_denoise_inds,
                is_replay=False,
            ).float()
        else:
            unique_steps = torch.unique(denoise_inds[:, 0].detach().cpu())
            if unique_steps.numel() != 1:
                raise ValueError(
                    "preupdate rollout batch must contain one denoise index"
                )
            step = int(unique_steps.item())
            if step < 0 or step >= self._stochastic_denoise_step_count():
                raise ValueError(
                    "preupdate self-replay requires a stochastic denoise index"
                )
            old_reduced = self.hf_model._reduce_logprobs(
                result["prev_logprobs"],
                denoise_inds,
                is_replay=False,
            ).float()
            selected = step not in self._preupdate_self_replayed_steps
        mask = torch.full(
            (old_reduced.shape[0], 1),
            selected,
            dtype=torch.bool,
            device=old_reduced.device,
        )
        if selected:
            replay_kwargs = {}
            if selected_denoise_step is not None:
                replay_kwargs["selected_denoise_step"] = selected_denoise_step
            with torch.no_grad():
                replay = self.hf_model(
                    forward_inputs=forward_inputs,
                    prev_logprobs=result["prev_logprobs"],
                    compute_logprobs=True,
                    compute_entropy=False,
                    compute_values=False,
                    use_cache=False,
                    k_ratio_mode=k_ratio_mode,
                    **replay_kwargs,
                )
            replay_old = replay["prev_logprobs"].detach().float()
            replay_new = replay["logprobs"].detach().float()
            if (
                replay_old.shape != old_reduced.shape
                or replay_new.shape != old_reduced.shape
            ):
                raise ValueError(
                    "preupdate self-replay log-prob shape does not match rollout"
                )
            if per_step:
                self._preupdate_self_replayed_steps.update(stochastic_steps)
            else:
                self._preupdate_self_replayed_steps.add(
                    selected_denoise_step if selected_denoise_step is not None else step
                )
        else:
            replay_old = torch.zeros_like(old_reduced)
            replay_new = torch.zeros_like(old_reduced)
            replay = {}

        self_replay_step = -1
        if selected and selected_denoise_step is not None:
            self_replay_step = selected_denoise_step
        elif selected and not per_step:
            self_replay_step = step
        forward_inputs["__preupdate_self_replay_mask"] = mask
        forward_inputs["__preupdate_self_denoise_steps"] = torch.full(
            (old_reduced.shape[0], 1),
            self_replay_step,
            dtype=torch.long,
            device=old_reduced.device,
        )
        forward_inputs["__preupdate_self_old_logprobs"] = replay_old
        forward_inputs["__preupdate_self_logprobs"] = replay_new
        summaries = replay.get("preupdate_summaries", {})
        templates = getattr(self, "_preupdate_self_summary_templates", {})
        if selected:
            if not summaries:
                if require_boundary_summaries:
                    raise ValueError(
                        "preupdate self-replay requires boundary summaries"
                    )
            else:
                if not templates:
                    templates = {
                        name: summary.detach()[:1].clone()
                        for name, summary in summaries.items()
                    }
                    self._preupdate_self_summary_templates = templates
                if set(summaries) != set(templates):
                    raise ValueError(
                        "preupdate self-replay boundary summary keys changed"
                    )

        for name, template in templates.items():
            if selected and summaries:
                summary = summaries[name].detach()
                expected_shape = (old_reduced.shape[0], *template.shape[1:])
                if tuple(summary.shape) != expected_shape:
                    raise ValueError(
                        "preupdate self-replay boundary summary shape changed"
                    )
            else:
                summary = template.new_zeros(
                    (old_reduced.shape[0], *template.shape[1:])
                )
            forward_inputs[f"__preupdate_self_{name}"] = summary

    def _assert_preupdate_self_replay_coverage(self) -> None:
        if not self._preupdate_self_replay_enabled:
            return
        expected_steps = set(range(self._stochastic_denoise_step_count()))
        missing_steps = sorted(expected_steps - self._preupdate_self_replayed_steps)
        unexpected_steps = sorted(self._preupdate_self_replayed_steps - expected_steps)
        if missing_steps or unexpected_steps:
            raise RuntimeError(
                "incomplete preupdate self-replay coverage; "
                f"missing denoise steps: {missing_steps}; "
                f"unexpected denoise steps: {unexpected_steps}"
            )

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
        model_type = SupportedModel(self.cfg.rollout.model.model_type)
        if model_type == SupportedModel.COSMOS3:
            fingerprint = fingerprint_cosmos3_sync_state(
                state_dict,
                collect_param_names_need_sync(self.hf_model),
                transport_dtype=transport_dtype,
            )
        elif model_type == SupportedModel.GR00T_N2:
            fingerprint = fingerprint_named_state(
                state_dict,
                N2_PREUPDATE_FINGERPRINT_STATE_KEYS,
                transport_dtype=transport_dtype,
            )
            fingerprint.update(fingerprint_vae_scale(self.hf_model))
            fingerprint.update(fingerprint_n2_execution_config(self.hf_model))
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

    def _preupdate_denoise_histogram(self, steps: torch.Tensor) -> dict[str, int]:
        if self.cfg.algorithm.get("k_ratio_mode", None) == "per_step":
            return {
                str(step): int(steps.numel())
                for step in range(self._stochastic_denoise_step_count())
            }
        unique, counts = torch.unique(steps.detach().cpu().long(), return_counts=True)
        return {
            str(int(step)): int(count)
            for step, count in zip(unique.tolist(), counts.tolist())
        }

    def run_preupdate_capsule_on_policy_check(
        self,
        root: str,
        expected_sha256: str | dict[str, str],
    ) -> dict[str, Any]:
        if isinstance(expected_sha256, dict):
            expected_sha256 = expected_sha256[str(int(self._rank))]
        batch = load_preupdate_capsule(
            root,
            rank=int(self._rank),
            expected_sha256=expected_sha256,
        )
        prev_logprobs = batch["prev_logprobs"]
        sample_count = prev_logprobs.shape[0] * prev_logprobs.shape[1]
        micro_batch_size = int(self.cfg.actor.micro_batch_size)
        if sample_count % micro_batch_size:
            raise ValueError(
                "live rollout replay sample count must divide micro batch size"
            )

        order = torch.arange(sample_count)
        replay_batch = _flatten_preupdate_capsule(batch, order)
        micro_batches = split_dict_to_chunk(
            replay_batch,
            sample_count // micro_batch_size,
        )
        mode_stats = []
        activation_abs_max: dict[str, float] = {}
        if self.enable_offload:
            self.reload_model()
        try:
            self.hf_model.eval()
            for micro_batch in micro_batches:
                micro_batch = put_tensor_device(micro_batch, self.device)
                with torch.no_grad():
                    output = self.hf_model(
                        forward_inputs=micro_batch["forward_inputs"],
                        prev_logprobs=micro_batch["prev_logprobs"],
                        compute_logprobs=True,
                        compute_entropy=False,
                        compute_values=False,
                        use_cache=False,
                        k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                    )
                mode_stats.append(
                    compute_preupdate_stats(
                        output["logprobs"].float(),
                        output["prev_logprobs"].float(),
                        micro_batch.get("loss_mask"),
                        float(self.cfg.algorithm.clip_ratio_low),
                        float(self.cfg.algorithm.clip_ratio_high),
                        k_ratio_mode=self.cfg.algorithm.get("k_ratio_mode", None),
                    )
                )
                summaries = output.get("preupdate_summaries")
                if not isinstance(summaries, dict) or not summaries:
                    raise ValueError("live rollout replay requires boundary summaries")
                for name, live_summary in summaries.items():
                    stored_summary = micro_batch["forward_inputs"][
                        f"__preupdate_rollout_{name}"
                    ]
                    live_summary = live_summary.detach().float().cpu()
                    stored_summary = stored_summary.detach().float().cpu()
                    if live_summary.shape != stored_summary.shape:
                        raise ValueError(f"live rollout summary shape mismatch: {name}")
                    key = f"rollout_live_vs_rollout/{name}"
                    delta = float((live_summary - stored_summary).abs().max().item())
                    activation_abs_max[key] = max(
                        activation_abs_max.get(key, 0.0),
                        delta,
                    )
        finally:
            if self.enable_offload:
                self.offload_model()

        merged = merge_preupdate_stats(mode_stats)
        steps = batch["forward_inputs"]["denoise_inds"].reshape(-1).long()
        canonical_order = order.long().sort().values.contiguous()
        original = {
            "count": merged.count,
            "logratio_sum": merged.logratio_sum,
            "logratio_abs_sum": merged.logratio_abs_sum,
            "logratio_abs_max": merged.logratio_abs_max,
            "ratio_clip_count": merged.ratio_clip_count,
            "denoise_histogram": self._preupdate_denoise_histogram(steps),
            "source_index_sha256": hashlib.sha256(
                canonical_order.numpy().tobytes()
            ).hexdigest(),
            "activation_abs_max": activation_abs_max,
        }
        return {
            "rank": int(self._rank),
            "policy_version": int(self.version),
            "execution_worker": "rollout_non_fsdp",
            "modes": {"original": original},
        }

    async def sync_model_from_actor(self):
        """Sync model parameters from the actor worker."""

        async def recv_func() -> Any:
            return await self.broadcast(
                None,
                groups=[
                    (self.actor_group_name, self.actor_weight_src_rank),
                    (self._group_name, self._weight_sync_rollout_ranks),
                ],
                src=(self.actor_group_name, self.actor_weight_src_rank),
                async_op=True,
                options=self._sync_weight_comm_options,
            ).async_wait()

        async def send_func(data: Any) -> None:
            if not self._weight_sync_is_sender:
                return
            actor_world_size = self.placement.get_world_size("actor")
            for actor_rank in range(actor_world_size):
                await self.send(
                    data,
                    dst_group_name=self.actor_group_name,
                    dst_rank=actor_rank,
                    async_op=True,
                    options=self._sync_weight_comm_options,
                ).async_wait()

        if not self.weight_syncer.receiver_initialized():
            await self.weight_syncer.init_receiver(
                state_dict=self.hf_model.state_dict(),
                recv=recv_func,
                send=send_func,
            )

        applied_version = await self.weight_syncer.apply(self.hf_model, recv_func)
        self.version = applied_version
        self._reset_n2_rollout_rng(applied_version)
        self._cache_preupdate_sync_fingerprint(self.hf_model.state_dict())
        if self.finished_episodes is None:
            self.finished_episodes = (
                self.version * self.total_num_train_envs * self.rollout_epoch
            )
        if hasattr(self.hf_model, "set_global_step"):
            self.hf_model.set_global_step(applied_version)

        gc.collect()
        self.torch_platform.empty_cache()
        if self.enable_offload:
            return {
                "rank": int(self._rank),
                "policy_version": int(self.version),
                "allocated_bytes": int(self.torch_platform.memory_allocated()),
                "reserved_bytes": int(self.torch_platform.memory_reserved()),
            }
        return None

    @Worker.timer("generate_one_epoch")
    async def generate_one_epoch(self, input_channel: Channel, output_channel: Channel):
        self.update_dagger_beta()
        for _ in range(self.n_train_chunk_steps):
            for _ in range(self.num_pipeline_stages):
                env_output = await self.recv_env_output(
                    input_channel=input_channel,
                    tag="train_rollout_results",
                    batch_size=self.train_batch_size,
                )
                actions, result = self.predict(env_output["obs"])
                self._maybe_record_rollout_self_replay(result)
                self._maybe_attach_preupdate_self_replay(result)

                save_flags = None
                if result.get("expert_label_flag", False):
                    save_flags = torch.full(
                        (actions.shape[0], self.model_cfg.num_action_chunks),
                        True,
                        dtype=torch.bool,
                        device=actions.device,
                    )
                rollout_result = RolloutResult(
                    actions=actions,
                    prev_logprobs=result["prev_logprobs"]
                    if self.collect_prev_infos
                    else None,
                    prev_values=result["prev_values"]
                    if self.collect_prev_infos
                    else None,
                    bootstrap_values=self.get_bootstrap_values(
                        env_output.get("final_obs", None)
                    ),
                    save_flags=save_flags,
                    forward_inputs=result["forward_inputs"],
                    versions=torch.full_like(
                        result["prev_logprobs"],
                        float(self.version),
                        dtype=torch.float32,
                    ),
                )
                self.send_rollout_result(
                    output_channel=output_channel,
                    rollout_result=rollout_result,
                    tag="train_rollout_results",
                    batch_size=self.train_batch_size,
                    split_fn=self._split_rollout_result,
                )
        for _ in range(self.num_pipeline_stages):
            env_output = await self.recv_env_output(
                input_channel=input_channel,
                tag="train_rollout_results",
                batch_size=self.train_batch_size,
            )
            actions, result = self.predict(env_output["obs"])

            rollout_result = RolloutResult(
                actions=actions,
                prev_values=result["prev_values"] if self.collect_prev_infos else None,
                bootstrap_values=self.get_bootstrap_values(
                    env_output.get("final_obs", None)
                ),
            )
            self.send_rollout_result(
                output_channel=output_channel,
                rollout_result=rollout_result,
                tag="train_rollout_results",
                batch_size=self.train_batch_size,
                split_fn=self._split_rollout_result,
            )

    @Worker.timer("rollout/generate")
    async def generate(
        self,
        input_channel: Channel,
        output_channel: Channel,
        rollout_epoch: int | None = None,
        defer_offload: bool = False,
    ):
        effective_rollout_epoch = (
            self.rollout_epoch if rollout_epoch is None else rollout_epoch
        )
        if (
            type(effective_rollout_epoch) is not int
            or not 1 <= effective_rollout_epoch <= self.rollout_epoch
        ):
            raise ValueError(
                "training rollout epoch must be between one and the configured epoch"
            )
        if self.enable_offload:
            self.reload_model()

        for _ in tqdm(
            range(effective_rollout_epoch),
            desc="Generating Rollout Epochs",
            disable=(self._rank != 0),
        ):
            await self.generate_one_epoch(input_channel, output_channel)

        self._assert_preupdate_self_replay_coverage()

        if self.enable_offload and not defer_offload:
            self.offload_model()

    @Worker.timer("rollout/offload_after_batch")
    def offload_after_rollout_batch(self) -> dict[str, int]:
        """Apply the configured rollout offload once after terminal RM scoring."""
        if not self.enable_offload:
            raise RuntimeError("rollout batch offload requires rollout.enable_offload")
        self.offload_model()
        return {
            "rank": int(self._rank),
            "allocated_bytes": int(self.torch_platform.memory_allocated()),
            "reserved_bytes": int(self.torch_platform.memory_reserved()),
        }

    async def evaluate(self, input_channel: Channel, output_channel: Channel):
        if self.enable_offload:
            self.reload_model()
        self._reset_evaluation_rng()
        if self.env_decoupled_mode:
            deterministic_evaluation = bool(
                self.cfg.get("algorithm", {}).get(
                    "deterministic_evaluation_rng", False
                )
            )
            while True:
                (
                    env_output,
                    split_sizes,
                ) = await self.recv_from_and_record_batch_routes_with_timeout(
                    group_name=self.cfg.env.group_name,
                    channel=input_channel,
                    tag="rollout_results",
                    batch_size=self.eval_batch_size,
                    merge_fn=self._merge_obs_batches,
                    infer_batch_size_fn=self._infer_env_batch_size,
                    timeout_time=300.0 if deterministic_evaluation else 0.02,
                    recv_queue_size=self.rollout_queue_size,
                )
                if (
                    deterministic_evaluation
                    and sum(split_sizes) != self.per_node_eval_batch_size
                ):
                    raise RuntimeError(
                        "deterministic evaluation requires the complete fixed "
                        f"per-rank batch of {self.per_node_eval_batch_size} env "
                        f"shards, received split sizes {split_sizes}"
                    )
                actions, _ = self.predict(env_output["obs"], mode="eval")
                if isinstance(actions, torch.Tensor):
                    actions = actions.detach().cpu().contiguous()
                self.send_to_recorded_batch_routes(
                    group_name=self.cfg.env.group_name,
                    channel=output_channel,
                    data=actions,
                    tag="rollout_results",
                    split_sizes=split_sizes,
                )
        else:
            for _ in tqdm(
                range(self.eval_rollout_epoch),
                desc="Evaluating Rollout Epochs",
                disable=(self._rank != 0),
            ):
                for _ in range(self.n_eval_chunk_steps):
                    for _ in range(self.num_pipeline_stages):
                        env_output = await self.recv_env_output(
                            input_channel=input_channel,
                            tag="eval_rollout_results",
                            batch_size=self.eval_batch_size,
                        )
                        actions, _ = self.predict(env_output["obs"], mode="eval")
                        if isinstance(actions, torch.Tensor):
                            actions = actions.detach().cpu().contiguous()
                        self.send_rollout_result(
                            output_channel=output_channel,
                            rollout_result=actions,
                            tag="eval_rollout_results",
                            batch_size=self.eval_batch_size,
                        )

            if self.enable_offload:
                self.offload_model()

    async def evaluate_task2_imagined(
        self, input_channel: Channel, output_channel: Channel
    ) -> dict[str, int]:
        """Generate one deterministic 64-lane Task2 imagined exact-50 wave."""
        if (
            self.cfg.env.train.env_type != "cosmos3_edge_imagined_task2"
            or self._world_size != 8
            or self.train_batch_size != 64
            or self.per_node_train_batch_size != 8
            or self.n_train_chunk_steps != 15
            or self.num_pipeline_stages != 1
        ):
            raise RuntimeError("Task2 imagined evaluation geometry differs")
        if self.enable_offload:
            self.reload_model()
        self._reset_evaluation_rng()
        for _ in range(15):
            env_output = await self.recv_env_output(
                input_channel=input_channel,
                tag="task2_imagined_eval_rollout_results",
                batch_size=self.train_batch_size,
            )
            actions, result = self.predict(
                env_output["obs"], mode="task2_imagined_eval"
            )
            forward_inputs = result.get("forward_inputs")
            if not isinstance(forward_inputs, dict) or not isinstance(
                forward_inputs.get("action_chain"), torch.Tensor
            ):
                raise RuntimeError(
                    "Task2 imagined evaluation omitted the full action_chain"
                )
            rollout_result = RolloutResult(
                actions=actions,
                forward_inputs=forward_inputs,
            )
            self.send_rollout_result(
                output_channel=output_channel,
                rollout_result=rollout_result,
                tag="task2_imagined_eval_rollout_results",
                batch_size=self.train_batch_size,
                split_fn=self._split_rollout_result,
            )
        if self.enable_offload:
            self.offload_model()
        return {
            "policy_version": int(self.version),
            "rank": int(self._rank),
            "trajectory_count": int(self.per_node_train_batch_size),
        }

    async def evaluate_task2_paired_audit(
        self, input_channel: Channel, output_channel: Channel
    ) -> dict[str, int]:
        """Generate deterministic raw and simulator actions for two exact50 waves."""
        if (
            self.cfg.env.train.env_type != "cosmos3_edge_imagined_task2"
            or self._world_size != 8
            or self.eval_batch_size != 32
            or self.per_node_eval_batch_size != 4
            or self.eval_rollout_epoch != 2
            or self.n_eval_chunk_steps != 15
            or self.num_pipeline_stages != 1
        ):
            raise RuntimeError("Task2 paired-audit rollout geometry differs")
        if self.enable_offload:
            self.reload_model()
        self._reset_evaluation_rng()
        for _wave in range(2):
            for _chunk in range(15):
                env_output = await self.recv_env_output(
                    input_channel=input_channel,
                    tag="task2_paired_audit_rollout_results",
                    batch_size=self.eval_batch_size,
                )
                actions, result = self.predict(
                    env_output["obs"], mode="task2_imagined_eval"
                )
                forward_inputs = result.get("forward_inputs")
                if not isinstance(forward_inputs, dict) or not isinstance(
                    forward_inputs.get("action_chain"), torch.Tensor
                ):
                    raise RuntimeError("Task2 paired audit omitted action_chain")
                self.send_rollout_result(
                    output_channel=output_channel,
                    rollout_result=RolloutResult(
                        actions=actions,
                        forward_inputs=forward_inputs,
                    ),
                    tag="task2_paired_audit_rollout_results",
                    batch_size=self.eval_batch_size,
                    split_fn=self._split_rollout_result,
                )
        if self.enable_offload:
            self.offload_model()
        return {
            "policy_version": int(self.version),
            "rank": int(self._rank),
            "trajectory_capacity": 8,
        }

    def offload_model(self):
        if self.enable_cuda_graph:
            self.hf_model.release_cuda_graph()
        self.hf_model.to("cpu")
        self.torch_platform.empty_cache()

    def reload_model(self):
        self.hf_model.to(self.device)
        if self.enable_cuda_graph:
            self.hf_model.capture_cuda_graph(
                train_batch_size=self.per_node_train_batch_size,
                eval_batch_size=self.per_node_eval_batch_size,
            )

    @staticmethod
    def _infer_env_batch_size(obs_batch: dict[str, Any]) -> int:
        obs = obs_batch["obs"] if "obs" in obs_batch else obs_batch
        for key in ("states", "main_images", "task_descriptions"):
            value = obs.get(key)
            if isinstance(value, torch.Tensor):
                return value.shape[0]
            if isinstance(value, list):
                return len(value)
        raise ValueError("Cannot infer batch size from env obs.")

    @staticmethod
    def _merge_obs_batches(obs_batches: list[dict[str, Any]]) -> dict[str, Any]:
        if not obs_batches:
            return {}
        obs_dicts = [
            obs_batch["obs"] if "obs" in obs_batch else obs_batch
            for obs_batch in obs_batches
        ]
        final_obs_list = [obs_batch.get("final_obs", None) for obs_batch in obs_batches]

        def _merge_obs_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
            merged: dict[str, Any] = {}
            for key in dicts[0].keys():
                values = [obs_dict[key] for obs_dict in dicts]
                first_non_none = next(
                    (value for value in values if value is not None), None
                )
                if first_non_none is None:
                    merged[key] = None
                elif isinstance(first_non_none, torch.Tensor):
                    merged[key] = torch.cat(values, dim=0)
                elif isinstance(first_non_none, list):
                    merged[key] = [item for sublist in values for item in sublist]
                else:
                    merged[key] = values
            return merged

        merged_obs = _merge_obs_dicts(obs_dicts)
        merged_final_obs = None
        if any(final_obs is not None for final_obs in final_obs_list):
            final_obs_or_obs = [
                final_obs if final_obs is not None else obs_dict
                for obs_dict, final_obs in zip(obs_dicts, final_obs_list)
            ]
            merged_final_obs = _merge_obs_dicts(final_obs_or_obs)

        return {"obs": merged_obs, "final_obs": merged_final_obs}

    def _split_rollout_result(
        self, rollout_result: RolloutResult, sizes: list[int]
    ) -> list[RolloutResult]:
        def _split_optional_tensor(
            tensor: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, ...]:
            if tensor is None:
                return tuple(None for _ in sizes)
            return tuple(torch.split(tensor, sizes, dim=0))

        split_actions = _split_optional_tensor(rollout_result.actions)
        split_prev_logprobs = _split_optional_tensor(rollout_result.prev_logprobs)
        split_prev_values = _split_optional_tensor(rollout_result.prev_values)
        split_bootstrap_values = _split_optional_tensor(rollout_result.bootstrap_values)
        split_save_flags = _split_optional_tensor(rollout_result.save_flags)
        split_versions = _split_optional_tensor(rollout_result.versions)
        # ``forward_inputs`` is model-defined and not necessarily a flat dict of
        # batched tensors: GR00T-N2 carries the collated processor output, which
        # nests dicts and per-sample lists alongside batched tensors. Use the
        # canonical recursive splitter (tensors split on dim 0, lists sliced,
        # nested dicts recursed, scalars broadcast) so the rollout worker stays
        # model-agnostic and consistent with cat/stack_list_of_dict_tensor.
        split_forward_inputs = (
            [{} for _ in sizes]
            if not rollout_result.forward_inputs
            else split_dict(rollout_result.forward_inputs, sizes, dim=0)
        )

        return [
            RolloutResult(
                actions=split_actions[idx],
                prev_logprobs=split_prev_logprobs[idx],
                prev_values=split_prev_values[idx],
                bootstrap_values=split_bootstrap_values[idx],
                save_flags=split_save_flags[idx],
                forward_inputs=split_forward_inputs[idx],
                versions=split_versions[idx],
            )
            for idx in range(len(sizes))
        ]

    def set_global_step(self, global_step: int):
        self._global_step = int(global_step)
        self._logprob_contract_self_stats.clear()
        self._logprob_contract_self_denoise_histogram.clear()
        self._preupdate_self_replayed_steps.clear()
        if hasattr(self.hf_model, "set_global_step"):
            self.hf_model.set_global_step(global_step)
