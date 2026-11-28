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
import logging
import math
import os
import queue
import shutil
import socket
import tempfile
import threading
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

import torch
from omegaconf import OmegaConf
from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig

from rlinf.scheduler import Channel
from rlinf.scheduler import WorkerGroupFuncResult as Handle
from rlinf.utils.checkpoint_storage import (
    GROOT_N2_POLICY_CONFIG_FILES,
    TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME,
    claim_s3_checkpoint_run,
    finalize_s3_checkpoint,
    finalize_s3_dcp_checkpoint,
    finalize_s3_groot_n2_legacy_policy_checkpoint,
    finalize_s3_groot_n2_policy_configs,
    is_s3_checkpoint_uri,
    join_checkpoint_path,
    read_s3_json,
    require_empty_s3_checkpoint_prefix,
    validate_s3_checkpoint,
    write_s3_json_exclusive,
)
from rlinf.utils.cosmos3_libero_results import (
    write_cosmos3_live_eval_sync_receipt,
)
from rlinf.utils.dcp_eval_weights import export_s3_dcp_eval_weights
from rlinf.utils.distributed import ScopedTimer
from rlinf.utils.embodied_group_refill import get_retained_trajectory_batch_size
from rlinf.utils.embodied_on_policy import (
    PreupdateStats,
    assert_preupdate_closure,
    finalize_preupdate_stats,
    merge_preupdate_stats,
    n2_stochastic_denoise_step_count,
    validate_preupdate_sync_fingerprints,
)
from rlinf.utils.fsdp_actor_restore_probe import (
    inspect_actor_dcp,
    validate_spatial_resume_reports,
    validate_spatial_resume_source_receipt,
    write_json_exclusive,
)
from rlinf.utils.init_state_dataset_queue import (
    InitStateQueueEntry,
    SeededInitStateDatasetQueue,
)
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics, print_metrics_table
from rlinf.utils.n2_libero_results import LIBERO_SPATIAL_TASKS
from rlinf.utils.n2_logprob_contract import (
    assert_logprob_contract_closure,
    logprob_contract_payload,
    logprob_contract_stats_from_payload,
    merge_logprob_contract_stats,
)
from rlinf.utils.n2_step0_eval_gate import (
    enforce_ppo_eval_early_stop,
    enforce_ppo_eval_success_count,
    enforce_ppo_step0_reference,
    record_step0_baseline,
)
from rlinf.utils.runner_utils import check_progress, safe_is_divisible
from rlinf.utils.s3_transfer import (
    S3_DOWNLOAD_CONCURRENCY,
    S3_ENDPOINT_URL,
    S3_STREAM_CHUNK_SIZE_BYTES,
    S3_TRANSFER_PART_SIZE_BYTES,
    S3_UPLOAD_CONCURRENCY,
)
from rlinf.utils.timers import Timer

logger = logging.getLogger(__name__)

_DEFAULT_EXPORT_MIN_TMP_FREE_BYTES = 16 * 1024**3
_FINALIZER_GRACEFUL_CANCEL_WAIT_SECONDS = 30.0
_FINALIZER_FORCE_CANCEL_WAIT_SECONDS = 10.0
_COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC_ENV = (
    "RLINF_COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC"
)
# Exact local nonempty orig-param counts derived from the sealed 204833z step0
# DCP shapes/order under its admitted full-shard8 wrapping contract.
_TASK2_STEP0_LOCAL_OPTIMIZER_STATE_COUNTS = (113, 112, 0, 1, 28, 28, 56, 96)
_TASK2_STEP0_OPTIMIZER_PARAMETER_COUNT = 322
_TASK2_STEP0_DCP_OPTIMIZER_STATE_KEY_COUNT = 966
_TASK2_FD_EULER4_SOLVER = {
    "forward_calls_per_action_chunk": 4,
    "guidance": 1.0,
    "implementation": (
        "dreamrl_cosmos3.joint_policy_fd_eval.euler4.make_euler4_sampler"
    ),
    "initial_latent_noise": "deterministic_seed_42_historical_contract",
    "name": "first_order_rectified_flow_euler",
    "oracle_sha256": (
        "ff4c667c9c8f1a4554144d07c03550c370d8be0980098abae23d0854a66436fc"
    ),
    "renoising": False,
    "sample_type": "ode",
    "seed": 42,
    "time_grid": [1.0, 0.75, 0.5, 0.25, 0.0],
}

_TASK2_CONFIG_PROVENANCE_ENV = {
    "config_seal_sha256": "TASK2_FD10000_CONFIG_SEAL_SHA256",
    "resolved_config_sha256": "TASK2_FD10000_RESOLVED_CONFIG_SHA256",
    "source_config_sha256": "TASK2_FD10000_SOURCE_CONFIG_SHA256",
}


def _is_task2_imagined_config(cfg: DictConfig) -> bool:
    return (
        OmegaConf.select(cfg, "env.train.env_type", default="")
        == "cosmos3_edge_imagined_task2"
    )


def _task2_fd10000_config_provenance(
    cfg: DictConfig,
) -> dict[str, str] | None:
    contract_cfg = cfg.runner.get(
        "task2_fd10000_imagined_checkpoint_contract", {}
    )
    if not bool(contract_cfg.get("enabled", False)):
        return None
    if "config_sha256" in contract_cfg:
        raise RuntimeError(
            "Task2 resolved-config provenance must not self-reference Hydra config"
        )
    provenance = {
        name: os.environ.get(environment_name, "")
        for name, environment_name in _TASK2_CONFIG_PROVENANCE_ENV.items()
    }
    for name, value in provenance.items():
        if (
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise RuntimeError(f"Task2 config provenance {name} is invalid")
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise RuntimeError("Task2 runtime config did not resolve to an object")
    resolved_data = (
        json.dumps(
            resolved,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    observed = hashlib.sha256(resolved_data).hexdigest()
    if observed != provenance["resolved_config_sha256"]:
        raise RuntimeError(
            "Task2 runtime resolved config differs from its sealed canonical JSON"
        )
    return provenance


def _current_ray_node_id() -> str:
    import ray

    node_id = ray.get_runtime_context().get_node_id()
    if node_id is None or not str(node_id).strip():
        raise RuntimeError("Ray runtime context did not provide a node ID")
    return str(node_id)


def _ensure_checkpoint_finalizer_staging_root(value: str | Path) -> Path:
    """Recreate an evicted run-local /tmp root on the finalizer node."""

    configured = Path(value)
    if not configured.is_absolute():
        raise RuntimeError("checkpoint finalizer staging root must be absolute")
    if configured.is_symlink():
        raise RuntimeError(
            "checkpoint finalizer staging root must not be a symbolic link"
        )
    try:
        resolved = configured.resolve(strict=True)
    except FileNotFoundError:
        parent = configured.parent.resolve(strict=True)
        if (
            not parent.is_dir()
            or not parent.is_relative_to("/tmp")
            or parent / configured.name != configured
        ):
            raise RuntimeError(
                "checkpoint finalizer staging root must be under /tmp"
            ) from None
        try:
            configured.mkdir(mode=0o700)
            configured.chmod(0o700)
        except FileExistsError:
            pass
        if configured.is_symlink():
            raise RuntimeError(
                "checkpoint finalizer staging root must not be a symbolic link"
            )
        resolved = configured.resolve(strict=True)
    if not resolved.is_dir() or not resolved.is_relative_to("/tmp"):
        raise RuntimeError("checkpoint finalizer staging root must be under /tmp")
    return resolved


def _stage_groot_n2_policy_config_dir(
    *,
    source_config_dir: str,
    staging_root: Path,
    global_step: int,
    source_dcp_uri: str,
    eval_weights_uri: str,
) -> tempfile.TemporaryDirectory:
    source = Path(source_config_dir).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise ValueError("groot_n2 policy config source must be a directory")
    temporary = tempfile.TemporaryDirectory(
        prefix=f"rlinf-policy-configs-{global_step:09d}-",
        dir=staging_root,
    )
    staged = Path(temporary.name)
    try:
        for name in GROOT_N2_POLICY_CONFIG_FILES:
            destination = staged / name
            source_path = source / name
            if source_path.is_file():
                shutil.copyfile(source_path, destination)
                continue
            if name != "training_config.json":
                raise FileNotFoundError(f"missing policy config file: {source_path}")
            fallback = {
                "eval_weights_uri": eval_weights_uri,
                "format": "rlinf_groot_n2_training_config_fallback",
                "format_version": 1,
                "global_step": global_step,
                "source_dcp_uri": source_dcp_uri,
            }
            with destination.open("x", encoding="utf-8") as handle:
                json.dump(fallback, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
        directory = os.open(staged, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        temporary.cleanup()
        raise
    return temporary


def _finalize_and_export_s3_checkpoint_task(
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    """Seal DCP, then export weights in one isolated GPU-free Ray process."""

    actual_node_id = _current_ray_node_id()
    expected_node_id = str(kwargs["expected_node_id"])
    if actual_node_id != expected_node_id:
        raise RuntimeError(
            "checkpoint finalizer ran on an unexpected Ray node: "
            f"{actual_node_id} != {expected_node_id}"
        )
    minimum_tmp_free_bytes = int(
        kwargs.get(
            "export_min_tmp_free_bytes", _DEFAULT_EXPORT_MIN_TMP_FREE_BYTES
        )
    )
    if minimum_tmp_free_bytes <= 0:
        raise ValueError("export_min_tmp_free_bytes must be positive")
    staging_root = _ensure_checkpoint_finalizer_staging_root(
        str(kwargs["eval_weights_staging_root"])
    )
    tmp_free_bytes = int(shutil.disk_usage(staging_root).free)
    if tmp_free_bytes < minimum_tmp_free_bytes:
        raise RuntimeError(
            "checkpoint finalizer has insufficient /tmp space: "
            f"{tmp_free_bytes} < {minimum_tmp_free_bytes}"
        )
    finalizer = {
        "node_id": actual_node_id,
        "host": socket.gethostname(),
        "tmp_free_bytes": tmp_free_bytes,
        "tmp_min_free_bytes": minimum_tmp_free_bytes,
    }

    source_dcp_uri = str(kwargs["source_dcp_uri"])
    global_step = int(kwargs["global_step"])
    expected_dcp_shards = int(kwargs["expected_dcp_shards"])
    expected_model_key_count = int(kwargs["expected_key_count"])
    if expected_model_key_count <= 0:
        raise ValueError("expected model key count must be positive")
    configured_optimizer_groups = kwargs.get("expected_optimizer_groups")
    expected_optimizer_groups = (
        None
        if configured_optimizer_groups is None
        else [int(index) for index in configured_optimizer_groups]
    )
    if expected_optimizer_groups is not None and (
        not expected_optimizer_groups
        or expected_optimizer_groups != sorted(set(expected_optimizer_groups))
        or any(index < 0 for index in expected_optimizer_groups)
    ):
        raise ValueError("expected optimizer groups are invalid")
    inspection = inspect_actor_dcp(
        join_checkpoint_path(source_dcp_uri, "actor"),
        expected_shards=expected_dcp_shards,
        load_source_values=False,
    )
    observed_model_key_count = inspection.get("state_counts", {}).get("model")
    if observed_model_key_count != expected_model_key_count:
        raise RuntimeError(
            "DCP model key count mismatch: "
            f"{observed_model_key_count} != {expected_model_key_count}"
        )
    if expected_optimizer_groups is not None and inspection.get(
        "sampled_optimizer_groups"
    ) != expected_optimizer_groups:
        raise RuntimeError(
            "DCP optimizer group set mismatch: "
            f"{inspection.get('sampled_optimizer_groups')} != "
            f"{expected_optimizer_groups}"
        )
    export_kwargs = dict(kwargs)
    export_kwargs.pop("expected_node_id")
    export_kwargs.pop("export_min_tmp_free_bytes", None)
    export_kwargs.pop("expected_optimizer_groups", None)
    expected_config_provenance = export_kwargs.pop("config_provenance", None)
    allow_presealed_dcp = bool(export_kwargs.pop("allow_presealed_dcp", False))
    if allow_presealed_dcp:
        dcp_receipt = validate_s3_checkpoint(
            source_dcp_uri,
            expected_dcp_shards=expected_dcp_shards,
        )
        if dcp_receipt["global_step"] != global_step:
            raise RuntimeError("presealed DCP global step does not match export request")
        if dcp_receipt.get("config_provenance") != expected_config_provenance:
            raise RuntimeError(
                "presealed DCP config provenance does not match export request"
            )
    else:
        dcp_receipt = finalize_s3_dcp_checkpoint(
            source_dcp_uri,
            global_step=global_step,
            expected_dcp_shards=expected_dcp_shards,
            code_provenance_uri=kwargs.get("code_provenance_uri"),
            config_provenance=expected_config_provenance,
        )
    policy_config_output_uri = export_kwargs.pop("policy_config_output_uri", None)
    policy_config_source_path = export_kwargs.pop("policy_config_source_path", None)
    legacy_policy_checkpoint_uri = export_kwargs.pop(
        "legacy_policy_checkpoint_uri",
        None,
    )
    export_kwargs.pop("eval_weights_staging_root")
    export_kwargs["staging_root"] = str(staging_root)
    if legacy_policy_checkpoint_uri is not None:
        if str(export_kwargs.get("export_contract", "rlinf")) != "groot_n2":
            raise RuntimeError(
                "legacy policy checkpoint requires export_contract=groot_n2"
            )
        export_kwargs["legacy_model_output_uri"] = join_checkpoint_path(
            str(legacy_policy_checkpoint_uri),
            "model.safetensors",
        )
    if policy_config_output_uri is not None or legacy_policy_checkpoint_uri is not None:
        if str(export_kwargs.get("export_contract", "rlinf")) != "groot_n2":
            raise RuntimeError(
                "GrootN2 policy sidecars require export_contract=groot_n2"
            )
        if policy_config_source_path is None:
            raise RuntimeError("groot_n2 policy config source path is not configured")
    if policy_config_output_uri is not None and export_kwargs["output_uri"] is None:
        raise RuntimeError("policy config export requires eval-weight output")
    eval_receipt = export_s3_dcp_eval_weights(**export_kwargs)
    policy_config_receipt = None
    legacy_policy_checkpoint_receipt = None
    if policy_config_output_uri is not None:
        staged_policy_configs = _stage_groot_n2_policy_config_dir(
            source_config_dir=str(policy_config_source_path),
            staging_root=staging_root,
            global_step=global_step,
            source_dcp_uri=source_dcp_uri,
            eval_weights_uri=str(eval_receipt["eval_weights_uri"]),
        )
        with staged_policy_configs as staged_dir:
            policy_config_receipt = finalize_s3_groot_n2_policy_configs(
                str(policy_config_output_uri),
                source_config_dir=staged_dir,
                global_step=global_step,
                source_dcp_uri=source_dcp_uri,
                eval_weights_uri=str(eval_receipt["eval_weights_uri"]),
                eval_manifest_sha256=str(eval_receipt["manifest_sha256"]),
            )
    if legacy_policy_checkpoint_uri is not None:
        legacy_model = eval_receipt.get("legacy_model")
        if not isinstance(legacy_model, dict):
            raise RuntimeError("legacy model upload receipt is missing")
        policy_reference_uri = eval_receipt.get("eval_weights_uri")
        if policy_reference_uri is None:
            policy_reference_uri = legacy_model["model_uri"]
        staged_policy_configs = _stage_groot_n2_policy_config_dir(
            source_config_dir=str(policy_config_source_path),
            staging_root=staging_root,
            global_step=global_step,
            source_dcp_uri=source_dcp_uri,
            eval_weights_uri=str(policy_reference_uri),
        )
        with staged_policy_configs as staged_dir:
            legacy_policy_checkpoint_receipt = (
                finalize_s3_groot_n2_legacy_policy_checkpoint(
                    str(legacy_policy_checkpoint_uri),
                    source_config_dir=staged_dir,
                    global_step=global_step,
                    source_dcp_uri=source_dcp_uri,
                    model_uri=str(legacy_model["model_uri"]),
                    expected_model_size_bytes=int(legacy_model["size_bytes"]),
                    expected_model_etag=str(legacy_model["etag"]),
                    expected_key_count=int(legacy_model["key_count"]),
                    weight_source=str(export_kwargs["weight_source"]),
                )
            )
    receipt = {
        "dcp": dcp_receipt,
        "inspection": inspection,
        "finalizer": finalizer,
    }
    if export_kwargs["output_uri"] is not None:
        receipt["eval_weights"] = eval_receipt
    if policy_config_receipt is not None:
        receipt["policy_configs"] = policy_config_receipt
    if legacy_policy_checkpoint_receipt is not None:
        receipt["legacy_policy_checkpoint"] = legacy_policy_checkpoint_receipt
    return receipt


if TYPE_CHECKING:
    from rlinf.workers.actor.async_fsdp_sac_policy_worker import (
        AsyncEmbodiedSACFSDPPolicy,
    )
    from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor
    from rlinf.workers.actor.fsdp_nft_policy_worker import EmbodiedNFTFSDPPolicy
    from rlinf.workers.actor.fsdp_sac_policy_worker import EmbodiedSACFSDPPolicy
    from rlinf.workers.env.async_env_worker import AsyncEnvWorker
    from rlinf.workers.env.env_worker import EnvWorker
    from rlinf.workers.reward.reward_worker import EmbodiedRewardWorker
    from rlinf.workers.rollout.hf.async_huggingface_worker import (
        AsyncMultiStepRolloutWorker,
    )
    from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


@dataclass(frozen=True)
class _TrainingRolloutResult:
    env_handle: Handle
    rollout_handle: Handle
    reward_handle: Handle | None
    env_results: list[list[dict | None]]
    refill_metrics: dict[str, int]
    refill_statuses: dict[int, dict]
    attempts: int
    env_groups_per_attempt: tuple[int, ...] = ()
    candidate_capacity_per_attempt: tuple[int, ...] = ()
    offload_rows_by_role: dict[str, list[dict[str, int]]] | None = None


class EmbodiedRunner:
    def __init__(
        self,
        cfg: DictConfig,
        actor: Union[
            "EmbodiedFSDPActor",
            "EmbodiedNFTFSDPPolicy",
            "EmbodiedSACFSDPPolicy",
            "AsyncEmbodiedSACFSDPPolicy",
        ],
        rollout: Union["MultiStepRolloutWorker", "AsyncMultiStepRolloutWorker"],
        env: Union["EnvWorker", "AsyncEnvWorker"],
        reward: Union["EmbodiedRewardWorker"] = None,
        critic=None,
    ):
        self.cfg = cfg
        self._task2_config_provenance = _task2_fd10000_config_provenance(cfg)
        self.actor = actor
        self.rollout = rollout
        self.env = env
        self.critic = critic
        self.reward = reward
        self.weight_sync_interval = self.cfg.runner.weight_sync_interval
        self.overlap_env_bootstrap = bool(
            self.cfg.runner.get("overlap_env_bootstrap", False)
        )

        # Step-gated profiling: ``cluster.profiling.steps`` lists the global step
        profiling_raw = self.cfg.cluster.get("profiling", None)
        profiling_enabled = profiling_raw is not None and bool(
            profiling_raw.get("enabled", True)
        )
        profile_steps_raw = (
            profiling_raw.get("steps", None) if profiling_enabled else None
        )
        self._profile_all_steps = profiling_enabled and profile_steps_raw is None
        self._profile_steps: set[int] | None = (
            {int(s) for s in profile_steps_raw}
            if profile_steps_raw is not None
            else None
        )

        # Data channels
        self.env_channel = Channel.create("Env")
        self.rollout_channel = Channel.create("Rollout")
        self.actor_channel = Channel.create(
            "Actor", initialize_sends_synchronously=True
        )
        if self.reward is not None:
            self.reward_channel = Channel.create("Reward")
        else:
            self.reward_channel = None

        # this timer checks if we should stop training
        self.run_timer = Timer(None)  # Timer that checks if we should stop training

        self.consumed_samples = 0
        # the step here is GRPO step
        self.global_step = 0
        self._queue_rollout_attempt_serial = 0
        self._init_state_dataset_queue = self._build_init_state_dataset_queue()
        self._pending_smoke_offload_memory: dict[str, Any] | None = None
        self._formal_smoke_evidence_steps: list[dict[str, Any]] = []

        # compute `max_steps`
        self.set_max_steps()

        self.timer = ScopedTimer(reduction="max", sync_cuda=False)

        self.logger = get_logger()
        self.metric_logger = MetricLogger(cfg)
        self.enable_per_worker_metric_log = bool(
            self.cfg.runner.get("per_worker_log", False)
        )

        # Async logging setup
        self.stop_logging = False
        self.log_queue = queue.Queue()
        self.log_thread = threading.Thread(target=self._log_worker, daemon=True)
        self.log_thread.start()

        self._checkpoint_pipeline: dict[str, Any] | None = None
        self._checkpoint_export_ref = None
        self._checkpoint_export_remote = None
        self._checkpoint_export_node_id: str | None = None
        self._task2_frozen_report_cache_step: int | None = None
        self._task2_frozen_report_cache: tuple[
            list[dict[str, Any]], dict[str, Any]
        ] | None = None
        if self._async_checkpoint_enabled():
            self._checkpoint_export_node_id = _current_ray_node_id()
            self.logger.info(
                "Pinned async checkpoint finalizer to Ray driver node: "
                f"{self._checkpoint_export_node_id}"
            )
            ownership = claim_s3_checkpoint_run(
                str(self.cfg.runner.async_checkpoint.run_prefix),
                owner_id=str(self.cfg.runner.async_checkpoint.owner_id),
            )
            self.logger.info(
                "Claimed immutable S3 checkpoint run prefix: "
                f"{ownership['owner_uri']}"
            )

    def _build_init_state_dataset_queue(
        self,
    ) -> SeededInitStateDatasetQueue | None:
        queue_cfg = self.cfg.runner.get("init_state_dataset_queue", {})
        if not queue_cfg.get("enabled", False):
            return None

        task2_smoke_cfg = self.cfg.runner.get("task2_disposable_smoke", {})
        task2_smoke_enabled = bool(task2_smoke_cfg.get("enabled", False))
        expected = {
            "num_tasks": 10,
            "states_per_task": 50,
            "states_per_batch": 8 if task2_smoke_enabled else 64,
            "rollouts_per_state": 8,
        }
        values = {}
        for name, default in expected.items():
            value = queue_cfg.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"init-state queue {name} must be an integer")
            if value != default:
                raise ValueError(f"init-state dataset queue requires {name}={default}")
            values[name] = value

        seed = queue_cfg.get("seed", None)
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("init-state queue seed must be a nonnegative integer")
        rollout_seed = self.cfg.rollout.get("seed", None)
        if rollout_seed != seed:
            raise ValueError("init-state queue seed must equal rollout.seed")
        if self.cfg.runner.get("use_training_pipeline", False):
            raise ValueError("init-state queue does not support the training pipeline")
        if self.overlap_env_bootstrap:
            raise ValueError("init-state queue does not support bootstrap prefetch")

        train_cfg = self.cfg.env.train
        if str(train_cfg.get("env_type", "")) not in {
            "libero",
            "dreamdojo_wm",
            "cosmos3_edge_imagined_task2",
        }:
            raise ValueError(
                "init-state queue requires LIBERO, DreamDojo Panda, or Task2 FD training"
            )
        if bool(train_cfg.get("auto_reset", False)):
            raise ValueError("init-state queue requires train auto_reset=false")
        if not bool(train_cfg.get("use_fixed_reset_state_ids", False)):
            raise ValueError("init-state queue requires fixed reset-state IDs")
        total_envs = int(train_cfg.total_num_envs)
        rollouts_per_state = values["rollouts_per_state"]
        if total_envs % rollouts_per_state:
            raise ValueError("train env count must divide into eight-rollout states")
        actor_ranks = total_envs // rollouts_per_state
        rollout_epoch = int(train_cfg.rollout_epoch)
        if values["states_per_batch"] != actor_ranks * rollout_epoch:
            raise ValueError(
                "queue batches require 64 states mapped rank-major over rollout epochs"
            )
        canonical_rng_rollout_epoch = queue_cfg.get(
            "policy_rng_canonical_rollout_epoch", None
        )
        if canonical_rng_rollout_epoch is not None:
            if (
                type(canonical_rng_rollout_epoch) is not int
                or canonical_rng_rollout_epoch <= 0
                or values["states_per_batch"] % canonical_rng_rollout_epoch
            ):
                raise ValueError(
                    "queue policy_rng_canonical_rollout_epoch must be a positive "
                    "divisor of states_per_batch"
                )
            if str(train_cfg.get("env_type", "")) not in {
                "libero",
                "cosmos3_edge_imagined_task2",
            }:
                raise ValueError(
                    "queue canonical policy RNG identity requires LIBERO semantics"
                )
            if not bool(train_cfg.get("emit_policy_rng_identity", False)):
                raise ValueError(
                    "queue canonical policy RNG identity requires "
                    "env.train.emit_policy_rng_identity=true"
                )
        task_id_filter = train_cfg.get("task_id_filter", None)

        algorithm_cfg = self.cfg.algorithm
        adv_type = str(algorithm_cfg.adv_type)
        if adv_type not in {"gae", "discounted_mc", "grpo"}:
            raise ValueError(
                "init-state queue requires PPO GAE, actor-only discounted MC, or GRPO"
            )
        legacy_refill_fields = (
            "refill_filtered_rollouts",
            "refill_prioritize_new_tasks",
            "refill_balance_tasks",
            "refill_shrink_env_groups",
        )
        if any(bool(algorithm_cfg.get(field, False)) for field in legacy_refill_fields):
            raise ValueError(
                "init-state queue and legacy task-priority/refill are exclusive"
            )
        if algorithm_cfg.get("refill_priority_task_ids", []):
            raise ValueError("init-state queue cannot use refill priority task IDs")
        if self.cfg.runner.get("group_diagnostic", {}).get("enabled", False):
            raise ValueError(
                "init-state queue uses built-in diagnostics; disable legacy group diagnostics"
            )
        if adv_type in {"gae", "discounted_mc"}:
            if bool(algorithm_cfg.get("filter_rewards", False)):
                raise ValueError("PPO init-state queue cannot filter trajectories")
        else:
            if int(algorithm_cfg.group_size) != rollouts_per_state:
                raise ValueError("GRPO queue requires group_size=8")
            if not bool(algorithm_cfg.get("filter_rewards", False)):
                raise ValueError("GRPO queue requires mixed-group reward bounds")
            expected_retained = 64 if task2_smoke_enabled else 512
            if get_retained_trajectory_batch_size(self.cfg) != expected_retained:
                raise ValueError(
                    "GRPO queue requires "
                    f"{expected_retained} retained trajectories"
                )

        if task2_smoke_enabled:
            if (
                str(train_cfg.get("env_type", ""))
                != "cosmos3_edge_imagined_task2"
                or int(self.cfg.runner.get("max_steps", -1)) != 1
                or int(train_cfg.get("total_num_envs", -1)) != 64
                or int(train_cfg.get("rollout_epoch", -1)) != 1
                or int(self.cfg.actor.get("global_batch_size", -1)) != 320
                or int(self.cfg.actor.get("micro_batch_size", -1)) != 8
                or int(queue_cfg.get("max_collection_batches", -1)) != 1
                or bool(
                    self.cfg.runner.get(
                        "task2_fd10000_imagined_checkpoint_contract", {}
                    ).get("enabled", True)
                )
            ):
                raise ValueError(
                    "Task2 disposable smoke geometry or checkpoint isolation differs"
                )
        elif str(train_cfg.get("env_type", "")) == "cosmos3_edge_imagined_task2":
            if int(queue_cfg.get("max_collection_batches", -1)) != 10:
                raise ValueError(
                    "formal Task2 requires init-state max_collection_batches=10"
                )
            if (
                self.cfg.runner.get("group_diagnostic", {}).get("success_source")
                != "terminal_reward_equals_5"
            ):
                raise ValueError(
                    "formal Task2 group_k success must use terminal reward==5"
                )

        return SeededInitStateDatasetQueue(
            num_tasks=values["num_tasks"],
            states_per_task=values["states_per_task"],
            seed=seed,
            active_task_ids=task_id_filter,
        )

    def _log_worker(self):
        """Background thread for processing log messages."""
        while not self.stop_logging:
            try:
                # Wait for log message with timeout
                log_func, args = self.log_queue.get(timeout=0.1)
                log_func(*args)
                self.log_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Logging error: {e}")
                continue

    def print_metrics_table_async(
        self,
        step: int,
        total_steps: int,
        start_time: float,
        metrics: dict,
        start_step: int = 0,
    ):
        """Async version that puts table printing in queue."""
        self.log_queue.put(
            (
                print_metrics_table,
                (
                    step,
                    total_steps,
                    start_time,
                    metrics,
                    start_step,
                    self.metric_logger.log_path,
                ),
            )
        )

    def init_workers(self):
        resume_dir = self.cfg.runner.get("resume_dir", None)
        s3_resume_receipt = None
        if resume_dir is not None and is_s3_checkpoint_uri(str(resume_dir)):
            expected_resume_shards = int(
                self.cfg.runner.get(
                    "resume_expected_dcp_shards",
                    self.cfg.runner.get("checkpoint_expected_dcp_shards", 32),
                )
            )
            if expected_resume_shards <= 0:
                raise ValueError("resume_expected_dcp_shards must be positive")
            s3_resume_receipt = validate_s3_checkpoint(
                str(resume_dir), expected_dcp_shards=expected_resume_shards
            )
        fresh_gate_cfg = self._prepare_fresh_initialization_gate(resume_dir)
        resume_source_receipt = self._prepare_resume_state_gate(resume_dir)
        resume_profile = str(
            self.cfg.runner.get("resume_state_gate", {}).get("profile", "")
        )
        task2_step0_resume = (
            resume_source_receipt is not None
            and resume_profile == "task2_fd10000_step0"
        )

        # create worker in order to decrease the maximum memory usage
        rollout_handle = self.rollout.init_worker()
        env_handle = self.env.init_worker()

        if self.reward is not None:
            self.reward.init_worker().wait()

        rollout_handle.wait()
        env_handle.wait()
        self.actor.init_worker().wait()

        if fresh_gate_cfg is not None:
            self._set_worker_global_step()
            reports = self.actor.fresh_initialization_report().wait()
            report = self._validate_fresh_initialization_reports(
                reports, fresh_gate_cfg
            )
            write_json_exclusive(fresh_gate_cfg["report_path"], report)
            self.logger.info(
                "Production fresh-initialization gate accepted: "
                f"{fresh_gate_cfg['report_path']}"
            )

        if resume_dir is None:
            return

        self.logger.info(f"Resuming training from checkpoint directory {resume_dir}.")
        if s3_resume_receipt is not None:
            actor_checkpoint_path = join_checkpoint_path(str(resume_dir), "actor")
        else:
            actor_checkpoint_path = os.path.join(resume_dir, "actor")
            if not os.path.exists(actor_checkpoint_path):
                raise FileNotFoundError(
                    f"resume_dir {actor_checkpoint_path} does not exist."
                )
        deferred_resume_report = None
        if resume_source_receipt is None:
            self.actor.load_checkpoint(actor_checkpoint_path).wait()
        else:
            reports = self.actor.load_checkpoint(
                actor_checkpoint_path, resume_source_receipt
            ).wait()
            gate_cfg = self.cfg.runner.resume_state_gate
            if task2_step0_resume:
                deferred_resume_report = self._validate_task2_step0_resume_reports(
                    reports, resume_source_receipt
                )
            else:
                report = validate_spatial_resume_reports(
                    reports,
                    resume_source_receipt,
                    expected_step=int(gate_cfg.expected_step),
                    expected_actor_lr=float(self.cfg.actor.optim.lr),
                    expected_critic_lr=float(self.cfg.actor.optim.value_lr),
                )
                write_json_exclusive(gate_cfg.report_path, report)
                self.logger.info(
                    "Production resume-state gate accepted: "
                    f"{gate_cfg.report_path}"
                )
        self.global_step = (
            int(s3_resume_receipt["global_step"])
            if s3_resume_receipt is not None
            else int(resume_dir.split("global_step_")[-1])
        )
        self._load_init_state_dataset_queue(resume_dir)
        self._set_worker_global_step()
        if task2_step0_resume:
            if deferred_resume_report is None:
                raise RuntimeError("Task2 step0 resume report was not produced")
            deferred_resume_report["queue_restore"] = (
                self._validate_task2_step0_resume_queue(resume_source_receipt)
            )
            report_path = self.cfg.runner.resume_state_gate.report_path
            write_json_exclusive(report_path, deferred_resume_report)
            self.logger.info(
                "Task2 step0 full-DCP resume-state gate accepted: "
                f"{report_path}"
            )

    def _prepare_fresh_initialization_gate(
        self, resume_dir: str | None
    ) -> dict[str, Any] | None:
        gate_cfg = self.cfg.runner.get("fresh_initialization_gate", {})
        if not bool(gate_cfg.get("enabled", False)):
            return None
        if resume_dir is not None:
            raise RuntimeError("fresh-initialization gate forbids checkpoint resume")
        if self.cfg.runner.get("resume_eval_expected_successes") is not None:
            raise RuntimeError("fresh-initialization gate forbids resume eval")
        if self.global_step != 0:
            raise RuntimeError("fresh-initialization gate requires driver global_step=0")
        expected_max_epochs = int(gate_cfg.get("expected_max_epochs", 1000))
        expected_max_steps = int(gate_cfg.get("expected_max_steps", 1000))
        if expected_max_epochs <= 0 or expected_max_steps <= 0:
            raise RuntimeError(
                "fresh-initialization expected max epochs and steps must be positive"
            )
        if int(self.cfg.runner.max_epochs) != expected_max_epochs:
            raise RuntimeError(
                "fresh-initialization gate requires "
                f"max_epochs={expected_max_epochs}"
            )
        if self.cfg.runner.get("max_steps") != expected_max_steps:
            raise RuntimeError(
                "fresh-initialization gate requires "
                f"max_steps={expected_max_steps}"
            )
        if self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
            raise RuntimeError("fresh-initialization gate forbids optimizer reset")
        if self.cfg.runner.get("resume_actor_lr_override") is not None:
            raise RuntimeError("fresh-initialization gate forbids actor LR override")
        if self.cfg.runner.get("resume_critic_lr_override") is not None:
            raise RuntimeError("fresh-initialization gate forbids critic LR override")
        if bool(self.cfg.runner.get("resume_state_gate", {}).get("enabled", False)):
            raise RuntimeError("fresh and resume state gates are mutually exclusive")
        logprob_cfg = self.cfg.runner.get("logprob_contract_gate", {})
        if not bool(logprob_cfg.get("enabled", False)) or int(
            logprob_cfg.get("step", -1)
        ) != 0:
            raise RuntimeError("fresh-initialization gate requires logprob gate step=0")
        expected_lrs, expected_lrs_are_explicit = (
            self._fresh_initialization_expected_optimizer_group_lrs(gate_cfg)
        )

        report_path = Path(str(gate_cfg.get("report_path", "")))
        if not report_path.is_absolute():
            raise RuntimeError("fresh-initialization report_path must be absolute")
        if not report_path.parent.is_dir():
            raise RuntimeError("fresh-initialization report parent does not exist")
        if report_path.exists() or report_path.is_symlink():
            raise FileExistsError(
                f"fresh-initialization report already exists: {report_path}"
            )

        loader = str(gate_cfg.get("loader", "torch_weights_only"))
        if loader not in {"torch_weights_only", "cosmos3_dcp"}:
            raise RuntimeError(f"unsupported fresh-initialization loader: {loader}")
        initial_value = str(gate_cfg.get("initial_state_dict_path", ""))
        initial_key_count = int(gate_cfg.get("initial_state_dict_key_count", -1))
        if initial_key_count <= 0:
            raise RuntimeError("fresh-initialization key count is invalid")
        expected_model_key_count = gate_cfg.get("expected_model_key_count")
        if expected_model_key_count is not None and (
            isinstance(expected_model_key_count, bool)
            or not isinstance(expected_model_key_count, int)
            or expected_model_key_count <= 0
        ):
            raise RuntimeError(
                "fresh-initialization expected_model_key_count must be a "
                "positive integer"
            )

        if loader == "cosmos3_dcp":
            if self.cfg.runner.get("ckpt_path") not in {None, ""}:
                raise RuntimeError(
                    "Cosmos3 DCP initialization must be owned by the model adapter"
                )
            cosmos_s3_initializer = is_s3_checkpoint_uri(initial_value)
            if cosmos_s3_initializer:
                initial_identity = initial_value
            else:
                initial_path = Path(initial_value)
                if (
                    not initial_path.is_absolute()
                    or initial_path.is_symlink()
                    or initial_path.resolve(strict=True) != initial_path
                    or not initial_path.is_dir()
                ):
                    raise RuntimeError(
                        "Cosmos3 fresh-initialization DCP path must be physical"
                    )
                initial_identity = str(initial_path.resolve(strict=True))
            for worker in ("actor", "rollout"):
                configured_value = str(self.cfg[worker].model.model_path)
                configured_identity = (
                    configured_value
                    if is_s3_checkpoint_uri(configured_value)
                    else str(Path(configured_value).resolve(strict=True))
                )
                if configured_identity != initial_identity:
                    raise RuntimeError(
                        f"Cosmos3 {worker} initializer path does not match the gate"
                    )
            metadata_sha256 = str(
                gate_cfg.get("initial_state_dict_metadata_sha256", "")
            )
            if len(metadata_sha256) != 64 or any(
                character not in "0123456789abcdef"
                for character in metadata_sha256
            ):
                raise RuntimeError(
                    "Cosmos3 fresh-initialization metadata SHA-256 is invalid"
                )
            dcp_shards = int(gate_cfg.get("initial_state_dict_dcp_shards", -1))
            if dcp_shards <= 0:
                raise RuntimeError(
                    "Cosmos3 fresh-initialization DCP shard count is invalid"
                )
            result = {
                "loader": loader,
                "report_path": str(report_path),
                "initial_state_dict_path": initial_identity,
                "initial_state_dict_metadata_sha256": metadata_sha256,
                "initial_state_dict_dcp_shards": dcp_shards,
                "initial_state_dict_key_count": initial_key_count,
            }
            if cosmos_s3_initializer:
                dcp_manifest_sha256 = str(
                    gate_cfg.get(
                        "initial_state_dict_dcp_manifest_sha256", ""
                    )
                )
                eval_manifest_sha256 = str(
                    gate_cfg.get(
                        "initial_state_dict_eval_manifest_sha256", ""
                    )
                )
                for label, digest in (
                    ("DCP manifest", dcp_manifest_sha256),
                    ("eval manifest", eval_manifest_sha256),
                ):
                    if len(digest) != 64 or any(
                        character not in "0123456789abcdef"
                        for character in digest
                    ):
                        raise RuntimeError(
                            "Cosmos3 fresh-initialization "
                            f"{label} SHA-256 is invalid"
                        )
                initial_step = gate_cfg.get("initial_state_dict_step")
                if (
                    isinstance(initial_step, bool)
                    or not isinstance(initial_step, int)
                    or initial_step <= 0
                ):
                    raise RuntimeError(
                        "Cosmos3 fresh-initialization step is invalid"
                    )
                eval_uri = str(
                    gate_cfg.get("initial_state_dict_eval_uri", "")
                )
                if not is_s3_checkpoint_uri(eval_uri):
                    raise RuntimeError(
                        "Cosmos3 fresh-initialization eval URI must use S3"
                    )
                result.update(
                    {
                        "initial_state_dict_dcp_manifest_sha256": (
                            dcp_manifest_sha256
                        ),
                        "initial_state_dict_step": initial_step,
                        "initial_state_dict_eval_uri": eval_uri,
                        "initial_state_dict_eval_manifest_sha256": (
                            eval_manifest_sha256
                        ),
                    }
                )
        else:
            configured_value = str(self.cfg.runner.get("ckpt_path", ""))
            if is_s3_checkpoint_uri(initial_value):
                if configured_value != initial_value:
                    raise RuntimeError("fresh-initialization S3 URI mismatch")
                initial_identity = initial_value
            else:
                initial_path = Path(initial_value)
                configured_path = Path(configured_value)
                if (
                    not initial_path.is_absolute()
                    or not configured_path.is_absolute()
                ):
                    raise RuntimeError(
                        "fresh-initialization state dict path must be absolute"
                    )
                if initial_path.resolve(
                    strict=True
                ) != configured_path.resolve(strict=True):
                    raise RuntimeError(
                        "fresh-initialization state dict path mismatch"
                    )
                initial_identity = str(initial_path.resolve(strict=True))
            initial_sha256 = str(
                gate_cfg.get("initial_state_dict_sha256", "")
            )
            if len(initial_sha256) != 64 or any(
                character not in "0123456789abcdef"
                for character in initial_sha256
            ):
                raise RuntimeError(
                    "fresh-initialization state dict SHA-256 is invalid"
                )
            initial_size = int(gate_cfg.get("initial_state_dict_size", -1))
            if initial_size <= 0:
                raise RuntimeError(
                    "fresh-initialization state dict size is invalid"
                )
            result = {
                "report_path": str(report_path),
                "initial_state_dict_path": initial_identity,
                "initial_state_dict_sha256": initial_sha256,
                "initial_state_dict_size": initial_size,
                "initial_state_dict_key_count": initial_key_count,
            }
        if expected_lrs_are_explicit:
            result["expected_optimizer_group_lrs"] = expected_lrs
        if expected_model_key_count is not None:
            result["expected_model_key_count"] = expected_model_key_count
        if "expected_actor_node_counts" in gate_cfg:
            result["expected_actor_node_counts"] = gate_cfg[
                "expected_actor_node_counts"
            ]
        if loader == "torch_weights_only" and is_s3_checkpoint_uri(initial_value):
            initial_etag = str(gate_cfg.get("initial_state_dict_etag", "")).strip(
                '"'
            )
            cache_scope = str(gate_cfg.get("node_local_cache_scope", ""))
            if not initial_etag:
                raise RuntimeError("fresh-initialization S3 ETag is invalid")
            if not cache_scope or any(
                character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
                for character in cache_scope
            ):
                raise RuntimeError("fresh-initialization cache scope is invalid")
            result.update(
                {
                    "initial_state_dict_etag": initial_etag,
                    "node_local_cache_scope": cache_scope,
                }
            )
        return result

    def _fresh_initialization_expected_optimizer_group_lrs(
        self, gate_cfg: dict[str, Any] | DictConfig
    ) -> tuple[list[float], bool]:
        if "expected_optimizer_group_lrs" not in gate_cfg:
            return [
                float(self.cfg.actor.optim.lr),
                float(self.cfg.actor.optim.value_lr),
            ], False

        configured_lrs = gate_cfg.get("expected_optimizer_group_lrs")
        if not isinstance(configured_lrs, (list, tuple, ListConfig)) or not len(
            configured_lrs
        ):
            raise RuntimeError(
                "fresh-initialization expected_optimizer_group_lrs must be a "
                "non-empty list"
            )
        expected_lrs = []
        for value in configured_lrs:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RuntimeError(
                    "fresh-initialization expected_optimizer_group_lrs must "
                    "contain only numeric values"
                )
            normalized = float(value)
            if not math.isfinite(normalized) or normalized <= 0:
                raise RuntimeError(
                    "fresh-initialization expected_optimizer_group_lrs must "
                    "contain only positive finite values"
                )
            expected_lrs.append(normalized)
        return expected_lrs, True

    def _validate_fresh_initialization_reports(
        self,
        reports: list[dict[str, Any]],
        gate_cfg: dict[str, Any],
    ) -> dict[str, Any]:
        runner_cfg = self.cfg.get("runner", {})
        optimizer_contract = runner_cfg.get("optimizer_update_contract", {})
        expected_world_size = int(
            optimizer_contract.get("expected_actor_ranks", 32)
        )
        cluster_cfg = self.cfg.get("cluster", {})
        expected_node_count = int(cluster_cfg.get("num_nodes", 4))
        if expected_world_size <= 0 or expected_node_count <= 0:
            raise RuntimeError(
                "fresh-initialization configured actor geometry is invalid"
            )
        actor_node_counts = gate_cfg.get("expected_actor_node_counts")
        if actor_node_counts is None:
            if expected_world_size % expected_node_count:
                raise RuntimeError(
                    "fresh-initialization configured actor geometry is invalid"
                )
            actor_node_counts = [
                expected_world_size // expected_node_count
            ] * expected_node_count
        elif (
            not isinstance(actor_node_counts, (list, tuple, ListConfig))
            or len(actor_node_counts) != expected_node_count
            or any(type(count) is not int or count < 0 for count in actor_node_counts)
            or sum(actor_node_counts) != expected_world_size
        ):
            raise RuntimeError(
                "fresh-initialization expected_actor_node_counts is invalid"
            )
        expected_nodes = dict(enumerate(actor_node_counts))

        actor_cfg = self.cfg.get("actor", {})
        fsdp_cfg = actor_cfg.get("fsdp_config", {})
        sharding_strategy = str(
            fsdp_cfg.get("sharding_strategy", "hybrid_shard")
        ).lower()
        fsdp_size = int(fsdp_cfg.get("fsdp_size", 8))
        if sharding_strategy == "hybrid_shard":
            if (
                fsdp_size <= 1
                or fsdp_size >= expected_world_size
                or expected_world_size % fsdp_size
            ):
                raise RuntimeError(
                    "fresh-initialization configured HSDP geometry is invalid"
                )
            expected_mesh_shape = [
                expected_world_size // fsdp_size,
                fsdp_size,
            ]
            expected_mesh_names = ["ddp", "fsdp"]
        else:
            expected_mesh_shape = [expected_world_size]
            expected_mesh_names = ["fsdp"]

        if len(reports) != expected_world_size:
            raise RuntimeError(
                "fresh-initialization gate expected "
                f"{expected_world_size} actor reports, got {len(reports)}"
            )
        ordered = sorted(reports, key=lambda report: int(report["rank"]))
        if [int(report["rank"]) for report in ordered] != list(
            range(expected_world_size)
        ):
            raise RuntimeError("fresh-initialization actor rank set is incomplete")
        node_counts = {
            rank: sum(
                int(report["cluster_node_rank"]) == rank for report in ordered
            )
            for rank in expected_nodes
        }
        if node_counts != expected_nodes or any(
            int(report["cluster_node_rank"]) not in expected_nodes
            for report in ordered
        ):
            raise RuntimeError(
                f"fresh-initialization actor node geometry mismatch: {node_counts}"
            )
        for node_rank in expected_nodes:
            local_ranks = sorted(
                int(report["node_local_rank"])
                for report in ordered
                if int(report["cluster_node_rank"]) == node_rank
            )
            if local_ranks != list(range(expected_nodes[node_rank])):
                raise RuntimeError(
                    "fresh-initialization node-local rank mismatch: "
                    f"node={node_rank}, ranks={local_ranks}"
                )

        expected_lrs, expected_lrs_are_explicit = (
            self._fresh_initialization_expected_optimizer_group_lrs(gate_cfg)
        )
        loader = gate_cfg.get("loader", "torch_weights_only")
        if loader == "cosmos3_dcp":
            expected_overlay_common = {
                "path": gate_cfg["initial_state_dict_path"],
                "metadata_sha256": gate_cfg[
                    "initial_state_dict_metadata_sha256"
                ],
                "dcp_shards": gate_cfg["initial_state_dict_dcp_shards"],
                "key_count": gate_cfg["initial_state_dict_key_count"],
                "loader": "cosmos3_dcp",
                "strict": True,
            }
            if is_s3_checkpoint_uri(gate_cfg["initial_state_dict_path"]):
                expected_overlay_common.update(
                    {
                        "dcp_manifest_sha256": gate_cfg[
                            "initial_state_dict_dcp_manifest_sha256"
                        ],
                        "step": gate_cfg["initial_state_dict_step"],
                        "eval_uri": gate_cfg["initial_state_dict_eval_uri"],
                        "eval_manifest_sha256": gate_cfg[
                            "initial_state_dict_eval_manifest_sha256"
                        ],
                    }
                )
            s3_initializer = False
        else:
            expected_overlay_common = {
                "path": gate_cfg["initial_state_dict_path"],
                "size": gate_cfg["initial_state_dict_size"],
                "key_count": gate_cfg["initial_state_dict_key_count"],
                "map_location": "cpu",
                "weights_only": True,
                "strict": True,
            }
            s3_initializer = is_s3_checkpoint_uri(
                gate_cfg["initial_state_dict_path"]
            )
        if s3_initializer:
            expected_overlay_common.update(
                {
                    "cache_cleaned": True,
                    "cache_scope": gate_cfg["node_local_cache_scope"],
                    "etag": gate_cfg["initial_state_dict_etag"],
                    "observed_key_count": gate_cfg[
                        "initial_state_dict_key_count"
                    ],
                    "runtime_sha256_verified": False,
                    "torch_metadata_verified": True,
                    "transport": "node_local_ranged_download",
                }
            )
        node_transfer_receipts: dict[int, dict[str, Any]] = {}
        startup_fingerprints = []
        for report in ordered:
            if report.get("world_size") != expected_world_size:
                raise RuntimeError("fresh-initialization actor world size mismatch")
            if (
                report.get("mesh_shape") != expected_mesh_shape
                or report.get("mesh_names") != expected_mesh_names
            ):
                raise RuntimeError("fresh-initialization FSDP mesh mismatch")
            if report.get("version") != 0 or report.get("optimizer_steps") != 0:
                raise RuntimeError("fresh-initialization actor step is not zero")
            if report.get("training_checkpoint_restored") is not False or report.get(
                "rng_restore"
            ) is not False:
                raise RuntimeError("fresh-initialization unexpectedly restored RNG state")
            if report.get("optimizer_group_count") != len(expected_lrs) or report.get(
                "optimizer_group_lrs"
            ) != expected_lrs:
                raise RuntimeError("fresh-initialization optimizer group mismatch")
            expected_model_key_count = gate_cfg.get("expected_model_key_count")
            if expected_model_key_count is not None and report.get(
                "model_state_key_count"
            ) != int(expected_model_key_count):
                raise RuntimeError(
                    "fresh-initialization model state key count mismatch"
                )
            startup_fingerprint = report.get("policy_startup_fingerprint")
            if (
                not isinstance(startup_fingerprint, dict)
                or startup_fingerprint.get("algorithm") != "sha256"
                or startup_fingerprint.get("coverage")
                != "all_live_policy_model_state_rank_local_shard"
                or not isinstance(startup_fingerprint.get("sha256"), str)
                or len(startup_fingerprint["sha256"]) != 64
                or any(
                    character not in "0123456789abcdef"
                    for character in startup_fingerprint["sha256"]
                )
                or startup_fingerprint.get("state_count")
                != report.get("model_state_key_count")
            ):
                raise RuntimeError(
                    "fresh-initialization live policy fingerprint is invalid"
                )
            startup_fingerprints.append(
                {
                    "rank": int(report["rank"]),
                    **startup_fingerprint,
                }
            )
            parameter_entries = report.get("optimizer_parameter_entries")
            state_entries = report.get("optimizer_state_entries")
            if (
                type(parameter_entries) is not int
                or parameter_entries <= 0
                or type(state_entries) is not int
                or state_entries != parameter_entries
            ):
                raise RuntimeError(
                    "fresh-initialization optimizer state coverage is invalid"
                )
            if report.get("optimizer_state_keys") != [
                "exp_avg",
                "exp_avg_sq",
                "step",
            ]:
                raise RuntimeError(
                    "fresh-initialization AdamW state keys are invalid"
                )
            if report.get("optimizer_state_steps") != [0.0]:
                raise RuntimeError(
                    "fresh-initialization AdamW materialization step is invalid"
                )
            if report.get("optimizer_moment_nonzero_count") != 0 or report.get(
                "optimizer_moment_abs_max"
            ) != 0.0:
                raise RuntimeError(
                    "fresh-initialization AdamW warmup moments are nonzero"
                )
            scheduler = report.get("scheduler")
            if scheduler != {
                "last_epoch": 0,
                "step_count": 1,
                "base_lrs": expected_lrs,
                "last_lrs": expected_lrs,
            }:
                raise RuntimeError("fresh-initialization scheduler state mismatch")
            expected_overlay = dict(expected_overlay_common)
            if s3_initializer:
                expected_overlay["local_world_size"] = expected_nodes[
                    int(report["cluster_node_rank"])
                ]
                transfer = report.get("initial_state_dict", {}).get("transfer")
                expected_parts = (
                    int(gate_cfg["initial_state_dict_size"])
                    + S3_TRANSFER_PART_SIZE_BYTES
                    - 1
                ) // S3_TRANSFER_PART_SIZE_BYTES
                if not isinstance(transfer, dict):
                    raise RuntimeError(
                        "fresh-initialization ranged transfer receipt is missing"
                    )
                expected_transfer = {
                    "bytes": gate_cfg["initial_state_dict_size"],
                    "concurrency": S3_DOWNLOAD_CONCURRENCY,
                    "endpoint": S3_ENDPOINT_URL,
                    "etag": gate_cfg["initial_state_dict_etag"],
                    "part_size_bytes": S3_TRANSFER_PART_SIZE_BYTES,
                    "parts": expected_parts,
                    "peak_inflight_bytes_bound": S3_DOWNLOAD_CONCURRENCY
                    * S3_STREAM_CHUNK_SIZE_BYTES,
                }
                expected_transfer_keys = {
                    *expected_transfer,
                    "cpu_seconds",
                    "data_seconds",
                    "mib_per_second",
                    "peak_inflight_requests",
                    "peak_rss_bytes",
                    "peak_rss_delta_bytes",
                    "request_attempts",
                    "retries",
                    "rss_before_bytes",
                    "throttles",
                    "total_seconds",
                }
                if set(transfer) != expected_transfer_keys:
                    raise RuntimeError(
                        "fresh-initialization ranged transfer receipt schema mismatch"
                    )
                if any(
                    transfer.get(key) != value
                    for key, value in expected_transfer.items()
                ):
                    raise RuntimeError(
                        "fresh-initialization ranged transfer contract mismatch"
                    )
                for key in (
                    "cpu_seconds",
                    "data_seconds",
                    "mib_per_second",
                    "total_seconds",
                ):
                    value = transfer.get(key)
                    if (
                        type(value) not in (int, float)
                        or not math.isfinite(value)
                        or value < 0
                        or (key != "cpu_seconds" and value == 0)
                    ):
                        raise RuntimeError(
                            "fresh-initialization ranged transfer metrics are invalid"
                        )
                if transfer["total_seconds"] < transfer["data_seconds"]:
                    raise RuntimeError(
                        "fresh-initialization ranged transfer timing is invalid"
                    )
                for key in (
                    "peak_rss_bytes",
                    "peak_rss_delta_bytes",
                    "peak_inflight_requests",
                    "request_attempts",
                    "retries",
                    "rss_before_bytes",
                    "throttles",
                ):
                    if type(transfer.get(key)) is not int or transfer[key] < 0:
                        raise RuntimeError(
                            "fresh-initialization ranged transfer counters are invalid"
                        )
                if (
                    transfer["rss_before_bytes"] <= 0
                    or transfer["peak_rss_bytes"] < transfer["rss_before_bytes"]
                    or transfer["peak_rss_delta_bytes"]
                    != transfer["peak_rss_bytes"] - transfer["rss_before_bytes"]
                    or not 1
                    <= transfer["peak_inflight_requests"]
                    <= min(S3_DOWNLOAD_CONCURRENCY, expected_parts)
                    or transfer["request_attempts"]
                    != expected_parts + 2 + transfer["retries"]
                    or transfer["throttles"] > transfer["retries"]
                ):
                    raise RuntimeError(
                        "fresh-initialization ranged transfer counters are invalid"
                    )
                node_rank = int(report["cluster_node_rank"])
                prior_transfer = node_transfer_receipts.setdefault(
                    node_rank, transfer
                )
                if prior_transfer != transfer:
                    raise RuntimeError(
                        "fresh-initialization node transfer receipts differ across ranks"
                    )
                expected_overlay.update(
                    {
                        "downloaded_by_local_leader": report["node_local_rank"]
                        == 0,
                        "local_rank": report["node_local_rank"],
                        "transfer": transfer,
                    }
                )
            if report.get("initial_state_dict") != expected_overlay:
                raise RuntimeError("fresh-initialization strict overlay receipt mismatch")

        parameter_entry_counts = {
            int(report["optimizer_parameter_entries"]) for report in ordered
        }
        if len(parameter_entry_counts) != 1:
            raise RuntimeError(
                "fresh-initialization optimizer parameter counts differ across ranks"
            )
        parameter_entries = parameter_entry_counts.pop()
        optimizer_group_lrs = (
            {
                f"group_{index}": lr
                for index, lr in enumerate(expected_lrs)
            }
            if expected_lrs_are_explicit
            else {
                "actor": expected_lrs[0],
                "critic": expected_lrs[1],
            }
        )
        startup_fingerprint_manifest = {
            "algorithm": "sha256",
            "coverage": "all_actor_rank_local_full_state_fingerprints",
            "rank_local_fingerprints": startup_fingerprints,
            "world_size": expected_world_size,
        }
        startup_fingerprint_manifest["sha256"] = hashlib.sha256(
            json.dumps(
                startup_fingerprint_manifest,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        expected_startup_sha256 = os.environ.get(
            "TASK2_EXPECTED_POLICY_STARTUP_FINGERPRINT_SHA256"
        )
        if expected_startup_sha256 is not None and (
            not _is_task2_imagined_config(self.cfg)
            or startup_fingerprint_manifest["sha256"]
            != expected_startup_sha256
        ):
            raise RuntimeError(
                "formal Task2 policy startup fingerprint differs from disposable canary"
            )
        capture_path = os.environ.get(
            "TASK2_POLICY_STARTUP_FINGERPRINT_CAPTURE_PATH"
        )
        if capture_path is not None:
            if not _is_task2_imagined_config(self.cfg):
                raise RuntimeError(
                    "Task2 policy startup fingerprint capture used by another env"
                )
            capture = Path(capture_path)
            if not capture.is_absolute():
                raise RuntimeError(
                    "Task2 policy startup fingerprint capture path must be absolute"
                )
            write_json_exclusive(
                capture,
                {
                    "policy_startup_fingerprint": startup_fingerprint_manifest,
                    "schema_version": 1,
                    "status": "captured_before_training",
                },
            )
        return {
            "schema_version": 1,
            "status": "production_fresh_initialization_verified",
            "driver_global_step": 0,
            "actor_world_size": expected_world_size,
            "actor_nodes": node_counts,
            "hsdp_mesh": dict(zip(expected_mesh_names, expected_mesh_shape)),
            "optimizer_group_lrs": optimizer_group_lrs,
            "model_state_key_count": gate_cfg.get("expected_model_key_count"),
            "policy_startup_fingerprint": startup_fingerprint_manifest,
            "optimizer_state_contract": {
                "parameter_entries": parameter_entries,
                "state_entries": parameter_entries,
                "state_keys": ["exp_avg", "exp_avg_sq", "step"],
                "steps": [0.0],
                "moment_nonzero_count": 0,
                "moment_abs_max": 0.0,
                "training_checkpoint_restored": False,
            },
            "scheduler": {
                "last_epoch": 0,
                "step_count": 1,
                "base_lrs": expected_lrs,
                "last_lrs": expected_lrs,
            },
            "rng_restore": False,
            "initial_state_dict": (
                expected_overlay_common
                if loader == "cosmos3_dcp"
                else {
                    **expected_overlay_common,
                    "sha256": gate_cfg["initial_state_dict_sha256"],
                }
            ),
            "gate_position": "after_actor_init_before_startup_eval",
            "ranks": ordered,
        }

    def _prepare_resume_state_gate(
        self, resume_dir: str | None
    ) -> dict[str, Any] | None:
        gate_cfg = self.cfg.runner.get("resume_state_gate", {})
        if not bool(gate_cfg.get("enabled", False)):
            return None
        profile = str(gate_cfg.get("profile", "spatial_global100"))
        if profile == "task2_fd10000_step0":
            return self._prepare_task2_step0_resume_state_gate(resume_dir)
        if profile != "spatial_global100":
            raise RuntimeError(f"unsupported production resume profile: {profile}")
        expected_step = gate_cfg.get("expected_step")
        if expected_step != 100:
            raise RuntimeError("production resume-state gate requires expected_step=100")
        resume_name = str(resume_dir).rstrip("/").rsplit("/", 1)[-1]
        if resume_dir is None or resume_name != "global_step_100":
            raise RuntimeError(
                "production resume-state gate requires a global_step_100 checkpoint"
            )
        if int(self.cfg.runner.max_epochs) != 200:
            raise RuntimeError("production resume-state gate requires max_epochs=200")
        if self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
            raise RuntimeError("production resume-state gate forbids optimizer reset")
        if self.cfg.runner.get("resume_actor_lr_override") is not None:
            raise RuntimeError("production resume-state gate forbids actor LR override")
        if self.cfg.runner.get("resume_critic_lr_override") is not None:
            raise RuntimeError("production resume-state gate forbids critic LR override")

        report_path = Path(str(gate_cfg.get("report_path", "")))
        if not report_path.is_absolute():
            raise RuntimeError("resume-state gate report_path must be absolute")
        if not report_path.parent.is_dir():
            raise RuntimeError("resume-state gate report parent does not exist")
        if report_path.exists() or report_path.is_symlink():
            raise FileExistsError(
                f"resume-state gate report already exists: {report_path}"
            )

        source_receipt = inspect_actor_dcp(
            resume_dir,
            expected_shards=32,
            load_source_values=True,
        )
        validate_spatial_resume_source_receipt(
            source_receipt,
            expected_step=expected_step,
            expected_actor_lr=float(self.cfg.actor.optim.lr),
            expected_critic_lr=float(self.cfg.actor.optim.value_lr),
        )
        return source_receipt

    def _prepare_task2_step0_resume_state_gate(
        self, resume_dir: str | None
    ) -> dict[str, Any]:
        gate_cfg = self.cfg.runner.resume_state_gate
        if not _is_task2_imagined_config(self.cfg):
            raise RuntimeError("Task2 step0 resume gate used by another environment")
        if gate_cfg.get("expected_step") != 0:
            raise RuntimeError("Task2 resume-state gate requires expected_step=0")
        if gate_cfg.get("expected_optimizer_sub_step") != 0:
            raise RuntimeError(
                "Task2 resume-state gate requires optimizer sub-update0"
            )
        if gate_cfg.get("expected_shards") != 8:
            raise RuntimeError("Task2 resume-state gate requires exactly 8 shards")
        if not isinstance(resume_dir, str) or not resume_dir.endswith(
            "/checkpoints/iter_00000000"
        ):
            raise RuntimeError(
                "Task2 resume-state gate requires the admitted iter_00000000 root"
            )
        if int(self.cfg.runner.max_epochs) != 200 or int(
            self.cfg.runner.max_steps
        ) != 200:
            raise RuntimeError("Task2 resume-state gate requires max steps/epochs 200")
        if self.cfg.runner.get("reset_actor_optimizer_state_on_resume", False):
            raise RuntimeError("Task2 resume-state gate forbids optimizer reset")
        if self.cfg.runner.get("resume_actor_lr_override") is not None:
            raise RuntimeError("Task2 resume-state gate forbids actor LR override")
        if self.cfg.runner.get("resume_critic_lr_override") is not None:
            raise RuntimeError("Task2 resume-state gate forbids critic LR override")
        if bool(self.cfg.runner.get("fresh_initialization_gate", {}).get("enabled")):
            raise RuntimeError("Task2 fresh and resume gates are mutually exclusive")

        report_path = Path(str(gate_cfg.get("report_path", "")))
        admission_path = Path(str(gate_cfg.get("admission_path", "")))
        rng_source_path = Path(str(gate_cfg.get("rng_source_path", "")))
        for path, label in (
            (report_path, "Task2 resume report"),
            (admission_path, "Task2 resume admission"),
            (rng_source_path, "Task2 resume RNG source"),
        ):
            if not path.is_absolute():
                raise RuntimeError(f"{label} path must be absolute")
            if path.is_symlink():
                raise RuntimeError(f"{label} path must not be a symlink")
        if not report_path.parent.is_dir() or report_path.exists():
            raise RuntimeError("Task2 resume report path is not a fresh output")
        if not admission_path.is_file():
            raise RuntimeError("Task2 resume admission receipt is missing")
        if not rng_source_path.is_file():
            raise RuntimeError("Task2 resume RNG source receipt is missing")
        admission_data = admission_path.read_bytes()
        admission_sha256 = hashlib.sha256(admission_data).hexdigest()
        if admission_sha256 != str(gate_cfg.expected_admission_sha256):
            raise RuntimeError("Task2 resume admission receipt SHA256 differs")
        admission = json.loads(admission_data)
        rng_source_data = rng_source_path.read_bytes()
        rng_source_sha256 = hashlib.sha256(rng_source_data).hexdigest()
        if rng_source_sha256 != str(gate_cfg.expected_rng_source_sha256):
            raise RuntimeError("Task2 resume RNG source receipt SHA256 differs")
        rng_source = json.loads(rng_source_data)
        if (
            not isinstance(admission, dict)
            or admission.get("kind") != "cosmos_rl_full_dcp_resume_admission"
            or admission.get("status")
            != "admitted_exact_full_dcp_execution_continuation"
            or admission.get("checkpoint_uri") != resume_dir
            or admission.get("checkpoint_manifest_sha256")
            != str(gate_cfg.expected_manifest_sha256)
            or admission.get("checkpoint_complete_sha256")
            != str(gate_cfg.expected_complete_sha256)
            or admission.get("actor_dcp_metadata_sha256")
            != str(gate_cfg.expected_metadata_sha256)
            or admission.get("queue_sha256")
            != str(gate_cfg.expected_queue_sha256)
            or admission.get("task2_contract_sha256")
            != str(gate_cfg.expected_task2_contract_sha256)
            or admission.get("global_grpo_outer_step") != 0
            or admission.get("optimizer_sub_step") != 0
            or admission.get("object_count") != 13
            or admission.get("live_readback_mismatches") != 0
        ):
            raise RuntimeError("Task2 resume admission contract differs")
        if (
            not isinstance(rng_source, dict)
            or rng_source.get("kind")
            != "task2_fd10000_step0_checkpoint_rng_source"
            or rng_source.get("status")
            != "fingerprinted_exact_checkpoint_local_rng"
            or rng_source.get("checkpoint_uri") != resume_dir
            or rng_source.get("checkpoint_manifest_sha256")
            != str(gate_cfg.expected_manifest_sha256)
            or rng_source.get("actor_dcp_metadata_sha256")
            != str(gate_cfg.expected_metadata_sha256)
            or rng_source.get("shard_count") != 8
            or rng_source.get("rng_object_count") != 32
            or rng_source.get("rng_restore_semantics") != "rank_local"
        ):
            raise RuntimeError("Task2 resume RNG source contract differs")

        checkpoint = validate_s3_checkpoint(resume_dir, expected_dcp_shards=8)
        if (
            checkpoint.get("global_step") != 0
            or checkpoint.get("manifest_sha256")
            != str(gate_cfg.expected_manifest_sha256)
            or checkpoint.get("file_count") != 11
        ):
            raise RuntimeError("Task2 resume live S3 checkpoint identity differs")
        actor_receipt = inspect_actor_dcp(
            join_checkpoint_path(resume_dir, "actor"),
            expected_shards=8,
            load_source_values=False,
            load_rng_values_only=True,
        )
        source_rng = actor_receipt.get("selected", {}).get("rng_by_rank")
        sealed_rng = rng_source.get("rng_fingerprints_by_rank")
        if (
            actor_receipt.get("metadata_sha256")
            != str(gate_cfg.expected_metadata_sha256)
            or actor_receipt.get("shard_count") != 8
            or actor_receipt.get("sampled_optimizer_groups") != [0]
            or actor_receipt.get("state_counts")
            != {
                "model": 549,
                "optimizer_state": 966,
                "optimizer_param_groups": 13,
                "lr_schedulers": 6,
                "rng": 32,
                "fsdp_version": 1,
            }
            or actor_receipt.get("rng_restore_semantics") != "rank_local"
            or actor_receipt.get("size_inventory_sha256")
            != rng_source.get("actor_dcp_size_inventory_sha256")
            or not isinstance(source_rng, dict)
            or set(source_rng) != {str(rank) for rank in range(8)}
            or not isinstance(sealed_rng, dict)
            or set(sealed_rng) != {str(rank) for rank in range(8)}
            or any(
                set(source_rng[str(rank)]) != {"cpu", "cuda", "numpy", "random"}
                or any(
                    not isinstance(source_rng[str(rank)][name], dict)
                    or not isinstance(
                        source_rng[str(rank)][name].get("sha256"), str
                    )
                    or len(source_rng[str(rank)][name]["sha256"]) != 64
                    for name in ("cpu", "cuda", "numpy", "random")
                )
                or sealed_rng[str(rank)]
                != {
                    name: source_rng[str(rank)][name]["sha256"]
                    for name in ("cpu", "cuda", "numpy", "random")
                }
                for rank in range(8)
            )
        ):
            raise RuntimeError("Task2 resume actor DCP state inventory differs")
        queue_payload = read_s3_json(
            join_checkpoint_path(resume_dir, "init_state_dataset_queue.json")
        )
        if (
            not isinstance(queue_payload, dict)
            or queue_payload.get("global_step") != 0
            or set(queue_payload) != {"global_step", "queue"}
        ):
            raise RuntimeError("Task2 resume queue sidecar differs")
        return {
            "actor_dcp": actor_receipt,
            "admission": admission,
            "admission_sha256": admission_sha256,
            "checkpoint": checkpoint,
            "expected_policy_fingerprint_sha256": str(
                gate_cfg.expected_policy_fingerprint_sha256
            ),
            "expected_policy_rank_fingerprint_sha256": str(
                gate_cfg.expected_policy_rank_fingerprint_sha256
            ),
            "kind": "task2_fd10000_step0_resume_source_receipt",
            "profile": "task2_fd10000_step0",
            "queue_payload": queue_payload,
            "rng_source": rng_source,
            "rng_source_sha256": rng_source_sha256,
            "schema_version": 1,
        }

    def _validate_task2_step0_resume_reports(
        self,
        reports: list[dict[str, Any]],
        source_receipt: dict[str, Any],
    ) -> dict[str, Any]:
        if len(reports) != 8:
            raise RuntimeError("Task2 resume gate requires eight actor reports")
        ordered = sorted(reports, key=lambda report: int(report["rank"]))
        if [int(report["rank"]) for report in ordered] != list(range(8)):
            raise RuntimeError("Task2 resume actor rank set differs")
        expected_rank_sha256 = source_receipt[
            "expected_policy_rank_fingerprint_sha256"
        ]
        rank_fingerprints = []
        parameter_fqns_by_rank = []
        state_fqns_by_rank = []
        rng_fingerprints = []
        for report in ordered:
            rank = int(report["rank"])
            state_entries = report.get("optimizer_state_entries")
            expected_local_state_entries = (
                _TASK2_STEP0_LOCAL_OPTIMIZER_STATE_COUNTS[rank]
            )
            if (
                report.get("world_size") != 8
                or report.get("cluster_node_rank") != 0
                or report.get("node_local_rank") != report.get("rank")
                or report.get("mesh_shape") != [8]
                or report.get("mesh_names") != ["fsdp"]
                or report.get("version") != 0
                or report.get("optimizer_steps") != 0
                or report.get("optimizer_group_count") != 1
                or report.get("optimizer_group_lrs") != [1e-5]
                or report.get("training_checkpoint_restored") is not True
                or report.get("rng_restore") is not True
                or report.get("optimizer_state_keys")
                != ["exp_avg", "exp_avg_sq", "step"]
                or report.get("optimizer_state_steps")
                != ([1.0] if state_entries else [])
                or report.get("optimizer_moment_nonzero_count") != 0
                or report.get("optimizer_moment_abs_max") != 0.0
                or report.get("scheduler")
                != {
                    "last_epoch": 0,
                    "step_count": 1,
                    "base_lrs": [1e-5],
                    "last_lrs": [1e-5],
                }
            ):
                raise RuntimeError("Task2 restored optimizer/scheduler state differs")
            parameter_entries = report.get("optimizer_parameter_entries")
            parameter_fqns = report.get("optimizer_parameter_fqns")
            state_fqns = report.get("optimizer_state_fqns")
            nonempty_fqns = report.get(
                "optimizer_local_nonempty_parameter_fqns"
            )
            missing_empty_fqns = report.get(
                "optimizer_missing_empty_parameter_fqns"
            )
            if (
                type(parameter_entries) is not int
                or parameter_entries != _TASK2_STEP0_OPTIMIZER_PARAMETER_COUNT
                or not isinstance(parameter_fqns, list)
                or len(parameter_fqns) != parameter_entries
                or any(not isinstance(fqn, str) for fqn in parameter_fqns)
                or parameter_fqns != sorted(set(parameter_fqns))
                or not isinstance(state_fqns, list)
                or any(not isinstance(fqn, str) for fqn in state_fqns)
                or state_fqns != sorted(set(state_fqns))
                or type(state_entries) is not int
                or state_entries != expected_local_state_entries
                or len(state_fqns) != state_entries
                or type(
                    report.get("optimizer_local_nonempty_parameter_entries")
                )
                is not int
                or report.get("optimizer_local_nonempty_parameter_entries")
                != expected_local_state_entries
                or nonempty_fqns != state_fqns
                or not isinstance(missing_empty_fqns, list)
                or any(not isinstance(fqn, str) for fqn in missing_empty_fqns)
                or missing_empty_fqns != sorted(
                    set(parameter_fqns) - set(state_fqns)
                )
                or report.get("optimizer_missing_nonempty_parameter_fqns") != []
                or report.get("optimizer_unexpected_state_fqns") != []
                or report.get("optimizer_unmapped_state_entries") != 0
            ):
                raise RuntimeError("Task2 restored optimizer coverage differs")
            parameter_fqns_by_rank.append(set(parameter_fqns))
            state_fqns_by_rank.append(set(state_fqns))
            fingerprint = report.get("policy_startup_fingerprint")
            if (
                not isinstance(fingerprint, dict)
                or fingerprint.get("algorithm") != "sha256"
                or fingerprint.get("coverage")
                != "all_live_policy_model_state_rank_local_shard"
                or fingerprint.get("state_count") != 549
                or fingerprint.get("sha256") != expected_rank_sha256
            ):
                raise RuntimeError("Task2 restored Policy fingerprint differs")
            rank_fingerprints.append({"rank": int(report["rank"]), **fingerprint})
            rng = report.get("rng_fingerprints")
            expected_rng = source_receipt["actor_dcp"]["selected"][
                "rng_by_rank"
            ][str(report["rank"])]
            if (
                not isinstance(rng, dict)
                or set(rng) != {"cpu", "cuda", "numpy", "random"}
                or any(
                    not isinstance(value, str)
                    or len(value) != 64
                    or any(character not in "0123456789abcdef" for character in value)
                    for value in rng.values()
                )
                or rng
                != {
                    name: expected_rng[name]["sha256"]
                    for name in ("cpu", "cuda", "numpy", "random")
                }
            ):
                raise RuntimeError("Task2 restored RNG fingerprint evidence differs")
            rng_fingerprints.append({"rank": int(report["rank"]), **rng})
        if any(
            parameter_fqns != parameter_fqns_by_rank[0]
            for parameter_fqns in parameter_fqns_by_rank[1:]
        ):
            raise RuntimeError("Task2 optimizer coverage differs across actor ranks")
        canonical_parameter_fqns = parameter_fqns_by_rank[0]
        canonical_state_fqn_union = set().union(*state_fqns_by_rank)
        source_state_counts = source_receipt.get("actor_dcp", {}).get(
            "state_counts"
        )
        if (
            not isinstance(source_state_counts, dict)
            or source_state_counts.get("optimizer_state")
            != _TASK2_STEP0_DCP_OPTIMIZER_STATE_KEY_COUNT
            or len(canonical_parameter_fqns)
            != _TASK2_STEP0_OPTIMIZER_PARAMETER_COUNT
            or canonical_state_fqn_union != canonical_parameter_fqns
        ):
            raise RuntimeError(
                "Task2 restored optimizer canonical FQN union differs from DCP"
            )
        canonical_optimizer_fqns = sorted(canonical_parameter_fqns)
        canonical_optimizer_fqns_sha256 = hashlib.sha256(
            json.dumps(
                canonical_optimizer_fqns,
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        startup = {
            "algorithm": "sha256",
            "coverage": "all_actor_rank_local_full_state_fingerprints",
            "rank_local_fingerprints": rank_fingerprints,
            "world_size": 8,
        }
        startup["sha256"] = hashlib.sha256(
            json.dumps(
                startup,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        if startup["sha256"] != source_receipt[
            "expected_policy_fingerprint_sha256"
        ]:
            raise RuntimeError("Task2 restored aggregate Policy fingerprint differs")
        return {
            "actor_world_size": 8,
            "driver_global_step": 0,
            "gate_position": "after_full_dcp_restore_before_startup_eval",
            "hsdp_mesh": {"fsdp": 8},
            "optimizer_state_contract": {
                "moment_abs_max": 0.0,
                "moment_nonzero_count": 0,
                "canonical_parameter_fqns": canonical_optimizer_fqns,
                "canonical_parameter_fqns_sha256": (
                    canonical_optimizer_fqns_sha256
                ),
                "dcp_optimizer_state_key_entries": (
                    _TASK2_STEP0_DCP_OPTIMIZER_STATE_KEY_COUNT
                ),
                "local_state_entries_by_rank": list(
                    _TASK2_STEP0_LOCAL_OPTIMIZER_STATE_COUNTS
                ),
                "parameter_entries": _TASK2_STEP0_OPTIMIZER_PARAMETER_COUNT,
                "state_keys": ["exp_avg", "exp_avg_sq", "step"],
                "state_fqn_union_entries": len(canonical_state_fqn_union),
                "steps": [1.0],
                "training_checkpoint_restored": True,
            },
            "policy_startup_fingerprint": startup,
            "ranks": ordered,
            "resume_source": source_receipt,
            "rng_restore": True,
            "rng_fingerprints": rng_fingerprints,
            "scheduler": {
                "last_epoch": 0,
                "step_count": 1,
                "base_lrs": [1e-5],
                "last_lrs": [1e-5],
            },
            "schema_version": 1,
            "status": "production_task2_step0_full_dcp_resume_verified",
        }

    def _validate_task2_step0_resume_queue(
        self, source_receipt: dict[str, Any]
    ) -> dict[str, Any]:
        if self.global_step != 0 or self._init_state_dataset_queue is None:
            raise RuntimeError("Task2 resume queue gate requires global step0 queue")
        expected = source_receipt.get("queue_payload", {}).get("queue")
        observed = self._init_state_dataset_queue.state_dict()
        if observed != expected:
            raise RuntimeError("Task2 restored initial-state queue/cursor differs")
        digest = hashlib.sha256(
            json.dumps(
                observed,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "global_step": 0,
            "queue_state_canonical_sha256": digest,
            "source_queue_sha256": source_receipt["admission"]["queue_sha256"],
            "status": "restored_exact_queue_and_rng_cursor",
        }

    def _load_init_state_dataset_queue(self, resume_dir: str) -> None:
        if self._init_state_dataset_queue is None:
            return
        if is_s3_checkpoint_uri(resume_dir):
            state_uri = join_checkpoint_path(
                resume_dir, "init_state_dataset_queue.json"
            )
            payload = read_s3_json(state_uri)
            state_description = state_uri
        else:
            state_path = Path(resume_dir) / "init_state_dataset_queue.json"
            if not state_path.is_file():
                raise FileNotFoundError(
                    f"queue-enabled resume is missing {state_path}"
                )
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            state_description = str(state_path)
        if not isinstance(payload, dict) or set(payload) != {"global_step", "queue"}:
            raise ValueError(
                f"init-state queue checkpoint sidecar is malformed: {state_description}"
            )
        if payload["global_step"] != self.global_step:
            raise ValueError("init-state queue checkpoint step does not match resume")
        self._init_state_dataset_queue.load_state_dict(payload["queue"])

    def _set_worker_global_step(self) -> None:
        actor_handle = self.actor.set_global_step(self.global_step)
        rollout_handle = self.rollout.set_global_step(self.global_step)
        actor_handle.wait()
        rollout_handle.wait()

    def _live_eval_sync_fingerprint_active(self) -> bool:
        config = self.cfg.runner.get("eval_sync_fingerprint_gate", {})
        if not bool(config.get("enabled", False)):
            return False
        interval = config.get("interval")
        if type(interval) is not int or interval <= 0:
            raise ValueError(
                "runner.eval_sync_fingerprint_gate.interval must be positive"
            )
        return self.global_step > 0 and safe_is_divisible(
            self.global_step, interval
        )

    def _write_live_eval_sync_fingerprint_receipt(self) -> None:
        if not self._live_eval_sync_fingerprint_active():
            return
        fingerprint = getattr(self, "_last_preupdate_sync_fingerprint", None)
        rank_counts = getattr(self, "_last_preupdate_sync_rank_counts", None)
        if fingerprint is None or rank_counts is None:
            raise RuntimeError("live-eval sync fingerprint was not collected")
        if int(fingerprint["policy_version"]) != self.global_step:
            raise RuntimeError(
                "live-eval sync policy version mismatch: "
                f"expected {self.global_step}, observed "
                f"{fingerprint['policy_version']}"
            )
        self._last_live_eval_sync_receipt = (
            write_cosmos3_live_eval_sync_receipt(
                self.cfg.runner.logger.log_path,
                global_step=self.global_step,
                actor_ranks=rank_counts["actor"],
                rollout_ranks=rank_counts["rollout"],
                fingerprint=fingerprint,
            )
        )

    def update_rollout_weights(self):
        rollout_handle: Handle = self.rollout.sync_model_from_actor()
        actor_handle: Handle = self.actor.sync_model_to_rollout()
        actor_handle.wait()
        rollout_sync_results = rollout_handle.wait()
        if bool(self.cfg.get("actor", {}).get("enable_offload", False)):
            self.actor.clear_offloaded_sync_memory().wait()
        initial_sync_cfg = self.cfg.runner.get(
            "initial_sync_fingerprint_gate", {}
        )
        initial_sync_active = bool(initial_sync_cfg.get("enabled", False)) and (
            self.global_step == int(initial_sync_cfg.get("step", 0))
        )
        live_eval_sync_active = self._live_eval_sync_fingerprint_active()
        if (
            not self._preupdate_diagnostic_gate_active()
            and not initial_sync_active
            and not live_eval_sync_active
        ):
            return rollout_sync_results
        actor_fingerprints = self.actor.get_last_preupdate_sync_fingerprint().wait()
        rollout_fingerprints = self.rollout.get_last_preupdate_sync_fingerprint().wait()
        active_gates = []
        if initial_sync_active:
            active_gates.append(("initial sync", initial_sync_cfg))
        if live_eval_sync_active:
            active_gates.append(
                ("live-eval sync", self.cfg.runner.eval_sync_fingerprint_gate)
            )
        for label, gate_config in active_gates:
            expected_actor_ranks = int(gate_config.expected_actor_ranks)
            expected_rollout_ranks = int(gate_config.expected_rollout_ranks)
            if len(actor_fingerprints) != expected_actor_ranks:
                raise RuntimeError(
                    f"{label} actor fingerprint rank count mismatch: "
                    f"expected {expected_actor_ranks}, observed "
                    f"{len(actor_fingerprints)}"
                )
            if len(rollout_fingerprints) != expected_rollout_ranks:
                raise RuntimeError(
                    f"{label} rollout fingerprint rank count mismatch: "
                    f"expected {expected_rollout_ranks}, observed "
                    f"{len(rollout_fingerprints)}"
                )
        fingerprint = validate_preupdate_sync_fingerprints(
            actor_fingerprints, rollout_fingerprints
        )
        for label, gate_config in active_gates:
            expected_profile = gate_config.get("profile")
            if expected_profile is not None and (
                fingerprint.get("fingerprint_profile") != expected_profile
            ):
                raise RuntimeError(
                    f"{label} fingerprint profile mismatch: "
                    f"expected {expected_profile}, observed "
                    f"{fingerprint.get('fingerprint_profile')}"
                )
        if initial_sync_active:
            expected_version = int(initial_sync_cfg.get("step", 0))
            if int(fingerprint["policy_version"]) != expected_version:
                raise RuntimeError(
                    "initial sync policy version mismatch: "
                    f"expected {expected_version}, observed "
                    f"{fingerprint['policy_version']}"
                )
            previous = getattr(self, "_initial_sync_fingerprint_receipt", None)
            if previous is None:
                receipt = {
                    "accepted": True,
                    "step": expected_version,
                    "actor_ranks": len(actor_fingerprints),
                    "rollout_ranks": len(rollout_fingerprints),
                    "fingerprint": fingerprint,
                }
                self._write_json_no_clobber(
                    Path(str(self.cfg.runner.logger.log_path))
                    / "initial_sync_fingerprint_gate.json",
                    receipt,
                )
                self._initial_sync_fingerprint_receipt = receipt
            elif previous["fingerprint"] != fingerprint:
                raise RuntimeError(
                    "initial sync fingerprint changed across step-0 synchronization"
                )
        if (
            live_eval_sync_active
            and not initial_sync_active
            and bool(
                self.cfg.runner.eval_sync_fingerprint_gate.get(
                    "require_change_from_initial",
                    False,
                )
            )
        ):
            initial_receipt = getattr(
                self,
                "_initial_sync_fingerprint_receipt",
                None,
            )
            if initial_receipt is None:
                raise RuntimeError(
                    "live-eval sync change gate has no initial fingerprint"
                )
            if (
                fingerprint["state_sha256"]
                == initial_receipt["fingerprint"]["state_sha256"]
            ):
                raise RuntimeError(
                    "live-eval BF16 sync state has not changed since initial sync"
                )
        self._last_preupdate_sync_fingerprint = fingerprint
        self._last_preupdate_sync_rank_counts = {
            "actor": len(actor_fingerprints),
            "rollout": len(rollout_fingerprints),
        }
        return rollout_sync_results

    def _expected_preupdate_denoise_steps(self) -> set[str]:
        actor_cfg = self.cfg.get("actor", {})
        model_cfg = actor_cfg.get("model", {})
        num_steps = int(model_cfg.get("num_steps", 4))
        rl_head_cfg = model_cfg.get("rl_head_config", {})
        count = n2_stochastic_denoise_step_count(
            num_steps, rl_head_cfg.get("noise_method", "flow_sde")
        )
        return {str(step) for step in range(count)}

    def _aggregate_preupdate_rank_results(
        self,
        rank_results: list[dict],
    ) -> dict:
        config = self.cfg.runner.preupdate_diagnostic
        expected_ranks = int(config.expected_actor_ranks)
        if len(rank_results) != expected_ranks:
            raise RuntimeError(
                "preupdate actor rank count mismatch: "
                f"expected {expected_ranks}, observed {len(rank_results)}"
            )
        observed_ranks = sorted(int(result["rank"]) for result in rank_results)
        if observed_ranks != list(range(expected_ranks)):
            raise RuntimeError(f"preupdate actor rank set mismatch: {observed_ranks}")

        execution_worker = str(config.get("execution_worker", "actor"))
        if execution_worker not in {"actor", "rollout"}:
            raise RuntimeError(
                f"unsupported preupdate execution worker: {execution_worker}"
            )
        expected_training = None
        execution_label = "rollout_non_fsdp"
        if execution_worker == "actor":
            actor_model_mode = str(config.get("actor_model_mode", "train"))
            if actor_model_mode not in {"train", "eval"}:
                raise RuntimeError(
                    f"unsupported preupdate actor model mode: {actor_model_mode}"
                )
            expected_training = actor_model_mode == "train"
            if any(
                result.get("actor_model_training") is not expected_training
                for result in rank_results
            ):
                raise RuntimeError("preupdate actor model mode mismatch across ranks")
            execution_label = "actor_fsdp"
        elif any(
            result.get("execution_worker") != execution_label for result in rank_results
        ):
            raise RuntimeError("preupdate execution worker mismatch across ranks")

        expected_baseline = str(config.get("baseline_logprobs", "rollout"))
        observed_baselines = {
            str(result.get("baseline_logprobs", "rollout")) for result in rank_results
        }
        if observed_baselines != {expected_baseline}:
            raise RuntimeError(
                "preupdate log-prob baseline mismatch across ranks: "
                f"{sorted(observed_baselines)}"
            )

        required_modes = tuple(str(mode) for mode in config.required_modes)
        if len(set(required_modes)) != len(required_modes):
            raise RuntimeError("preupdate required modes contain duplicates")
        required_mode_set = set(required_modes)
        for result in rank_results:
            observed_modes = set(result.get("modes", {}))
            if observed_modes != required_mode_set:
                raise RuntimeError(
                    "preupdate mode set mismatch on actor rank "
                    f"{result['rank']}: {sorted(observed_modes)}"
                )
            if {"original", "mixed"}.issubset(observed_modes):
                original_digest = result["modes"]["original"]["source_index_sha256"]
                mixed_digest = result["modes"]["mixed"]["source_index_sha256"]
                if original_digest != mixed_digest:
                    raise RuntimeError(
                        "preupdate original/mixed source multiset mismatch on "
                        f"actor rank {result['rank']}"
                    )

        versions = {int(result["policy_version"]) for result in rank_results}
        if len(versions) != 1:
            raise RuntimeError(
                f"preupdate actor policy version mismatch: {sorted(versions)}"
            )
        source_policy_version = versions.pop()
        sync_fingerprint = getattr(
            self,
            "_last_preupdate_sync_fingerprint",
            None,
        )
        if sync_fingerprint is None:
            raise RuntimeError("preupdate sync fingerprint is missing")
        if int(sync_fingerprint["policy_version"]) != source_policy_version:
            raise RuntimeError(
                "preupdate cached rollout policy version does not match sync"
            )

        global_modes = {}
        for mode in required_modes:
            rank_mode_results = [result["modes"][mode] for result in rank_results]
            merged = merge_preupdate_stats(
                [
                    PreupdateStats(
                        count=int(result["count"]),
                        logratio_sum=float(result["logratio_sum"]),
                        logratio_abs_sum=float(result["logratio_abs_sum"]),
                        logratio_abs_max=float(result["logratio_abs_max"]),
                        ratio_clip_count=int(result["ratio_clip_count"]),
                    )
                    for result in rank_mode_results
                ]
            )
            metrics = finalize_preupdate_stats(merged)
            denoise_histogram: dict[str, int] = defaultdict(int)
            activation_abs_max: dict[str, float] = {}
            for result in rank_mode_results:
                for step, count in result["denoise_histogram"].items():
                    denoise_histogram[str(step)] += int(count)
                for name, value in result["activation_abs_max"].items():
                    activation_abs_max[name] = max(
                        activation_abs_max.get(name, 0.0),
                        float(value),
                    )
            if set(denoise_histogram) != self._expected_preupdate_denoise_steps():
                raise RuntimeError(
                    f"preupdate {mode} denoise coverage mismatch: "
                    f"{dict(denoise_histogram)}"
                )
            assert_preupdate_closure(
                metrics,
                abs_max_threshold=float(config.abs_max_threshold),
            )
            global_mode = {
                "count": merged.count,
                "logratio_sum": merged.logratio_sum,
                "logratio_abs_sum": merged.logratio_abs_sum,
                "ratio_clip_count": merged.ratio_clip_count,
                **metrics,
                "denoise_histogram": dict(denoise_histogram),
                "activation_abs_max": activation_abs_max,
            }
            behavior_results = [result.get("behavior") for result in rank_mode_results]
            if any(result is not None for result in behavior_results):
                if any(result is None for result in behavior_results):
                    raise RuntimeError(
                        f"preupdate {mode} behavior stats are missing on some ranks"
                    )
                behavior_merged = merge_preupdate_stats(
                    [
                        PreupdateStats(
                            count=int(result["count"]),
                            logratio_sum=float(result["logratio_sum"]),
                            logratio_abs_sum=float(result["logratio_abs_sum"]),
                            logratio_abs_max=float(result["logratio_abs_max"]),
                            ratio_clip_count=int(result["ratio_clip_count"]),
                        )
                        for result in behavior_results
                    ]
                )
                behavior_metrics = finalize_preupdate_stats(behavior_merged)
                behavior_threshold = config.get(
                    "behavior_abs_max_threshold", None
                )
                if behavior_threshold is not None:
                    assert_preupdate_closure(
                        behavior_metrics,
                        abs_max_threshold=float(behavior_threshold),
                    )
                global_mode["behavior"] = {
                    "count": behavior_merged.count,
                    "logratio_sum": behavior_merged.logratio_sum,
                    "logratio_abs_sum": behavior_merged.logratio_abs_sum,
                    "ratio_clip_count": behavior_merged.ratio_clip_count,
                    **behavior_metrics,
                }
            global_modes[mode] = global_mode

        result = {
            "source_policy_version": source_policy_version,
            "execution_worker": execution_label,
            "baseline_logprobs": expected_baseline,
            "global_modes": global_modes,
        }
        if expected_training is not None:
            result["actor_model_training"] = expected_training
        return result

    @staticmethod
    def _write_json_no_clobber(destination: Path, payload: dict) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        staging = destination.parent / (f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            with staging.open("x", encoding="utf-8") as stream:
                json.dump(
                    payload,
                    stream,
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(staging, destination)
            except FileExistsError:
                raise FileExistsError(destination) from None
            staging.unlink()
            directory_fd = os.open(
                destination.parent,
                os.O_RDONLY | os.O_DIRECTORY,
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if staging.exists():
                staging.unlink()

    def _write_preupdate_artifact(self, payload: dict) -> Path:
        config = self.cfg.runner.preupdate_diagnostic
        root = Path(str(config.artifact_root))
        destination = root / (
            f"preupdate_on_policy_step_{int(self.global_step):08d}.json"
        )
        self._write_json_no_clobber(destination, payload)
        return destination

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _validate_preupdate_capsule_descriptors(
        self,
        root: Path,
        descriptors: list[dict],
    ) -> list[dict]:
        expected_ranks = int(self.cfg.runner.preupdate_diagnostic.expected_actor_ranks)
        if len(descriptors) != expected_ranks:
            raise RuntimeError(
                "preupdate capsule rank count mismatch: "
                f"expected {expected_ranks}, observed {len(descriptors)}"
            )
        ordered = sorted(descriptors, key=lambda item: int(item["rank"]))
        if [int(item["rank"]) for item in ordered] != list(range(expected_ranks)):
            raise RuntimeError("preupdate capsule rank set mismatch")
        for descriptor in ordered:
            rank = int(descriptor["rank"])
            expected_path = (root / f"actor-rank-{rank:05d}.pt").resolve()
            observed_path = Path(str(descriptor["path"])).resolve()
            if observed_path != expected_path:
                raise RuntimeError(f"preupdate capsule path mismatch for rank {rank}")
            if not expected_path.is_file() or expected_path.is_symlink():
                raise RuntimeError(f"preupdate capsule file is missing for rank {rank}")
            if expected_path.stat().st_size != int(descriptor["bytes"]):
                raise RuntimeError(
                    f"preupdate capsule byte count mismatch for rank {rank}"
                )
            if self._sha256_file(expected_path) != descriptor["sha256"]:
                raise RuntimeError(
                    f"preupdate capsule SHA-256 mismatch for rank {rank}"
                )
            expected_full_batch = bool(
                self.cfg.runner.preupdate_diagnostic.get("full_training_batch", False)
            )
            observed_steps = set(descriptor["denoise_histogram"])
            expected_steps = self._expected_preupdate_denoise_steps()
            if expected_full_batch:
                denoise_coverage_valid = bool(
                    observed_steps
                ) and observed_steps.issubset(expected_steps)
            else:
                denoise_coverage_valid = observed_steps == expected_steps
            if not denoise_coverage_valid:
                raise RuntimeError(
                    f"preupdate capsule denoise coverage mismatch for rank {rank}"
                )
            if bool(descriptor.get("full_training_batch", False)) is not (
                expected_full_batch
            ):
                raise RuntimeError(f"preupdate capsule mode mismatch for rank {rank}")
        return ordered

    def _write_preupdate_capsule_manifest(
        self,
        root: str,
        descriptors: list[dict],
    ) -> list[dict]:
        root_path = Path(root)
        ordered = self._validate_preupdate_capsule_descriptors(
            root_path,
            descriptors,
        )
        self._write_json_no_clobber(
            root_path / "preupdate_capsule_manifest.json",
            {
                "schema_version": 1,
                "expected_actor_ranks": len(ordered),
                "descriptors": ordered,
            },
        )
        return ordered

    def _load_preupdate_capsule_manifest(self, root: str) -> list[dict]:
        root_path = Path(root)
        manifest_path = root_path / "preupdate_capsule_manifest.json"
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("schema_version") != 1:
            raise RuntimeError("preupdate capsule manifest schema mismatch")
        expected_ranks = int(self.cfg.runner.preupdate_diagnostic.expected_actor_ranks)
        if int(manifest.get("expected_actor_ranks", -1)) != expected_ranks:
            raise RuntimeError("preupdate capsule manifest rank count mismatch")
        return self._validate_preupdate_capsule_descriptors(
            root_path,
            manifest.get("descriptors", []),
        )

    def _run_preupdate_on_policy_gate(
        self,
        capsule_descriptors: list[dict] | None = None,
    ) -> dict:
        config = self.cfg.runner.preupdate_diagnostic
        execution_worker = str(config.get("execution_worker", "actor"))
        if execution_worker == "actor":
            rank_results = self.actor.run_preupdate_on_policy_check().wait()
        elif execution_worker == "rollout":
            capsule_root = config.get("capsule_input_root")
            descriptors = capsule_descriptors or []
            expected_ranks = int(config.expected_actor_ranks)
            if not capsule_root or len(descriptors) != expected_ranks:
                raise RuntimeError(
                    "live rollout preupdate replay requires verified capsule input"
                )
            expected_sha256 = {
                str(int(descriptor["rank"])): str(descriptor["sha256"])
                for descriptor in descriptors
            }
            if sorted(int(rank) for rank in expected_sha256) != list(
                range(expected_ranks)
            ):
                raise RuntimeError(
                    "live rollout preupdate replay capsule rank set mismatch"
                )
            rank_results = self.rollout.run_preupdate_capsule_on_policy_check(
                str(capsule_root),
                expected_sha256,
            ).wait()
        else:
            raise RuntimeError(
                f"unsupported preupdate execution worker: {execution_worker}"
            )
        payload = {
            "step": int(self.global_step),
            "accepted": False,
            "required_modes": [str(mode) for mode in config.required_modes],
            "abs_max_threshold": float(config.abs_max_threshold),
            "sync_fingerprint": getattr(
                self,
                "_last_preupdate_sync_fingerprint",
                None,
            ),
            "per_rank": rank_results,
            "capsule_descriptors": capsule_descriptors or [],
        }
        try:
            payload.update(self._aggregate_preupdate_rank_results(rank_results))
            payload["accepted"] = True
        except Exception as exc:
            payload["error"] = str(exc)
            self._write_preupdate_artifact(payload)
            raise
        self._write_preupdate_artifact(payload)
        return payload

    def evaluate(self, evaluation_step: int | None = None):
        env_handle: Handle = self.env.evaluate(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
            evaluation_step=evaluation_step,
        )
        rollout_handle: Handle = self.rollout.evaluate(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_handle.wait()
        task2_envelopes = [
            results
            for results in env_results
            if isinstance(results, dict)
            and "task2_exact_diagnostic_records" in results
        ]
        if task2_envelopes:
            task2_envelopes.sort(key=lambda envelope: int(envelope["rank"]))
            if len(task2_envelopes) != 8 or evaluation_step is None:
                raise RuntimeError(
                    "Task2 exact diagnostic rank/evaluation identity differs"
                )
            records = [
                record
                for envelope in task2_envelopes
                for record in envelope["task2_exact_diagnostic_records"]
            ]
            records.sort(key=lambda record: int(record["reset_state_id"]))
            if (
                [int(envelope["rank"]) for envelope in task2_envelopes]
                != list(range(8))
                or len(records) != 50
                or [int(record["reset_state_id"]) for record in records]
                != list(range(50))
            ):
                raise RuntimeError("Task2 exact diagnostic coverage differs")
            self._task2_exact_diagnostic = {
                "evaluation_step": int(evaluation_step),
                "records": records,
            }
            eval_metrics_list = [
                envelope["metrics"] for envelope in task2_envelopes
            ]
        else:
            eval_metrics_list = [
                results for results in env_results if results is not None
            ]
        eval_metrics = compute_evaluate_metrics(eval_metrics_list)
        return eval_metrics

    def evaluate_task2_imagined(self, evaluation_step: int) -> dict[str, float]:
        """Run and seal deterministic closed-loop FD+RM exact50 diagnostics."""
        if (
            not _is_task2_imagined_config(self.cfg)
            or evaluation_step not in range(0, 201, 10)
            or int(self.global_step) != evaluation_step
        ):
            raise RuntimeError("Task2 imagined exact50 evaluation step differs")
        env_handle: Handle = self.env.evaluate_task2_imagined(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
            evaluation_step=evaluation_step,
        )
        rollout_handle: Handle = self.rollout.evaluate_task2_imagined(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_results = rollout_handle.wait()
        if (
            not isinstance(env_results, list)
            or len(env_results) != 8
            or not isinstance(rollout_results, list)
            or len(rollout_results) != 8
        ):
            raise RuntimeError("Task2 imagined exact50 rank count differs")
        if sorted(int(result["rank"]) for result in env_results) != list(range(8)):
            raise RuntimeError("Task2 imagined exact50 environment ranks differ")
        if sorted(int(result["rank"]) for result in rollout_results) != list(range(8)):
            raise RuntimeError("Task2 imagined exact50 rollout ranks differ")
        if any(
            int(result.get("policy_version", -1)) != evaluation_step
            for result in rollout_results
        ):
            raise RuntimeError("Task2 imagined exact50 policy version differs")

        tensor_keys = (
            "reset_state_id",
            "rm_episode_score",
            "binary_trigger",
            "imagined_reward",
            "action_abs_max",
            "action_abs_ge_0_999_rate",
            "action_abs_gt_1_rate",
            "action_abs_gt_3_rate",
            "action_nonfinite_count",
        )
        combined = {
            key: torch.cat(
                [
                    torch.as_tensor(result[key]).detach().cpu().reshape(-1)
                    for result in env_results
                ]
            )
            for key in tensor_keys
        }
        reset_ids = combined["reset_state_id"].to(dtype=torch.int64)
        order = torch.argsort(reset_ids)
        combined = {key: value[order] for key, value in combined.items()}
        if not torch.equal(
            combined["reset_state_id"], torch.arange(50, dtype=torch.int64)
        ):
            raise RuntimeError("Task2 imagined exact50 reset-state coverage differs")
        scores = combined["rm_episode_score"].float()
        binary = combined["binary_trigger"].float()
        rewards = combined["imagined_reward"].float()
        if (
            scores.shape != (50,)
            or not torch.isfinite(scores).all()
            or bool(((scores < 0) | (scores > 1)).any())
            or not torch.equal(binary, binary.bool().float())
            or not torch.equal(rewards, binary.mul(5.0))
            or combined["action_nonfinite_count"].sum().item() != 0
        ):
            raise RuntimeError("Task2 imagined exact50 result contract differs")
        repeat_reports = [result["rm_repeat_consistency"] for result in env_results]
        if any(report.get("consistent") is not True for report in repeat_reports):
            raise RuntimeError("Task2 imagined exact50 repeat RM inference differed")

        quantiles = torch.quantile(
            scores.to(dtype=torch.float64),
            torch.tensor(
                [0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64
            ),
        ).tolist()
        metrics = {
            "episode_count": 50.0,
            "predicted_positive_count": float(binary.sum().item()),
            "predicted_positive_rate": float(binary.mean().item()),
            "reward_variance": float(rewards.var(unbiased=False).item()),
            "rm_score_min": float(scores.min().item()),
            "rm_score_mean": float(scores.mean().item()),
            "rm_score_median": float(quantiles[2]),
            "rm_score_max": float(scores.max().item()),
            "rm_score_p05": float(quantiles[0]),
            "rm_score_p25": float(quantiles[1]),
            "rm_score_p75": float(quantiles[3]),
            "rm_score_p95": float(quantiles[4]),
            "action_abs_max": float(combined["action_abs_max"].max().item()),
            "action_abs_ge_0_999_rate": float(
                combined["action_abs_ge_0_999_rate"].float().mean().item()
            ),
            "action_abs_gt_1_rate": float(
                combined["action_abs_gt_1_rate"].float().mean().item()
            ),
            "action_abs_gt_3_rate": float(
                combined["action_abs_gt_3_rate"].float().mean().item()
            ),
            "fd_rank_seconds_sum": float(
                sum(float(result["fd_seconds"]) for result in env_results)
            ),
            "rm_rank_seconds_sum": float(
                sum(float(result["rm_seconds"]) for result in env_results)
            ),
        }
        log_root = Path(str(self.cfg.runner.logger.log_path)).resolve()
        simulator_manifest_path = (
            log_root
            / "canonical_results"
            / f"step-{evaluation_step:08d}"
            / "RESULT_MANIFEST.json"
        )
        simulator_manifest = json.loads(
            simulator_manifest_path.read_text(encoding="utf-8")
        )
        simulator_result = simulator_manifest.get("result", {})
        simulator_successes = simulator_result.get("success_count")
        if (
            simulator_manifest.get("evaluation", {}).get("global_step")
            != evaluation_step
            or simulator_result.get("episode_count") != 50
            or type(simulator_successes) is not int
            or not 0 <= simulator_successes <= 50
        ):
            raise RuntimeError("Task2 simulator exact50 result identity differs")

        exploitation_warning = False
        if evaluation_step > 0:
            baseline = json.loads(
                (
                    log_root
                    / "closed_loop_results"
                    / "step-00000000"
                    / "RESULT.json"
                ).read_text(encoding="utf-8")
            )
            exploitation_warning = bool(
                metrics["predicted_positive_rate"]
                > baseline["metrics"]["predicted_positive_rate"]
                and simulator_successes < baseline["simulator_exact50"]["successes"]
            )

        contract_cfg = self.cfg.runner.task2_fd10000_imagined_checkpoint_contract
        self._task2_frozen_report_cache_step = None
        self._task2_frozen_report_cache = None
        _, frozen_runtime = self._collect_task2_fd10000_frozen_reports(contract_cfg)
        payload = {
            "format": "cosmos3_edge_task2_fd10000_closed_loop_exact50",
            "format_version": 1,
            "status": "complete",
            "candidate_status": "candidate_not_promoted",
            "experimental": True,
            "evaluation_step": evaluation_step,
            "policy_version": evaluation_step,
            "task": {
                "language_cache_id": 2,
                "task_id": 2,
                "task_name": (
                    "libero_sim/"
                    "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
                ),
            },
            "metrics": metrics,
            "trajectories": [
                {
                    "imagined_reward": float(rewards[index].item()),
                    "predicted_positive": bool(binary[index].item()),
                    "reset_state_id": index,
                    "rm_episode_score": float(scores[index].item()),
                }
                for index in range(50)
            ],
            "rm_repeat_consistency": repeat_reports,
            "frozen_runtime": frozen_runtime,
            "simulator_exact50": {
                "episodes": 50,
                "success_rate": simulator_successes / 50,
                "successes": simulator_successes,
            },
            "model_exploitation_warning": exploitation_warning,
            "training_feedback": False,
            "early_stopping": False,
        }
        payload["receipt_sha256"] = self._task2_contract_sha256(payload)
        result_root = (
            log_root / "closed_loop_results" / f"step-{evaluation_step:08d}"
        )
        self._write_json_no_clobber(result_root / "RESULT.json", payload)
        self._write_json_no_clobber(
            result_root / "RESULT_COMPLETE",
            {
                "evaluation_step": evaluation_step,
                "receipt_sha256": payload["receipt_sha256"],
                "status": "complete",
            },
        )
        if exploitation_warning:
            self._write_json_no_clobber(
                log_root
                / "warnings"
                / f"MODEL_EXPLOITATION_WARNING_step_{evaluation_step:08d}.json",
                {
                    "evaluation_step": evaluation_step,
                    "kind": "MODEL_EXPLOITATION_WARNING",
                    "reason": (
                        "imagined RM positive rate rose while simulator exact50 "
                        "success fell relative to step0"
                    ),
                    "status": "warning",
                },
            )
        return metrics

    def evaluate_task2_paired_audit(self, evaluation_step: int) -> dict[str, float]:
        """Seal the same-action simulator/FD audit at steps 0, 100, and 200."""
        if (
            not _is_task2_imagined_config(self.cfg)
            or evaluation_step not in {0, 100, 200}
            or int(self.global_step) != evaluation_step
        ):
            raise RuntimeError("Task2 paired-audit evaluation step differs")
        env_handle: Handle = self.env.evaluate_task2_paired_audit(
            input_channel=self.env_channel,
            rollout_channel=self.rollout_channel,
            evaluation_step=evaluation_step,
        )
        rollout_handle: Handle = self.rollout.evaluate_task2_paired_audit(
            input_channel=self.rollout_channel,
            output_channel=self.env_channel,
        )
        env_results = env_handle.wait()
        rollout_results = rollout_handle.wait()
        if (
            not isinstance(env_results, list)
            or len(env_results) != 8
            or not isinstance(rollout_results, list)
            or len(rollout_results) != 8
        ):
            raise RuntimeError("Task2 paired-audit rank count differs")
        if sorted(int(result["rank"]) for result in env_results) != list(range(8)):
            raise RuntimeError("Task2 paired-audit environment ranks differ")
        if sorted(int(result["rank"]) for result in rollout_results) != list(
            range(8)
        ):
            raise RuntimeError("Task2 paired-audit rollout ranks differ")
        if any(
            int(result.get("policy_version", -1)) != evaluation_step
            or int(result.get("trajectory_capacity", -1)) != 8
            for result in rollout_results
        ):
            raise RuntimeError("Task2 paired-audit rollout identity differs")
        if any(
            int(result.get("evaluation_step", -1)) != evaluation_step
            for result in env_results
        ):
            raise RuntimeError("Task2 paired-audit environment step differs")

        records = [
            record
            for result in env_results
            for record in result.get("records", [])
        ]
        if len(records) != 50:
            raise RuntimeError("Task2 paired audit must return exactly 50 records")
        records.sort(key=lambda record: int(record["reset_state_id"]))
        if [int(record["reset_state_id"]) for record in records] != list(range(50)):
            raise RuntimeError("Task2 paired audit reset-state coverage differs")

        required_record_fields = {
            "action_steps_hashed",
            "actions_full64_chain_sha256",
            "actions_raw10_sha256",
            "actions_raw10_executed_sha256",
            "actions_simulator7_sha256",
            "actions_simulator7_executed_sha256",
            "chunk_count",
            "env_lane",
            "env_rank",
            "fd_prediction",
            "fd_rm_score",
            "first_success_step",
            "front",
            "front_x0_sha256",
            "init_state_id",
            "initial_observation_source",
            "policy_rng_identity",
            "policy_version",
            "real_prediction",
            "real_rm_score",
            "real_success",
            "reset_state_id",
            "simulator_reset_seed",
            "task_id",
            "transport_reset_state_id",
            "wave",
            "wrist",
            "wrist_x0_sha256",
        }
        for index, record in enumerate(records):
            if set(record) != required_record_fields:
                raise RuntimeError(
                    f"Task2 paired audit record {index} fields differ"
                )
            if (
                int(record["reset_state_id"]) != index
                or int(record["init_state_id"]) != index
                or int(record["task_id"]) != 2
                or int(record["policy_version"]) != evaluation_step
                or int(record["transport_reset_state_id"]) != index + 100
                or record["initial_observation_source"]
                != "standalone_simulator_exact50"
                or type(record["fd_prediction"]) is not bool
                or type(record["real_prediction"]) is not bool
                or type(record["real_success"]) is not bool
            ):
                raise RuntimeError(
                    f"Task2 paired audit record {index} identity differs"
                )
            first_success_step = record["first_success_step"]
            if first_success_step is not None and (
                type(first_success_step) is not int
                or not 1 <= first_success_step <= 240
            ):
                raise RuntimeError(
                    f"Task2 paired audit record {index} success step differs"
                )
            if record["real_success"] != (first_success_step is not None):
                raise RuntimeError(
                    f"Task2 paired audit record {index} success identity differs"
                )
            action_steps = int(record["action_steps_hashed"])
            expected_action_steps = (
                240 if first_success_step is None else first_success_step
            )
            if (
                action_steps != expected_action_steps
                or int(record["chunk_count"]) != (action_steps + 15) // 16
                or int(record["env_rank"]) not in range(8)
                or int(record["env_lane"]) not in range(4)
                or int(record["wave"]) not in range(2)
                or int(record["simulator_reset_seed"]) < 0
            ):
                raise RuntimeError(
                    f"Task2 paired audit record {index} route identity differs"
                )
            policy_rng_identity = record["policy_rng_identity"]
            if (
                not isinstance(policy_rng_identity, dict)
                or set(policy_rng_identity)
                != {
                    "task_id",
                    "init_state_id",
                    "chunk_index",
                    "trajectory_slot",
                    "episode_index",
                }
                or int(policy_rng_identity.get("task_id", -1)) != 2
                or int(policy_rng_identity.get("init_state_id", -1)) != index
                or int(policy_rng_identity.get("chunk_index", -1)) != 0
                or int(policy_rng_identity.get("trajectory_slot", -1))
                != int(record["env_rank"]) * 4 + int(record["env_lane"])
                or int(policy_rng_identity.get("episode_index", -1))
                != int(record["wave"])
            ):
                raise RuntimeError(
                    f"Task2 paired audit record {index} RNG identity differs"
                )
            for hash_name in (
                "actions_full64_chain_sha256",
                "actions_raw10_sha256",
                "actions_raw10_executed_sha256",
                "actions_simulator7_sha256",
                "actions_simulator7_executed_sha256",
                "front_x0_sha256",
                "wrist_x0_sha256",
            ):
                digest = record[hash_name]
                if (
                    not isinstance(digest, str)
                    or len(digest) != 64
                    or any(character not in "0123456789abcdef" for character in digest)
                ):
                    raise RuntimeError(
                        f"Task2 paired audit record {index} action hash differs"
                    )
            for score_name in ("fd_rm_score", "real_rm_score"):
                score = float(record[score_name])
                if not math.isfinite(score) or not 0.0 <= score <= 1.0:
                    raise RuntimeError(
                        f"Task2 paired audit record {index} RM score differs"
                    )
            for view_name in ("front", "wrist"):
                view = record[view_name]
                if not isinstance(view, dict) or set(view) != {
                    "exact_match_frames",
                    "finite_psnr_frames",
                    "psnr_finite_mean",
                    "ssim_mean",
                }:
                    raise RuntimeError(
                        f"Task2 paired audit record {index} {view_name} fields differ"
                    )
                exact_frames = int(view["exact_match_frames"])
                finite_frames = int(view["finite_psnr_frames"])
                psnr = float(view["psnr_finite_mean"])
                ssim = float(view["ssim_mean"])
                if (
                    exact_frames < 0
                    or finite_frames <= 0
                    or exact_frames + finite_frames != 240
                    or not math.isfinite(psnr)
                    or not math.isfinite(ssim)
                    or not -1.0 <= ssim <= 1.0
                ):
                    raise RuntimeError(
                        f"Task2 paired audit record {index} {view_name} metric differs"
                    )

        log_root = Path(str(self.cfg.runner.logger.log_path)).resolve()
        ab_evidence = None
        evidence_paths = [
            result.get("fd_action_coordinate_ab_evidence")
            for result in env_results
            if result.get("fd_action_coordinate_ab_evidence") is not None
        ]
        if evaluation_step == 0:
            ab_root = log_root / "preflight/fd_action_coordinate_ab"
            ab_path = ab_root / "FD_ACTION_COORDINATE_AB_EVIDENCE.json"
            if evidence_paths != [str(ab_path)]:
                raise RuntimeError(
                    "Task2 FD action-coordinate A/B producer identity differs"
                )
            ab = json.loads(ab_path.read_text(encoding="utf-8"))
            fixed = ab.get("fixed_path", {})
            old = ab.get("old_path", {})
            actions = ab.get("actions", {})
            if (
                ab.get("format") != "task2_fd_action_coordinate_ab_evidence"
                or ab.get("format_version") != 1
                or ab.get("run_id") != os.environ.get("RUN_ID")
                or ab.get("status")
                != "complete_fixed_raw10_vs_known_incorrect_negative_control"
                or fixed.get("technical_status")
                != "PASSED_ACTION_COORDINATE_CONTRACT"
                or old.get("technical_status")
                != "FAILED_ACTION_COORDINATE_CONTRACT_NEGATIVE_CONTROL"
                or ab.get("historical_fixed_action_exact50")
                != {
                    "rerun": False,
                    "status": "USER_WAIVED_PROTOCOL_DEVIATION",
                    "technical_gate_status": "FAILED_NOT_PASSED",
                }
                or actions.get("executed_libero7", {}).get("shape") != [240, 7]
                or actions.get("fixed_raw_rot6d10", {}).get("shape") != [240, 10]
                or actions.get("old_normalized_model10", {}).get("shape")
                != [240, 10]
                or actions.get("fixed_raw_rot6d10", {}).get("sha256")
                == actions.get("old_normalized_model10", {}).get("sha256")
            ):
                raise RuntimeError("Task2 FD action-coordinate A/B contract differs")
            for branch in (fixed, old):
                rm = branch.get("rm", {})
                video = branch.get("video", {})
                if (
                    rm.get("window_count") != 45
                    or len(rm.get("window_scores", [])) != 45
                    or len(rm.get("top2", [])) != 2
                    or type(rm.get("binary_prediction")) is not bool
                    or video.get("camera_order") != ["front_left", "wrist_right"]
                    or video.get("fps") != 20
                    or video.get("frame_count") != 240
                ):
                    raise RuntimeError("Task2 FD action-coordinate A/B evidence differs")
            artifacts = [ab["arrays"], fixed["video"], old["video"]]
            expected_names = {
                "CURRENT_X0_ACTIONS_AB.npz",
                "fixed_canonical_raw_rot6d10.mp4",
                "old_normalized_model10_as_raw_rot6d10.mp4",
            }
            if {artifact.get("filename") for artifact in artifacts} != expected_names:
                raise RuntimeError("Task2 FD action-coordinate A/B inventory differs")
            for artifact in artifacts:
                artifact_path = ab_root / str(artifact["filename"])
                data = artifact_path.read_bytes()
                if (
                    len(data) != artifact.get("size")
                    or hashlib.sha256(data).hexdigest() != artifact.get("sha256")
                ):
                    raise RuntimeError(
                        "Task2 FD action-coordinate A/B artifact readback differs"
                    )
            ab_evidence = ab
        elif evidence_paths:
            raise RuntimeError(
                "Task2 FD action-coordinate A/B must run only at formal step0"
            )
        simulator_manifest = json.loads(
            (
                log_root
                / "canonical_results"
                / f"step-{evaluation_step:08d}"
                / "RESULT_MANIFEST.json"
            ).read_text(encoding="utf-8")
        )
        simulator_successes = simulator_manifest.get("result", {}).get(
            "success_count"
        )
        real_successes = sum(int(record["real_success"]) for record in records)
        exact_diagnostic = getattr(self, "_task2_exact_diagnostic", None)
        if (
            not isinstance(exact_diagnostic, dict)
            or exact_diagnostic.get("evaluation_step") != evaluation_step
            or not isinstance(exact_diagnostic.get("records"), list)
            or len(exact_diagnostic["records"]) != 50
        ):
            raise RuntimeError("Task2 exact50 pre-gate diagnostic is missing")
        exact_records = exact_diagnostic["records"]
        if (
            [int(record["reset_state_id"]) for record in exact_records]
            != list(range(50))
            or sum(int(record["success"]) for record in exact_records)
            != simulator_successes
        ):
            raise RuntimeError("Task2 exact50 pre-gate diagnostic identity differs")
        comparisons = []
        for reset_state_id, (exact_record, paired_record) in enumerate(
            zip(exact_records, records, strict=True)
        ):
            comparisons.append(
                {
                    "action_hash_match": (
                        exact_record["actions_simulator7_executed_sha256"]
                        == paired_record[
                            "actions_simulator7_executed_sha256"
                        ]
                        and exact_record["action_steps_hashed"]
                        == paired_record["action_steps_hashed"]
                    ),
                    "first_success_step_match": (
                        exact_record["first_success_step"]
                        == paired_record["first_success_step"]
                    ),
                    "policy_rng_identity_match": (
                        exact_record["policy_rng_identity"]
                        == paired_record["policy_rng_identity"]
                    ),
                    "reset_seed_match": (
                        int(exact_record["simulator_reset_seed"])
                        == int(paired_record["simulator_reset_seed"])
                    ),
                    "paired": paired_record,
                    "reset_state_id": reset_state_id,
                    "route_identity_match": (
                        int(exact_record["env_rank"])
                        == int(paired_record["env_rank"])
                        and int(exact_record["env_lane"])
                        == int(paired_record["env_lane"])
                        and int(exact_record["transport_reset_state_id"])
                        == int(paired_record["transport_reset_state_id"])
                    ),
                    "standalone_exact50": exact_record,
                    "success_match": (
                        bool(exact_record["success"])
                        == bool(paired_record["real_success"])
                    ),
                    "x0_pixels_match": (
                        exact_record["front_x0_sha256"]
                        == paired_record["front_x0_sha256"]
                        and exact_record["wrist_x0_sha256"]
                        == paired_record["wrist_x0_sha256"]
                    ),
                }
            )
        pre_gate_payload = {
            "diagnostic_only": True,
            "early_stopping": False,
            "evaluation_step": evaluation_step,
            "format": "task2_paired_audit_pre_gate_diagnostic",
            "format_version": 1,
            "paired_simulator_successes": real_successes,
            "promotion_eligible": False,
            "records": comparisons,
            "standalone_exact50_successes": simulator_successes,
            "status": "complete_before_identity_gate",
            "summary": {
                "action_hash_match_count": sum(
                    int(record["action_hash_match"])
                    for record in comparisons
                ),
                "first_success_step_match_count": sum(
                    int(record["first_success_step_match"])
                    for record in comparisons
                ),
                "success_match_count": sum(
                    int(record["success_match"])
                    for record in comparisons
                ),
                "policy_rng_identity_match_count": sum(
                    int(record["policy_rng_identity_match"])
                    for record in comparisons
                ),
                "reset_seed_match_count": sum(
                    int(record["reset_seed_match"])
                    for record in comparisons
                ),
                "route_identity_match_count": sum(
                    int(record["route_identity_match"])
                    for record in comparisons
                ),
                "x0_pixels_match_count": sum(
                    int(record["x0_pixels_match"])
                    for record in comparisons
                ),
            },
            "training_feedback": False,
        }
        pre_gate_payload["receipt_sha256"] = self._task2_contract_sha256(
            pre_gate_payload
        )
        pre_gate_path = (
            log_root
            / "paired_audits"
            / f"step-{evaluation_step:08d}"
            / "PAIRED_AUDIT_PRE_GATE_DIAGNOSTIC.json"
        )
        self._write_json_no_clobber(pre_gate_path, pre_gate_payload)
        if (
            simulator_manifest.get("evaluation", {}).get("global_step")
            != evaluation_step
            or simulator_manifest.get("result", {}).get("episode_count") != 50
            or type(simulator_successes) is not int
            or simulator_successes != real_successes
            or not all(
                comparison[field]
                for comparison in comparisons
                for field in (
                    "action_hash_match",
                    "first_success_step_match",
                    "policy_rng_identity_match",
                    "reset_seed_match",
                    "route_identity_match",
                    "success_match",
                    "x0_pixels_match",
                )
            )
        ):
            raise RuntimeError(
                "Task2 paired audit does not reproduce simulator exact50 success; "
                f"pre-gate diagnostic: {pre_gate_path}"
            )

        def summarize_scores(name: str) -> dict[str, float]:
            values = torch.tensor(
                [float(record[name]) for record in records], dtype=torch.float64
            )
            quantiles = torch.quantile(
                values,
                torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64),
            )
            return {
                "min": float(values.min().item()),
                "mean": float(values.mean().item()),
                "median": float(quantiles[2].item()),
                "max": float(values.max().item()),
                "p05": float(quantiles[0].item()),
                "p25": float(quantiles[1].item()),
                "p75": float(quantiles[3].item()),
                "p95": float(quantiles[4].item()),
            }

        def summarize_view(name: str) -> dict[str, float | int | bool]:
            exact_frames = sum(
                int(record[name]["exact_match_frames"]) for record in records
            )
            finite_frames = sum(
                int(record[name]["finite_psnr_frames"]) for record in records
            )
            psnr_weighted_sum = sum(
                float(record[name]["psnr_finite_mean"])
                * int(record[name]["finite_psnr_frames"])
                for record in records
            )
            return {
                "frame_count": 50 * 240,
                "exact_match_frames": exact_frames,
                "contains_infinite_psnr_frames": bool(exact_frames),
                "finite_psnr_frames": finite_frames,
                "psnr_finite_frame_mean_db": psnr_weighted_sum / finite_frames,
                "ssim_frame_mean": sum(
                    float(record[name]["ssim_mean"]) for record in records
                )
                / 50.0,
            }

        front_summary = summarize_view("front")
        wrist_summary = summarize_view("wrist")
        dual_finite_frames = int(front_summary["finite_psnr_frames"]) + int(
            wrist_summary["finite_psnr_frames"]
        )
        dual_summary = {
            "frame_count": 2 * 50 * 240,
            "exact_match_frames": int(front_summary["exact_match_frames"])
            + int(wrist_summary["exact_match_frames"]),
            "contains_infinite_psnr_frames": bool(
                front_summary["contains_infinite_psnr_frames"]
                or wrist_summary["contains_infinite_psnr_frames"]
            ),
            "finite_psnr_frames": dual_finite_frames,
            "psnr_finite_frame_mean_db": (
                float(front_summary["psnr_finite_frame_mean_db"])
                * int(front_summary["finite_psnr_frames"])
                + float(wrist_summary["psnr_finite_frame_mean_db"])
                * int(wrist_summary["finite_psnr_frames"])
            )
            / dual_finite_frames,
            "ssim_frame_mean": (
                float(front_summary["ssim_frame_mean"])
                + float(wrist_summary["ssim_frame_mean"])
            )
            / 2.0,
        }
        real_positive = sum(int(record["real_prediction"]) for record in records)
        fd_positive = sum(int(record["fd_prediction"]) for record in records)
        real_positive_fd_negative = sum(
            int(record["real_prediction"] and not record["fd_prediction"])
            for record in records
        )
        real_negative_fd_positive = sum(
            int(not record["real_prediction"] and record["fd_prediction"])
            for record in records
        )
        mismatch_count = real_positive_fd_negative + real_negative_fd_positive

        contract_cfg = self.cfg.runner.task2_fd10000_imagined_checkpoint_contract
        self._task2_frozen_report_cache_step = None
        self._task2_frozen_report_cache = None
        _, frozen_runtime = self._collect_task2_fd10000_frozen_reports(contract_cfg)
        payload = {
            "format": "cosmos3_edge_task2_fd10000_paired_same_action_audit",
            "format_version": 1,
            "status": "complete",
            "candidate_status": "candidate_not_promoted",
            "experimental": True,
            "evaluation_step": evaluation_step,
            "policy_version": evaluation_step,
            "episode_count": 50,
            "task_id": 2,
            "simulator_successes": real_successes,
            "simulator_success_rate": real_successes / 50.0,
            "real_rm": {
                "positive_count": real_positive,
                "positive_rate": real_positive / 50.0,
                "scores": summarize_scores("real_rm_score"),
            },
            "fd_rm": {
                "positive_count": fd_positive,
                "positive_rate": fd_positive / 50.0,
                "scores": summarize_scores("fd_rm_score"),
            },
            "prediction_disagreement_count": mismatch_count,
            "real_positive_fd_negative": real_positive_fd_negative,
            "real_negative_fd_positive": real_negative_fd_positive,
            "visual_metrics": {
                "front": front_summary,
                "wrist": wrist_summary,
                "dual": dual_summary,
            },
            "trajectories": records,
            "frozen_runtime": frozen_runtime,
            "fd_action_coordinate_ab_evidence": ab_evidence,
            "training_feedback": False,
            "early_stopping": False,
        }
        payload["receipt_sha256"] = self._task2_contract_sha256(payload)
        result_root = log_root / "paired_audits" / f"step-{evaluation_step:08d}"
        self._write_json_no_clobber(result_root / "RESULT.json", payload)
        self._write_json_no_clobber(
            result_root / "RESULT_COMPLETE",
            {
                "evaluation_step": evaluation_step,
                "receipt_sha256": payload["receipt_sha256"],
                "status": "complete",
            },
        )
        if evaluation_step == 0:
            step0_gate = {
                "evaluation_step": 0,
                "fixed_scientific_result_required": False,
                "invalidated_prior_result": {
                    "run_id": "dreamrl-1n8g-19700101t000000z",
                    "fd_positive_count": 1,
                    "prediction_disagreement_count": 46,
                    "status": "INVALIDATED_ACTION_COORDINATE_BUG_DIAGNOSTIC_ONLY",
                },
                "known_rm_specificity_risk": {
                    "tp": 36,
                    "fp": 11,
                    "tn": 2,
                    "fn": 1,
                    "training_feedback": False,
                    "early_stopping": False,
                    "threshold_tuning": False,
                },
                "optimizer_update_allowed": True,
                "paired_result_receipt_sha256": payload["receipt_sha256"],
                "status": "PASSED_TECHNICAL_CONTRACT",
                "technical_checks": [
                    "executed_libero7_to_canonical_raw_rot6d10",
                    "canonical_x0_and_same_action_simulator_replay",
                    "euler4_solver_and_frozen_runtime_fingerprint",
                    "rm_45_windows_top2_binary_and_artifact_completeness",
                ],
                "training_feedback": False,
            }
            step0_gate["receipt_sha256"] = self._task2_contract_sha256(step0_gate)
            self._write_json_no_clobber(
                result_root / "STEP0_TECHNICAL_GATE.json", step0_gate
            )
        return {
            "prediction_disagreement_count": float(mismatch_count),
            "real_positive_fd_negative": float(real_positive_fd_negative),
            "real_negative_fd_positive": float(real_negative_fd_positive),
            "real_rm_positive_count": float(real_positive),
            "fd_rm_positive_count": float(fd_positive),
            "front_ssim": float(front_summary["ssim_frame_mean"]),
            "front_psnr": float(front_summary["psnr_finite_frame_mean_db"]),
            "wrist_ssim": float(wrist_summary["ssim_frame_mean"]),
            "wrist_psnr": float(wrist_summary["psnr_finite_frame_mean_db"]),
            "dual_ssim": float(dual_summary["ssim_frame_mean"]),
            "dual_psnr": float(dual_summary["psnr_finite_frame_mean_db"]),
        }

    def _log_ranked_metrics(
        self,
        metrics_list: list[dict] | None,
        step: int,
        prefix: str,
        worker_group_name: str,
        add_prefix: bool = True,
    ):
        if not self.enable_per_worker_metric_log or not metrics_list:
            return
        for rank, metrics in enumerate(metrics_list):
            if not metrics:
                continue
            metrics_to_log = (
                {f"{prefix}/{k}": v for k, v in metrics.items()}
                if add_prefix
                else metrics
            )
            self.metric_logger.log(
                data=metrics_to_log,
                step=step,
                worker_group_name=worker_group_name,
                rank=rank,
            )

    def _aggregate_numeric_metrics(self, metrics_list: list[dict] | None) -> dict:
        if not metrics_list:
            return {}
        merged_metrics = defaultdict(list)
        for metrics in metrics_list:
            if not metrics:
                continue
            for key, value in metrics.items():
                merged_metrics[key].append(value)
        return {
            key: (sum(values) / len(values))
            for key, values in merged_metrics.items()
            if values
        }

    def _process_ranked_numeric_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = self._aggregate_numeric_metrics(metric_list)
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = self._aggregate_numeric_metrics(
                    metrics_list
                )
        return aggregated_metrics, ranked_metrics_list

    def _process_ranked_eval_results(
        self, results: list[dict], metric_field: str
    ) -> tuple[dict, list[dict]]:
        metric_list: list[dict] = []
        per_rank_metrics: dict[int, list[dict]] = defaultdict(list)
        for result in results:
            metrics = result.get(metric_field, None)
            if not metrics:
                continue
            metric_list.append(metrics)
            rank = result.get("rank", None)
            if rank is not None:
                per_rank_metrics[int(rank)].append(metrics)

        aggregated_metrics = (
            compute_evaluate_metrics(metric_list) if metric_list else {}
        )
        ranked_metrics_list: list[dict] = []
        if per_rank_metrics:
            max_rank = max(per_rank_metrics.keys())
            ranked_metrics_list = [{} for _ in range(max_rank + 1)]
            for rank, metrics_list in per_rank_metrics.items():
                ranked_metrics_list[rank] = compute_evaluate_metrics(metrics_list)
        return aggregated_metrics, ranked_metrics_list

    @staticmethod
    def _split_pipeline_actor_results(
        results: list[dict] | None,
    ) -> tuple[list[dict], list[dict]]:
        if not results:
            return [], []
        rollout_metrics = [result.get("rollout_metrics", {}) for result in results]
        training_metrics = [result.get("training_metrics", {}) for result in results]
        return rollout_metrics, training_metrics

    def _maybe_eval_and_checkpoint(self, step: int) -> dict:
        self._eval_early_stop_requested = False
        run_val, save_model, _ = check_progress(
            self.global_step,
            self.max_steps,
            self.cfg.runner.val_check_interval,
            self.cfg.runner.save_interval,
            1.0,
            run_time_exceeded=False,
        )
        if self.global_step == self.max_steps:
            eval_at_train_end = self.cfg.runner.get("eval_at_train_end", True)
            save_at_train_end = self.cfg.runner.get("save_at_train_end", True)
            if type(eval_at_train_end) is not bool:
                raise TypeError("runner.eval_at_train_end must be a boolean")
            if type(save_at_train_end) is not bool:
                raise TypeError("runner.save_at_train_end must be a boolean")
            if (
                not eval_at_train_end
                and not safe_is_divisible(
                    self.global_step, self.cfg.runner.val_check_interval
                )
            ):
                run_val = False
            if (
                not save_at_train_end
                and not safe_is_divisible(
                    self.global_step, self.cfg.runner.save_interval
                )
            ):
                save_model = False
        if self.cfg.runner.get("defer_post_update_eval", False):
            run_val = False

        eval_metrics = {}
        if run_val:
            with self.timer("eval"):
                self._set_worker_global_step()
                self.update_rollout_weights()
                self._write_live_eval_sync_fingerprint_receipt()
                eval_metrics = self.evaluate(evaluation_step=self.global_step)
                eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                if _is_task2_imagined_config(self.cfg):
                    imagined_eval_metrics = self.evaluate_task2_imagined(
                        self.global_step
                    )
                    eval_metrics.update(
                        {
                            f"eval/task2_imagined/{key}": value
                            for key, value in imagined_eval_metrics.items()
                        }
                    )
                    if self.global_step in {0, 100, 200}:
                        paired_audit_metrics = self.evaluate_task2_paired_audit(
                            self.global_step
                        )
                        eval_metrics.update(
                            {
                                f"eval/task2_paired/{key}": value
                                for key, value in paired_audit_metrics.items()
                            }
                        )
                self.metric_logger.log(data=eval_metrics, step=step)
                self._eval_early_stop_requested = self._maybe_enforce_eval_early_stop(
                    self.global_step
                )

        if save_model:
            self._save_checkpoint()
        elif (
            snapshot_interval := int(self.cfg.runner.get("eval_snapshot_interval", -1))
        ) > 0 and safe_is_divisible(self.global_step, snapshot_interval):
            self._save_eval_snapshot()

        return eval_metrics

    def _enforce_optimizer_update_contract(
        self, actor_training_metrics: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        config = self.cfg.runner.get("optimizer_update_contract", {})
        if not bool(config.get("enabled", False)):
            return None
        expected_ranks = int(config.get("expected_actor_ranks", -1))
        expected_updates = int(
            config.get("expected_updates_per_outer_step", -1)
        )
        if expected_ranks <= 0 or expected_updates <= 0:
            raise ValueError("optimizer-update contract expectations must be positive")
        if (
            not isinstance(actor_training_metrics, list)
            or len(actor_training_metrics) != expected_ranks
        ):
            raise RuntimeError(
                "optimizer-update contract actor rank count mismatch"
            )

        forbid_critic_metrics = bool(
            config.get("forbid_critic_metrics", False)
        )
        rows = []
        task2 = _is_task2_imagined_config(self.cfg)
        expected_adamw_start = int(self.global_step) * expected_updates
        for rank, metrics in enumerate(actor_training_metrics):
            if not isinstance(metrics, dict):
                raise RuntimeError(
                    f"optimizer-update contract rank {rank} metrics are invalid"
                )
            updates = metrics.get("actor/optimizer_updates")
            if (
                isinstance(updates, bool)
                or not isinstance(updates, (int, float))
                or not math.isfinite(float(updates))
                or float(updates) != float(expected_updates)
            ):
                raise RuntimeError(
                    "optimizer-update contract expected "
                    f"{expected_updates} updates on rank {rank}, observed {updates}"
                )
            critic_metrics = sorted(
                key for key in metrics if key.startswith("critic/")
            )
            if forbid_critic_metrics and critic_metrics:
                raise RuntimeError(
                    "optimizer-update contract observed critic metrics on "
                    f"rank {rank}: {critic_metrics}"
                )
            adamw_steps = None
            if task2:
                adamw_steps = {
                    "start": metrics.get("actor/adamw_state_step_start"),
                    "first_update": metrics.get(
                        "actor/adamw_state_step_first_update"
                    ),
                    "final": metrics.get("actor/adamw_state_step_final"),
                }
                expected_adamw = {
                    "start": float(expected_adamw_start),
                    "first_update": float(expected_adamw_start + 1),
                    "final": float(expected_adamw_start + expected_updates),
                }
                if adamw_steps != expected_adamw:
                    raise RuntimeError(
                        "Task2 fresh AdamW step contract differs on "
                        f"rank {rank}: {adamw_steps} != {expected_adamw}"
                    )
            rows.append(
                {
                    "rank": rank,
                    "optimizer_updates": int(updates),
                    "critic_metrics": critic_metrics,
                    "adamw_state_steps": adamw_steps,
                }
            )

        payload = {
            "accepted": True,
            "source_policy_version": int(self.global_step),
            "result_policy_version": int(self.global_step + 1),
            "expected_actor_ranks": expected_ranks,
            "expected_updates_per_outer_step": expected_updates,
            "forbid_critic_metrics": forbid_critic_metrics,
            "task2_fresh_adamw_semantics": task2,
            "rows": rows,
        }
        output = Path(str(self.cfg.runner.logger.log_path)) / (
            f"optimizer_update_contract_outer_{self.global_step:08d}.json"
        )
        self._write_json_no_clobber(output, payload)
        return payload

    def _refill_rollouts_enabled(self) -> bool:
        algorithm_cfg = self.cfg.get("algorithm", {})
        return bool(algorithm_cfg.get("refill_filtered_rollouts", False))

    def _configured_refill_priority_task_ids(self) -> tuple[int, ...]:
        algorithm_cfg = self.cfg.get("algorithm", {})
        prioritize_tasks = bool(algorithm_cfg.get("refill_prioritize_new_tasks", False))
        balance_tasks = bool(algorithm_cfg.get("refill_balance_tasks", False))
        if balance_tasks and not prioritize_tasks:
            raise ValueError("balanced task refill requires task priority")
        if not prioritize_tasks:
            return ()
        if not self._refill_rollouts_enabled():
            raise ValueError("new-task refill priority requires filtered refill")
        group_diagnostic_cfg = self.cfg.runner.get("group_diagnostic", {})
        if not group_diagnostic_cfg.get("enabled", False):
            raise ValueError("new-task refill priority requires group diagnostics")

        configured = tuple(algorithm_cfg.get("refill_priority_task_ids", []))
        if not configured:
            raise ValueError("refill priority task IDs must not be empty")
        if any(type(task_id) is not int or task_id < 0 for task_id in configured):
            raise ValueError("refill priority task IDs must be non-negative integers")
        if len(set(configured)) != len(configured):
            raise ValueError("refill priority task IDs must be unique")
        return configured

    def _configured_refill_task_schedule(self) -> tuple[int, ...]:
        algorithm_cfg = self.cfg.get("algorithm", {})
        schedule = algorithm_cfg.get("refill_task_schedule", None)
        configured = tuple(algorithm_cfg.get("refill_task_schedule_ids", []))
        if schedule is None:
            if configured:
                raise ValueError(
                    "refill task schedule IDs require an explicit task schedule"
                )
            return ()
        if schedule != "round_robin":
            raise ValueError("refill task schedule must be 'round_robin'")
        if not self._refill_rollouts_enabled():
            raise ValueError("refill task schedule requires filtered rollout refill")
        group_diagnostic_cfg = self.cfg.runner.get("group_diagnostic", {})
        if not group_diagnostic_cfg.get("enabled", False):
            raise ValueError("refill task schedule requires group diagnostics")
        if not configured:
            raise ValueError("refill task schedule IDs must not be empty")
        if any(type(task_id) is not int or task_id < 0 for task_id in configured):
            raise ValueError("refill task schedule IDs must be non-negative integers")
        if len(set(configured)) != len(configured):
            raise ValueError("refill task schedule IDs must be unique")
        return configured

    @staticmethod
    def _round_robin_candidate_task_ids(
        *,
        active_ranks: tuple[int, ...],
        rollout_epoch: int,
        task_ids: tuple[int, ...],
        start_index: int,
    ) -> tuple[dict[int, tuple[int, ...]], int]:
        if (
            not active_ranks
            or tuple(sorted(active_ranks)) != active_ranks
            or len(set(active_ranks)) != len(active_ranks)
            or any(type(rank) is not int or rank < 0 for rank in active_ranks)
        ):
            raise ValueError("round-robin candidate ranks must be sorted and unique")
        if type(rollout_epoch) is not int or rollout_epoch <= 0:
            raise ValueError("round-robin candidate rollout epoch must be positive")
        if (
            not task_ids
            or len(set(task_ids)) != len(task_ids)
            or any(type(task_id) is not int or task_id < 0 for task_id in task_ids)
        ):
            raise ValueError("round-robin candidate task IDs are invalid")
        if type(start_index) is not int or start_index < 0:
            raise ValueError("round-robin candidate start index must be non-negative")

        schedule = {rank: [] for rank in active_ranks}
        candidate_index = start_index
        for _epoch in range(rollout_epoch):
            for rank in active_ranks:
                schedule[rank].append(task_ids[candidate_index % len(task_ids)])
                candidate_index += 1
        return (
            {rank: tuple(rank_task_ids) for rank, rank_task_ids in schedule.items()},
            candidate_index,
        )

    @staticmethod
    def _next_refill_priority_task_ids(
        statuses_by_node: dict[int, dict],
        configured_task_ids: tuple[int, ...],
        *,
        min_retained_groups: int | None = None,
    ) -> tuple[int, ...]:
        if not configured_task_ids:
            return ()
        if min_retained_groups is not None and (
            type(min_retained_groups) is not int or min_retained_groups <= 0
        ):
            raise ValueError("minimum retained groups must be a positive integer")
        configured = set(configured_task_ids)
        candidate_groups_by_task = dict.fromkeys(configured_task_ids, 0)
        retained_groups_by_task = dict.fromkeys(configured_task_ids, 0)
        for node_rank, status in statuses_by_node.items():
            task_histogram = status.get("task_histogram")
            if not isinstance(task_histogram, dict):
                raise RuntimeError(
                    f"filtered refill node {node_rank} task histogram is missing"
                )
            for raw_task_id, partition in task_histogram.items():
                try:
                    task_id = int(raw_task_id)
                except (TypeError, ValueError) as error:
                    raise RuntimeError(
                        f"filtered refill node {node_rank} has invalid task ID"
                    ) from error
                if str(task_id) != str(raw_task_id) or task_id not in configured:
                    raise RuntimeError(
                        f"filtered refill task {raw_task_id} is not configured"
                    )
                if (
                    not isinstance(partition, dict)
                    or "retained_groups" not in partition
                ):
                    raise RuntimeError(
                        f"filtered refill task {task_id} partition is incomplete"
                    )
                candidate_groups = int(partition.get("candidate_groups", 0))
                retained_groups = int(partition["retained_groups"])
                if candidate_groups < 0 or retained_groups < 0:
                    raise RuntimeError(
                        f"filtered refill task {task_id} count is negative"
                    )
                candidate_groups_by_task[task_id] += candidate_groups
                retained_groups_by_task[task_id] += retained_groups
        configured_order = {
            task_id: index for index, task_id in enumerate(configured_task_ids)
        }
        if min_retained_groups is None:
            underrepresented = (
                task_id
                for task_id in configured_task_ids
                if candidate_groups_by_task[task_id] == 0
            )
        else:
            underrepresented = (
                task_id
                for task_id in configured_task_ids
                if retained_groups_by_task[task_id] < min_retained_groups
            )
        return tuple(
            sorted(
                underrepresented,
                key=lambda task_id: (
                    retained_groups_by_task[task_id],
                    configured_order[task_id],
                ),
            )
        )

    def _validate_refill_statuses(
        self,
        statuses: list[dict],
        *,
        attempt: int | None = None,
        priority_task_ids: tuple[int, ...] = (),
        enforce_priority: bool = False,
    ) -> dict[int, dict]:
        num_nodes = int(self.cfg.cluster.num_nodes)
        if not statuses or len(statuses) % num_nodes:
            raise RuntimeError(
                "filtered rollout refill requires equally sized actor ranks per node"
            )

        expected_ranks_per_node = len(statuses) // num_nodes
        statuses_by_node: dict[int, list[dict]] = defaultdict(list)
        for status in statuses:
            if not isinstance(status, dict) or "node_rank" not in status:
                raise RuntimeError("actor returned an invalid filtered refill status")
            statuses_by_node[int(status["node_rank"])].append(status)

        expected_nodes = set(range(num_nodes))
        if set(statuses_by_node) != expected_nodes:
            raise RuntimeError(
                "filtered rollout refill status does not cover every cluster node"
            )

        canonical: dict[int, dict] = {}
        for node_rank in sorted(statuses_by_node):
            node_statuses = statuses_by_node[node_rank]
            if len(node_statuses) != expected_ranks_per_node:
                raise RuntimeError(
                    f"filtered refill rank count is uneven for node {node_rank}"
                )
            first = node_statuses[0]
            if any(status != first for status in node_statuses[1:]):
                raise RuntimeError(
                    f"filtered refill ranks disagree for node {node_rank}"
                )

            required_fields = {
                "candidate_groups",
                "eligible_groups",
                "rejected_low_groups",
                "rejected_high_groups",
                "retained_groups",
                "overflow_groups",
                "complete",
                "attempt",
                "target_groups",
                "node_complete",
            }
            if not required_fields.issubset(first):
                raise RuntimeError(
                    f"filtered refill status is incomplete for node {node_rank}"
                )
            candidate = int(first["candidate_groups"])
            eligible = int(first["eligible_groups"])
            rejected = int(first["rejected_low_groups"]) + int(
                first["rejected_high_groups"]
            )
            retained = int(first["retained_groups"])
            overflow = int(first["overflow_groups"])
            target = int(first["target_groups"])
            node_complete = bool(first["node_complete"])
            status_attempt = int(first["attempt"])
            if (
                candidate != eligible + rejected
                or eligible != retained + overflow
                or retained > target
                or bool(first["complete"]) != node_complete
                or node_complete != (retained == target)
            ):
                raise RuntimeError(
                    f"filtered refill status is inconsistent for node {node_rank}"
                )
            if attempt is not None:
                if status_attempt > attempt or (
                    not node_complete and status_attempt != attempt
                ):
                    raise RuntimeError(
                        f"filtered refill node {node_rank} reported attempt "
                        f"{status_attempt} while runner is on attempt {attempt}"
                    )
                if enforce_priority and status_attempt == attempt:
                    reported_priority = first.get("priority_task_ids")
                    if reported_priority != list(priority_task_ids):
                        raise RuntimeError(
                            f"filtered refill node {node_rank} priority task IDs "
                            "do not match the runner"
                        )
            canonical[node_rank] = first
        return canonical

    @staticmethod
    def _refill_metrics(
        statuses_by_node: dict[int, dict],
        attempts: int,
        *,
        env_groups_per_attempt: tuple[int, ...] = (),
        candidate_capacity_per_attempt: tuple[int, ...] = (),
    ) -> dict[str, int]:
        sum_fields = (
            "candidate_groups",
            "eligible_groups",
            "rejected_low_groups",
            "rejected_high_groups",
            "retained_groups",
            "overflow_groups",
        )
        metrics = {"attempts": attempts}
        metrics.update(
            {
                field: sum(int(status[field]) for status in statuses_by_node.values())
                for field in sum_fields
            }
        )
        metrics["complete_nodes"] = sum(
            int(status["node_complete"]) for status in statuses_by_node.values()
        )
        if env_groups_per_attempt:
            metrics["env_groups"] = sum(env_groups_per_attempt)
            metrics["second_attempt_env_groups"] = (
                env_groups_per_attempt[1] if len(env_groups_per_attempt) > 1 else 0
            )
        if candidate_capacity_per_attempt:
            metrics["candidate_capacity_groups"] = sum(candidate_capacity_per_attempt)
            metrics["second_attempt_candidate_capacity_groups"] = (
                candidate_capacity_per_attempt[1]
                if len(candidate_capacity_per_attempt) > 1
                else 0
            )
        return metrics

    def _refill_rank_geometry(
        self, *, rollout_epoch: int | None = None
    ) -> tuple[int, int, int]:
        expected_ranks = int(
            self.cfg.runner.group_diagnostic.get("expected_actor_ranks", 0)
        )
        num_nodes = int(self.cfg.cluster.num_nodes)
        if expected_ranks <= 0 or num_nodes <= 0 or expected_ranks % num_nodes:
            raise ValueError("refill EnvGroup shrink requires even actor node geometry")

        total_envs = int(self.cfg.env.train.total_num_envs)
        rollout_epoch = (
            int(self.cfg.env.train.rollout_epoch)
            if rollout_epoch is None
            else int(rollout_epoch)
        )
        group_size = int(self.cfg.algorithm.group_size)
        candidate_trajectories = total_envs * rollout_epoch
        denominator = expected_ranks * group_size
        if candidate_trajectories <= 0 or candidate_trajectories % denominator:
            raise ValueError(
                "refill EnvGroup shrink requires an integer group count per rank"
            )
        groups_per_rank = candidate_trajectories // denominator
        return expected_ranks, expected_ranks // num_nodes, groups_per_rank

    def _select_refill_env_ranks(
        self,
        statuses_by_node: dict[int, dict],
        *,
        attempt: int,
        rollout_epoch: int | None = None,
    ) -> tuple[int, ...]:
        expected_ranks, ranks_per_node, groups_per_rank = self._refill_rank_geometry(
            rollout_epoch=rollout_epoch
        )
        num_nodes = int(self.cfg.cluster.num_nodes)
        if set(statuses_by_node) != set(range(num_nodes)):
            raise ValueError("refill EnvGroup shrink requires every node status")

        deficit_oversampling_factor = self.cfg.algorithm.get(
            "refill_deficit_oversampling_factor", None
        )
        if deficit_oversampling_factor is not None:
            factor = float(deficit_oversampling_factor)
            if not math.isfinite(factor) or factor < 1:
                raise ValueError(
                    "refill deficit oversampling factor must be finite and at least one"
                )
            if groups_per_rank != 1:
                raise ValueError(
                    "fixed deficit oversampling requires one candidate group per rank"
                )

            rank_offset = (attempt - 2) % ranks_per_node
            active_ranks = []
            for node_rank in range(num_nodes):
                status = statuses_by_node[node_rank]
                if bool(status["node_complete"]):
                    continue
                deficit = int(status["target_groups"]) - int(status["retained_groups"])
                if deficit <= 0:
                    raise ValueError(
                        f"refill node {node_rank} has an invalid group deficit"
                    )
                candidate_groups = min(ranks_per_node, math.ceil(factor * deficit))
                node_first_rank = node_rank * ranks_per_node
                active_ranks.extend(
                    node_first_rank + ((rank_offset + offset) % ranks_per_node)
                    for offset in range(candidate_groups)
                )
            active_ranks = tuple(sorted(active_ranks))
            if (
                not active_ranks
                or len(set(active_ranks)) != len(active_ranks)
                or active_ranks[0] < 0
                or active_ranks[-1] >= expected_ranks
            ):
                raise RuntimeError(
                    "fixed deficit oversampling produced invalid active ranks"
                )
            return active_ranks

        candidate_cap = int(
            self.cfg.algorithm.get(
                "refill_max_candidate_groups_after_first_attempt", 24
            )
        )
        acceptance_confidence_z = float(
            self.cfg.algorithm.get("refill_acceptance_confidence_z", 0.0)
        )
        if not math.isfinite(acceptance_confidence_z) or acceptance_confidence_z < 0:
            raise ValueError(
                "refill acceptance confidence z must be finite and nonnegative"
            )
        max_active_ranks = candidate_cap // groups_per_rank
        incomplete_nodes = [
            node_rank
            for node_rank, status in statuses_by_node.items()
            if not bool(status["node_complete"])
        ]
        if not incomplete_nodes:
            return ()
        if max_active_ranks < len(incomplete_nodes):
            raise ValueError(
                "refill candidate cap cannot activate one EnvGroup per incomplete node"
            )

        deficits = {}
        minimum_ranks = {}
        desired_ranks = {}
        for node_rank in incomplete_nodes:
            status = statuses_by_node[node_rank]
            deficit = int(status["target_groups"]) - int(status["retained_groups"])
            candidate = int(status["candidate_groups"])
            eligible = int(status["eligible_groups"])
            if deficit <= 0 or candidate <= 0 or eligible < 0 or eligible > candidate:
                raise ValueError(
                    f"refill node {node_rank} has invalid deficit statistics"
                )
            deficits[node_rank] = deficit
            minimum_ranks[node_rank] = min(
                ranks_per_node,
                math.ceil(deficit / groups_per_rank),
            )
            if eligible == 0:
                desired = ranks_per_node
            else:
                acceptance_rate = eligible / candidate
                if acceptance_confidence_z > 0:
                    z_squared = acceptance_confidence_z**2
                    denominator = 1 + z_squared / candidate
                    center = acceptance_rate + z_squared / (2 * candidate)
                    margin = acceptance_confidence_z * math.sqrt(
                        acceptance_rate * (1 - acceptance_rate) / candidate
                        + z_squared / (4 * candidate**2)
                    )
                    acceptance_rate = (center - margin) / denominator
                required_candidates = (
                    ranks_per_node * groups_per_rank
                    if acceptance_rate <= 0
                    else math.ceil(deficit / acceptance_rate)
                )
                desired = math.ceil(required_candidates / groups_per_rank)
            desired_ranks[node_rank] = min(ranks_per_node, max(1, desired))

        allocations = dict.fromkeys(incomplete_nodes, 1)
        minimum_target = min(max_active_ranks, sum(minimum_ranks.values()))
        while sum(allocations.values()) < minimum_target:
            candidates = [
                node_rank
                for node_rank in incomplete_nodes
                if allocations[node_rank] < minimum_ranks[node_rank]
            ]
            if not candidates:
                break
            node_rank = max(
                candidates,
                key=lambda rank: (
                    minimum_ranks[rank] - allocations[rank],
                    deficits[rank],
                    -rank,
                ),
            )
            allocations[node_rank] += 1

        target_active_ranks = min(max_active_ranks, sum(desired_ranks.values()))
        while sum(allocations.values()) < target_active_ranks:
            candidates = [
                node_rank
                for node_rank in incomplete_nodes
                if allocations[node_rank] < desired_ranks[node_rank]
            ]
            if not candidates:
                break
            node_rank = max(
                candidates,
                key=lambda rank: (
                    desired_ranks[rank] - allocations[rank],
                    deficits[rank],
                    -rank,
                ),
            )
            allocations[node_rank] += 1

        active_ranks = []
        rank_offset = (attempt - 2) % ranks_per_node
        for node_rank in sorted(incomplete_nodes):
            node_first_rank = node_rank * ranks_per_node
            active_ranks.extend(
                node_first_rank + ((rank_offset + offset) % ranks_per_node)
                for offset in range(allocations[node_rank])
            )
        active_ranks = tuple(sorted(active_ranks))
        if (
            not active_ranks
            or len(set(active_ranks)) != len(active_ranks)
            or active_ranks[0] < 0
            or active_ranks[-1] >= expected_ranks
            or len(active_ranks) * groups_per_rank > candidate_cap
        ):
            raise RuntimeError("refill EnvGroup shrink produced invalid active ranks")
        return active_ranks

    @staticmethod
    def _initial_refill_task_affinity(
        *,
        expected_ranks: int,
        task_ids: tuple[int, ...],
        global_step: int,
    ) -> dict[int, int]:
        if expected_ranks <= 0 or not task_ids or global_step < 0:
            raise ValueError(
                "refill task affinity requires ranks, tasks, and a valid step"
            )
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("refill task affinity requires unique tasks")

        stable_ranks = (expected_ranks // len(task_ids)) * len(task_ids)
        assignments = {
            rank: task_ids[rank % len(task_ids)] for rank in range(stable_ranks)
        }
        surplus_ranks = expected_ranks - stable_ranks
        surplus_offset = (global_step * surplus_ranks) % len(task_ids)
        for offset, rank in enumerate(range(stable_ranks, expected_ranks)):
            assignments[rank] = task_ids[(surplus_offset + offset) % len(task_ids)]
        return assignments

    def _refill_task_affinity_assignments(
        self,
        *,
        active_ranks: tuple[int, ...],
        attempt: int,
        configured_task_ids: tuple[int, ...],
        priority_task_ids: tuple[int, ...],
    ) -> dict[int, int]:
        expected_ranks, _, _ = self._refill_rank_geometry()
        if (
            not active_ranks
            or len(set(active_ranks)) != len(active_ranks)
            or min(active_ranks) < 0
            or max(active_ranks) >= expected_ranks
        ):
            raise ValueError("refill task affinity received invalid active ranks")
        if any(task_id not in configured_task_ids for task_id in priority_task_ids):
            raise ValueError(
                "refill task affinity received an unconfigured priority task"
            )

        if attempt == 1:
            if active_ranks != tuple(range(expected_ranks)):
                raise ValueError("initial refill task affinity requires every rank")
            affinity = self._initial_refill_task_affinity(
                expected_ranks=expected_ranks,
                task_ids=configured_task_ids,
                global_step=int(self.global_step),
            )
            self._refill_task_affinity_by_rank = affinity
            return dict(affinity)

        affinity = getattr(self, "_refill_task_affinity_by_rank", None)
        if not isinstance(affinity, dict) or set(affinity) != set(
            range(expected_ranks)
        ):
            raise RuntimeError(
                "refill task affinity was not initialized on attempt one"
            )
        if not priority_task_ids:
            return {rank: affinity[rank] for rank in active_ranks}

        target_tasks = [
            priority_task_ids[index % len(priority_task_ids)]
            for index in range(len(active_ranks))
        ]
        remaining_ranks = set(active_ranks)
        assignments = {}
        for task_id in target_tasks:
            matching_ranks = sorted(
                rank for rank in remaining_ranks if affinity[rank] == task_id
            )
            rank = matching_ranks[0] if matching_ranks else min(remaining_ranks)
            assignments[rank] = task_id
            remaining_ranks.remove(rank)
        affinity.update(assignments)
        return assignments

    @staticmethod
    def _pad_rank_results(
        results: list[dict | None],
        *,
        active_ranks: tuple[int, ...],
        expected_ranks: int,
    ) -> list[dict | None]:
        if len(results) != len(active_ranks):
            raise RuntimeError(
                "selective refill environment result count does not match active ranks"
            )
        padded = [None] * expected_ranks
        for rank, result in zip(active_ranks, results):
            padded[rank] = result
        return padded

    @staticmethod
    def _empty_group_partition(group_size: int) -> dict[str, Any]:
        return {
            "candidate_groups": 0,
            "eligible_groups": 0,
            "rejected_low_groups": 0,
            "rejected_high_groups": 0,
            "retained_groups": 0,
            "overflow_groups": 0,
            "groups_all_zero": 0,
            "groups_all_positive": 0,
            "groups_mixed": 0,
            "candidate_trajectories": 0,
            "retained_trajectories": 0,
            "group_success_histogram": {str(k): 0 for k in range(group_size + 1)},
        }

    @classmethod
    def _merge_group_partition(
        cls,
        target: dict[str, Any],
        source: dict[str, Any],
        *,
        group_size: int,
        context: str,
    ) -> None:
        count_fields = tuple(
            key
            for key in cls._empty_group_partition(group_size)
            if key != "group_success_histogram"
        )
        missing = [key for key in count_fields if key not in source]
        if missing:
            raise RuntimeError(
                f"group diagnostic partition is incomplete for {context}: {missing}"
            )
        histogram = source.get("group_success_histogram")
        expected_histogram_keys = {str(k) for k in range(group_size + 1)}
        if not isinstance(histogram, dict) or set(histogram) != expected_histogram_keys:
            raise RuntimeError(f"group diagnostic histogram is malformed for {context}")
        for field in count_fields:
            target[field] += int(source[field])
        for key in expected_histogram_keys:
            target["group_success_histogram"][key] += int(histogram[key])

    @staticmethod
    def _validate_group_partition(
        partition: dict[str, Any], *, group_size: int, context: str
    ) -> None:
        candidate = int(partition["candidate_groups"])
        eligible = int(partition["eligible_groups"])
        rejected_low = int(partition["rejected_low_groups"])
        rejected_high = int(partition["rejected_high_groups"])
        retained = int(partition["retained_groups"])
        overflow = int(partition["overflow_groups"])
        histogram = partition["group_success_histogram"]
        histogram_total = sum(int(value) for value in histogram.values())
        mixed = sum(int(histogram[str(k)]) for k in range(1, group_size))
        if (
            candidate != eligible + rejected_low + rejected_high
            or eligible != retained + overflow
            or histogram_total != candidate
            or int(histogram["0"]) != int(partition["groups_all_zero"])
            or int(histogram[str(group_size)]) != int(partition["groups_all_positive"])
            or mixed != int(partition["groups_mixed"])
            or int(partition["candidate_trajectories"]) != candidate * group_size
            or int(partition["retained_trajectories"]) != retained * group_size
        ):
            raise RuntimeError(
                f"group diagnostic partition is inconsistent for {context}"
            )

    def _aggregate_group_diagnostics(
        self, statuses_by_node: dict[int, dict], *, attempts: int
    ) -> dict[str, Any]:
        config = self.cfg.runner.group_diagnostic
        group_size = int(self.cfg.algorithm.group_size)
        global_trajectories = get_retained_trajectory_batch_size(self.cfg)
        num_nodes = int(self.cfg.cluster.num_nodes)
        expected_actor_ranks = int(config.expected_actor_ranks)
        if (
            global_trajectories % group_size
            or global_trajectories % num_nodes
            or global_trajectories % expected_actor_ranks
            or expected_actor_ranks % num_nodes
        ):
            raise RuntimeError("group diagnostic geometry is not evenly divisible")
        expected_global_groups = global_trajectories // group_size
        expected_node_groups = expected_global_groups // num_nodes
        expected_rank_trajectories = global_trajectories // expected_actor_ranks
        expected_rank_groups = expected_rank_trajectories // group_size
        expected_ranks_per_node = expected_actor_ranks // num_nodes
        if set(statuses_by_node) != set(range(num_nodes)):
            raise RuntimeError("group diagnostic does not cover every node")

        global_partition = self._empty_group_partition(group_size)
        global_tasks: dict[str, dict[str, Any]] = {}
        global_attempts: dict[str, dict[str, Any]] = {}
        configured_priority_ids = tuple(
            self.cfg.algorithm.get("refill_priority_task_ids", [])
        )
        rank_summaries: dict[str, dict[str, Any]] = {}
        retained_sources: set[tuple[int, ...]] = set()
        nodes: dict[str, dict[str, Any]] = {}

        for node_rank in range(num_nodes):
            status = statuses_by_node[node_rank]
            node_partition = {
                field: status.get(field)
                for field in self._empty_group_partition(group_size)
                if field
                not in {
                    "candidate_trajectories",
                    "retained_trajectories",
                }
            }
            node_partition["candidate_trajectories"] = (
                int(status["candidate_groups"]) * group_size
            )
            node_partition["retained_trajectories"] = (
                int(status["retained_groups"]) * group_size
            )
            self._validate_group_partition(
                node_partition,
                group_size=group_size,
                context=f"node {node_rank}",
            )
            if (
                int(status["target_groups"]) != expected_node_groups
                or int(status["retained_groups"]) != expected_node_groups
                or not bool(status["node_complete"])
            ):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} has the wrong geometry"
                )
            expected_candidate_trajectories = (
                int(status["candidate_groups"]) * group_size
            )
            if int(status.get("unique_candidate_trajectories", -1)) != (
                expected_candidate_trajectories
            ):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} candidate sources are not unique"
                )

            source_ids = status.get("retained_source_ids")
            if not isinstance(source_ids, list):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} is missing retained sources"
                )
            if any(
                not isinstance(source, (list, tuple)) or len(source) != 6
                for source in source_ids
            ):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} has malformed source IDs"
                )
            node_sources = [
                tuple(int(value) for value in source) for source in source_ids
            ]
            expected_node_trajectories = expected_node_groups * group_size
            if (
                len(node_sources) != expected_node_trajectories
                or len(set(node_sources)) != expected_node_trajectories
                or int(status.get("unique_retained_trajectories", -1))
                != expected_node_trajectories
            ):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} retained sources are not unique"
                )
            duplicate = retained_sources.intersection(node_sources)
            if duplicate:
                raise RuntimeError(
                    f"duplicate trajectory source across nodes: {min(duplicate)}"
                )
            retained_sources.update(node_sources)

            node_rank_summaries = status.get("rank_summaries")
            expected_node_ranks = {
                str(node_rank * expected_ranks_per_node + offset)
                for offset in range(expected_ranks_per_node)
            }
            if (
                not isinstance(node_rank_summaries, dict)
                or set(node_rank_summaries) != expected_node_ranks
            ):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} rank summaries are incomplete"
                )
            sharded_sources: set[tuple[int, ...]] = set()
            for rank in sorted(expected_node_ranks, key=int):
                summary = node_rank_summaries[rank]
                rank_sources = {
                    tuple(int(value) for value in source)
                    for source in summary.get("source_ids", [])
                }
                if (
                    int(summary.get("groups", -1)) != expected_rank_groups
                    or int(summary.get("trajectories", -1))
                    != expected_rank_trajectories
                    or int(summary.get("unique_trajectories", -1))
                    != expected_rank_trajectories
                    or len(rank_sources) != expected_rank_trajectories
                    or sharded_sources.intersection(rank_sources)
                ):
                    raise RuntimeError(
                        f"group diagnostic actor rank {rank} has invalid data"
                    )
                sharded_sources.update(rank_sources)
                rank_summaries[rank] = summary
            if sharded_sources != set(node_sources):
                raise RuntimeError(
                    f"group diagnostic node {node_rank} shards changed retained sources"
                )

            task_total = self._empty_group_partition(group_size)
            task_histogram = status.get("task_histogram")
            if not isinstance(task_histogram, dict) or not task_histogram:
                raise RuntimeError(
                    f"group diagnostic node {node_rank} task histogram is missing"
                )
            for task_id, partition in task_histogram.items():
                self._validate_group_partition(
                    partition,
                    group_size=group_size,
                    context=f"node {node_rank} task {task_id}",
                )
                self._merge_group_partition(
                    task_total,
                    partition,
                    group_size=group_size,
                    context=f"node {node_rank} task {task_id}",
                )
                target = global_tasks.setdefault(
                    str(task_id), self._empty_group_partition(group_size)
                )
                self._merge_group_partition(
                    target,
                    partition,
                    group_size=group_size,
                    context=f"global task {task_id}",
                )
            if task_total != node_partition:
                raise RuntimeError(
                    f"group diagnostic task partitions do not sum for node {node_rank}"
                )

            attempt_total = self._empty_group_partition(group_size)
            attempt_histogram = status.get("attempt_histogram")
            if not isinstance(attempt_histogram, dict) or not attempt_histogram:
                raise RuntimeError(
                    f"group diagnostic node {node_rank} attempt histogram is missing"
                )
            for attempt_id, partition in attempt_histogram.items():
                self._validate_group_partition(
                    partition,
                    group_size=group_size,
                    context=f"node {node_rank} attempt {attempt_id}",
                )
                self._merge_group_partition(
                    attempt_total,
                    partition,
                    group_size=group_size,
                    context=f"node {node_rank} attempt {attempt_id}",
                )
                priority_task_ids = partition.get("priority_task_ids")
                if not isinstance(priority_task_ids, list) or any(
                    type(task_id) is not int or task_id < 0
                    for task_id in priority_task_ids
                ):
                    raise RuntimeError(
                        "group diagnostic priority task IDs are malformed for "
                        f"node {node_rank} attempt {attempt_id}"
                    )
                if len(set(priority_task_ids)) != len(priority_task_ids):
                    raise RuntimeError(
                        "group diagnostic priority task IDs are duplicated for "
                        f"node {node_rank} attempt {attempt_id}"
                    )
                if configured_priority_ids:
                    requested = set(priority_task_ids)
                    if not requested.issubset(configured_priority_ids):
                        raise RuntimeError(
                            "group diagnostic priority task IDs do not match "
                            f"the configured task set for attempt {attempt_id}"
                        )
                target = global_attempts.setdefault(
                    str(attempt_id),
                    {
                        **self._empty_group_partition(group_size),
                        "task_histogram": {},
                        "priority_task_ids": list(priority_task_ids),
                    },
                )
                if target["priority_task_ids"] != priority_task_ids:
                    raise RuntimeError(
                        "group diagnostic priority task IDs disagree for "
                        f"attempt {attempt_id}"
                    )
                self._merge_group_partition(
                    target,
                    partition,
                    group_size=group_size,
                    context=f"global attempt {attempt_id}",
                )
                attempt_tasks = partition.get("task_histogram")
                if not isinstance(attempt_tasks, dict) or not attempt_tasks:
                    raise RuntimeError(
                        "group diagnostic attempt task histogram is missing for "
                        f"node {node_rank} attempt {attempt_id}"
                    )
                attempt_task_total = self._empty_group_partition(group_size)
                for task_id, task_partition in attempt_tasks.items():
                    self._validate_group_partition(
                        task_partition,
                        group_size=group_size,
                        context=(
                            f"node {node_rank} attempt {attempt_id} task {task_id}"
                        ),
                    )
                    self._merge_group_partition(
                        attempt_task_total,
                        task_partition,
                        group_size=group_size,
                        context=(
                            f"node {node_rank} attempt {attempt_id} task {task_id}"
                        ),
                    )
                    attempt_task_target = target["task_histogram"].setdefault(
                        str(task_id), self._empty_group_partition(group_size)
                    )
                    self._merge_group_partition(
                        attempt_task_target,
                        task_partition,
                        group_size=group_size,
                        context=f"global attempt {attempt_id} task {task_id}",
                    )
                if any(
                    attempt_task_total[key] != partition[key]
                    for key in self._empty_group_partition(group_size)
                ):
                    raise RuntimeError(
                        "group diagnostic attempt task partitions do not sum for "
                        f"node {node_rank} attempt {attempt_id}"
                    )
            if attempt_total != node_partition:
                raise RuntimeError(
                    f"group diagnostic attempt partitions do not sum for node {node_rank}"
                )

            self._merge_group_partition(
                global_partition,
                node_partition,
                group_size=group_size,
                context=f"node {node_rank}",
            )
            nodes[str(node_rank)] = status

        if (
            int(global_partition["retained_groups"]) != expected_global_groups
            or len(retained_sources) != global_trajectories
            or len(rank_summaries) != expected_actor_ranks
        ):
            raise RuntimeError("group diagnostic global geometry is incomplete")
        policy_versions = {source[0] for source in retained_sources}
        if len(policy_versions) != 1:
            raise RuntimeError(
                "group diagnostic refill crosses policy versions: "
                f"{sorted(policy_versions)}"
            )
        source_policy_version = next(iter(policy_versions))
        if source_policy_version != int(self.global_step):
            raise RuntimeError(
                "group diagnostic source policy version does not match "
                f"global step: source={source_policy_version}, "
                f"global_step={int(self.global_step)}"
            )
        global_partition["source_policy_version"] = source_policy_version
        global_partition["unique_retained_trajectories"] = len(retained_sources)
        global_partition["refill_attempts"] = int(attempts)
        for partition in global_tasks.values():
            candidate = int(partition["candidate_groups"])
            partition["retention_rate"] = (
                int(partition["retained_groups"]) / candidate if candidate else 0.0
            )
        for attempt_partition in global_attempts.values():
            for partition in attempt_partition["task_histogram"].values():
                candidate = int(partition["candidate_groups"])
                partition["retention_rate"] = (
                    int(partition["retained_groups"]) / candidate if candidate else 0.0
                )
        return {
            "schema_version": 1,
            "accepted": True,
            "global_step": int(self.global_step),
            "group_size": group_size,
            "global": global_partition,
            "nodes": nodes,
            "task_histogram": global_tasks,
            "attempt_histogram": global_attempts,
            "rank_summaries": rank_summaries,
        }

    def _write_group_diagnostic_artifact(self, payload: dict) -> Path:
        config = self.cfg.runner.group_diagnostic
        destination = Path(str(config.artifact_root)) / (
            f"group_diagnostic_step_{int(self.global_step):08d}.json"
        )
        self._write_json_no_clobber(destination, payload)
        return destination

    def _run_group_diagnostic_gate(
        self,
        statuses_by_node: dict[int, dict],
        *,
        attempts: int,
        env_groups_per_attempt: tuple[int, ...] = (),
        candidate_capacity_per_attempt: tuple[int, ...] = (),
    ) -> None:
        try:
            payload = self._aggregate_group_diagnostics(
                statuses_by_node, attempts=attempts
            )
            if env_groups_per_attempt:
                if len(env_groups_per_attempt) != attempts:
                    raise RuntimeError(
                        "group diagnostic EnvGroup attempt count is inconsistent"
                    )
                payload["env_groups_per_attempt"] = list(env_groups_per_attempt)
            if candidate_capacity_per_attempt:
                if len(candidate_capacity_per_attempt) != attempts:
                    raise RuntimeError(
                        "group diagnostic candidate capacity count is inconsistent"
                    )
                payload["candidate_capacity_per_attempt"] = list(
                    candidate_capacity_per_attempt
                )
        except Exception as error:
            self._write_group_diagnostic_artifact(
                {
                    "schema_version": 1,
                    "accepted": False,
                    "global_step": int(self.global_step),
                    "refill_attempts": int(attempts),
                    "nodes": {
                        str(node_rank): status
                        for node_rank, status in statuses_by_node.items()
                    },
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            raise
        self._write_group_diagnostic_artifact(payload)

    def _route_refill_env_tasks(
        self,
        priority_task_ids: tuple[int, ...],
        *,
        attempt: int,
        active_ranks: tuple[int, ...] | None = None,
        task_ids_by_rank: dict[int, int] | None = None,
    ) -> None:
        expected_ranks = int(
            self.cfg.runner.group_diagnostic.get("expected_actor_ranks", 0)
        )
        if expected_ranks <= 0:
            raise RuntimeError("refill environment task routing requires actor ranks")
        routed_ranks = (
            tuple(range(expected_ranks))
            if active_ranks is None
            else tuple(active_ranks)
        )
        if (
            not routed_ranks
            or len(set(routed_ranks)) != len(routed_ranks)
            or min(routed_ranks) < 0
            or max(routed_ranks) >= expected_ranks
        ):
            raise RuntimeError("refill environment task routing ranks are invalid")
        if task_ids_by_rank is not None:
            if set(task_ids_by_rank) != set(routed_ranks) or any(
                type(task_id) is not int or task_id < 0
                for task_id in task_ids_by_rank.values()
            ):
                raise RuntimeError("refill environment task affinity route is invalid")
            ranks_by_route: dict[tuple[int, ...], list[int]] = defaultdict(list)
            for rank in routed_ranks:
                ranks_by_route[(task_ids_by_rank[rank],)].append(rank)
        else:
            ranks_by_route = {priority_task_ids: list(routed_ranks)}

        results = []
        for route, ranks in ranks_by_route.items():
            env_workers = (
                self.env
                if active_ranks is None and task_ids_by_rank is None
                else self.env.execute_on(*ranks)
            )
            routed_results = env_workers.set_refill_priority_task_ids(route).wait()
            if not isinstance(routed_results, list):
                raise RuntimeError(
                    "refill environment task routing returned invalid data"
                )
            results.extend(routed_results)
        if not isinstance(results, list) or not results:
            raise RuntimeError("refill environment task routing returned no workers")
        if len(results) != len(routed_ranks):
            raise RuntimeError(
                "refill environment task routing rank count mismatch: "
                f"expected {len(routed_ranks)}, observed {len(results)}"
            )
        by_rank = {}
        for result in results:
            if not isinstance(result, dict) or "rank" not in result:
                raise RuntimeError("refill environment returned an invalid route ack")
            rank = int(result["rank"])
            if rank in by_rank:
                raise RuntimeError("refill environment route ack duplicated a rank")
            expected_route = (
                (task_ids_by_rank[rank],)
                if task_ids_by_rank is not None and rank in task_ids_by_rank
                else priority_task_ids
            )
            if tuple(result.get("priority_task_ids", ())) != expected_route:
                raise RuntimeError(
                    f"refill environment rank {rank} applied the wrong task route"
                )
            if int(result.get("stage_count", 0)) <= 0:
                raise RuntimeError(
                    f"refill environment rank {rank} has no training stages"
                )
            by_rank[rank] = result
        if set(by_rank) != set(routed_ranks):
            raise RuntimeError("refill environment route acks have the wrong rank set")
        changed = sum(bool(result.get("changed")) for result in results)
        self.logger.info(
            "[filtered_rollout_refill_env] "
            f"step={self.global_step} attempt={attempt} "
            f"priority_task_ids={list(priority_task_ids)} "
            f"changed_workers={changed}/{len(routed_ranks)} "
            f"active_ranks={list(routed_ranks)} "
            f"task_ids_by_rank={task_ids_by_rank}"
        )

    def _queue_rollout_schedule(
        self, entries: tuple[InitStateQueueEntry, ...]
    ) -> dict[int, tuple[int, ...]]:
        if self._init_state_dataset_queue is None:
            raise RuntimeError("init-state queue is not enabled")
        rollout_epoch = int(self.cfg.env.train.rollout_epoch)
        states_per_batch = int(
            self.cfg.runner.init_state_dataset_queue.states_per_batch
        )
        if len(entries) != states_per_batch or len(entries) % rollout_epoch:
            raise ValueError("init-state queue returned the wrong batch geometry")
        states_per_task = self._init_state_dataset_queue.states_per_task
        actor_ranks = len(entries) // rollout_epoch
        return {
            rank: tuple(
                entry.global_reset_state_id(states_per_task)
                for entry in entries[rank * rollout_epoch : (rank + 1) * rollout_epoch]
            )
            for rank in range(actor_ranks)
        }

    def _queue_entry_schedule(
        self,
        entries: tuple[InitStateQueueEntry, ...],
        *,
        rollout_attempt_id: int,
    ) -> dict[int, tuple[dict[str, int], ...]]:
        rollout_epoch = int(self.cfg.env.train.rollout_epoch)
        queue_cfg = self.cfg.runner.init_state_dataset_queue
        states_per_batch = int(queue_cfg.states_per_batch)
        if len(entries) != states_per_batch or len(entries) % rollout_epoch:
            raise ValueError("init-state queue returned the wrong batch geometry")
        if type(rollout_attempt_id) is not int or rollout_attempt_id <= 0:
            raise ValueError("queue rollout attempt ID must be a positive integer")
        actor_ranks = len(entries) // rollout_epoch
        canonical_rng_rollout_epoch = queue_cfg.get(
            "policy_rng_canonical_rollout_epoch", None
        )
        rollouts_per_state = int(queue_cfg.rollouts_per_state)
        scheduled_entries = []
        for index, entry in enumerate(entries):
            scheduled_entry = {
                "task_id": entry.task_id,
                "init_state_id": entry.init_state_id,
                "shuffle_round": entry.shuffle_round,
            }
            if canonical_rng_rollout_epoch is not None:
                canonical_epoch = int(canonical_rng_rollout_epoch)
                canonical_worker = index // canonical_epoch
                scheduled_entry.update(
                    {
                        "policy_rng_trajectory_slot_base": (
                            canonical_worker * rollouts_per_state
                        ),
                        "policy_rng_episode_index": (
                            (rollout_attempt_id - 1) * canonical_epoch
                            + index % canonical_epoch
                        ),
                    }
                )
            scheduled_entries.append(scheduled_entry)
        return {
            rank: tuple(
                scheduled_entries[rank * rollout_epoch : (rank + 1) * rollout_epoch]
            )
            for rank in range(actor_ranks)
        }

    @staticmethod
    def _validate_queue_identity_results(
        env_results: list[dict | None],
        schedule: dict[int, tuple[int, ...]],
        *,
        rollouts_per_state: int,
        states_per_task: int,
    ) -> int:
        if len(env_results) != len(schedule):
            raise RuntimeError("queue identity results have the wrong rank count")
        verified_trajectories = 0
        for rank, result in enumerate(env_results):
            if not isinstance(result, dict):
                raise RuntimeError(
                    f"queue identity result is missing for environment rank {rank}"
                )
            expected_global_reset_state_ids = torch.as_tensor(
                schedule[rank], dtype=torch.long
            ).repeat_interleave(rollouts_per_state)
            expected_task_ids = torch.div(
                expected_global_reset_state_ids,
                states_per_task,
                rounding_mode="floor",
            )
            expected_reset_state_ids = torch.remainder(
                expected_global_reset_state_ids, states_per_task
            )
            verified = result.get("queue_identity_verified")
            actual_reset_state_ids = result.get("queue_identity_reset_state_id")
            actual_task_ids = result.get("queue_identity_task_id")
            if not all(
                isinstance(value, torch.Tensor)
                for value in (verified, actual_reset_state_ids, actual_task_ids)
            ):
                raise RuntimeError("queue identity result is incomplete")
            verified = verified.reshape(-1).bool()
            actual_reset_state_ids = actual_reset_state_ids.reshape(-1).long()
            actual_task_ids = actual_task_ids.reshape(-1).long()
            if (
                not torch.equal(verified.cpu(), torch.ones_like(verified).cpu())
                or not torch.equal(
                    actual_reset_state_ids.cpu(), expected_reset_state_ids
                )
                or not torch.equal(actual_task_ids.cpu(), expected_task_ids)
            ):
                raise RuntimeError(
                    f"queue identity result disagrees with rank {rank} schedule"
                )
            verified_trajectories += int(verified.numel())
        return verified_trajectories

    @staticmethod
    def _validate_queue_completion_entry(
        entry: InitStateQueueEntry, completion: dict
    ) -> None:
        if entry.init_state_id != int(
            completion["reset_state_id"]
        ) or entry.task_id != int(completion["task_id"]):
            raise RuntimeError(
                "queue completion state does not match actor metadata"
            )

    @classmethod
    def _queue_completion_cutoff(
        cls,
        entries: tuple[InitStateQueueEntry, ...],
        completion: dict,
        *,
        attempt_id: int,
        actor_ranks: int,
        rollout_epoch: int,
    ) -> int:
        source_id = completion.get("source_id")
        if not isinstance(source_id, list) or len(source_id) != 6:
            raise RuntimeError("queue completion source identity is malformed")
        _, source_attempt, env_rank, pipeline_stage, source_epoch, lane = (
            int(value) for value in source_id
        )
        contribution_rank = int(completion["source_rank"])
        if (
            source_attempt != attempt_id
            or pipeline_stage != 0
            or lane != 0
            or not 0 <= contribution_rank < actor_ranks
            or not 0 <= env_rank < actor_ranks
            or not 0 <= source_epoch < rollout_epoch
        ):
            raise RuntimeError(
                "queue completion source does not match its schedule"
            )
        cutoff = env_rank * rollout_epoch + source_epoch
        if not 0 <= cutoff < len(entries):
            raise RuntimeError("queue completion cutoff is outside its batch")
        cls._validate_queue_completion_entry(entries[cutoff], completion)
        return cutoff

    @staticmethod
    def _requeue_queue_completion_suffix(
        queue: SeededInitStateDatasetQueue,
        entries: tuple[InitStateQueueEntry, ...],
        cutoff: int,
    ) -> int:
        if not 0 <= cutoff < len(entries):
            raise ValueError("queue completion cutoff is outside its batch")
        queue.put_front(entries[cutoff + 1 :])
        return cutoff + 1

    def _validate_global_queue_refill_statuses(
        self, statuses: list[dict], *, expected_ranks: int
    ) -> dict:
        if len(statuses) != expected_ranks or not all(
            isinstance(status, dict) for status in statuses
        ):
            raise RuntimeError("queue refill returned an invalid actor rank set")
        canonical = statuses[0]
        if any(status != canonical for status in statuses[1:]):
            raise RuntimeError("queue refill actor ranks disagree on global status")
        required = {
            "candidate_groups",
            "eligible_groups",
            "rejected_low_groups",
            "rejected_high_groups",
            "retained_groups",
            "overflow_groups",
            "complete",
            "attempt",
            "target_groups",
            "node_complete",
            "group_success_histogram",
            "retained_source_ids",
        }
        if not required.issubset(canonical):
            raise RuntimeError("queue refill status is incomplete")
        candidate = int(canonical["candidate_groups"])
        eligible = int(canonical["eligible_groups"])
        retained = int(canonical["retained_groups"])
        overflow = int(canonical["overflow_groups"])
        rejected = int(canonical["rejected_low_groups"]) + int(
            canonical["rejected_high_groups"]
        )
        complete = bool(canonical["complete"])
        target = int(canonical["target_groups"])
        if (
            candidate != eligible + rejected
            or eligible != retained + overflow
            or retained > target
            or complete != bool(canonical["node_complete"])
            or complete != (retained == target)
        ):
            raise RuntimeError("queue refill status is inconsistent")
        source_ids = canonical["retained_source_ids"]
        if not isinstance(source_ids, list) or any(
            not isinstance(source, (list, tuple))
            or len(source) != 6
            or any(type(value) is not int for value in source)
            for source in source_ids
        ):
            raise RuntimeError("queue refill retained source identities are malformed")
        expected_sources = retained * int(self.cfg.algorithm.group_size)
        if len(source_ids) != expected_sources:
            raise RuntimeError("queue refill retained source count is inconsistent")
        source_policy_versions = {source[0] for source in source_ids}
        if source_policy_versions and source_policy_versions != {int(self.global_step)}:
            raise RuntimeError(
                "queue refill retained source policy version does not match "
                f"global step: sources={sorted(source_policy_versions)}, "
                f"global_step={int(self.global_step)}"
            )
        return canonical

    @staticmethod
    def _trim_queue_env_result(
        result: dict | None,
        *,
        retained_states: int,
        states_per_rank: int,
        rollouts_per_state: int,
    ) -> dict | None:
        if result is None or retained_states == states_per_rank:
            return result
        if retained_states == 0:
            return None
        expected_trajectories = states_per_rank * rollouts_per_state
        retained_trajectories = retained_states * rollouts_per_state
        trimmed = {}
        for key, value in result.items():
            if (
                isinstance(value, torch.Tensor)
                and value.ndim > 0
                and value.shape[0] == expected_trajectories
            ):
                trimmed[key] = value[:retained_trajectories]
            else:
                trimmed[key] = value
        return trimmed

    def _queue_refill_metrics(
        self,
        status: dict,
        *,
        attempts: int,
        consumed_states: int,
        elapsed_seconds: float,
    ) -> dict[str, float]:
        if self._init_state_dataset_queue is None:
            raise RuntimeError("init-state queue is not enabled")
        metrics: dict[str, float] = {
            "collection_batches": float(attempts),
            "refill_time_seconds": elapsed_seconds,
            "consumed_states": float(consumed_states),
            "queue_remaining": float(self._init_state_dataset_queue.remaining),
            "queue_shuffle_round": float(self._init_state_dataset_queue.shuffle_round),
        }
        for field in (
            "candidate_groups",
            "eligible_groups",
            "rejected_low_groups",
            "rejected_high_groups",
            "retained_groups",
            "overflow_groups",
        ):
            metrics[field] = float(status[field])
        candidate = int(status["candidate_groups"])
        eligible = int(status["eligible_groups"])
        metrics["eligible_ratio"] = eligible / candidate if candidate else 0.0
        metrics["candidate_to_eligible_ratio"] = (
            candidate / eligible if eligible else float("inf")
        )
        for success_count, count in status["group_success_histogram"].items():
            metrics[f"group_success_k{success_count}"] = float(count)

        group_size = int(self.cfg.algorithm.group_size)
        for task_id, partition in status.get("task_histogram", {}).items():
            histogram = partition["group_success_histogram"]
            groups = sum(int(count) for count in histogram.values())
            successes = sum(int(k) * int(count) for k, count in histogram.items())
            metrics[f"task_{task_id}_success_rate"] = (
                successes / (groups * group_size) if groups else 0.0
            )
        return metrics

    def _write_smoke_offload_memory(
        self,
        rows_by_role: dict[str, list[dict[str, int]]],
        *,
        policy_cycle: int | None = None,
    ) -> dict[str, Any]:
        """Persist exact per-rank post-offload memory for one policy cycle."""
        if policy_cycle is None:
            policy_cycle = self.global_step
        artifact_cfg = self.cfg.runner.get("dreamdojo_smoke_artifacts", {})
        if not bool(artifact_cfg.get("enabled", False)):
            raise RuntimeError("offload memory evidence requires smoke artifacts")
        expected_roles = {"actor", "rollout", "wm"}
        if set(rows_by_role) != expected_roles:
            raise RuntimeError(
                "offload memory evidence requires actor, rollout, and WM rows"
            )

        rows = []
        for role in sorted(expected_roles):
            role_rows = rows_by_role[role]
            if len(role_rows) != 32:
                raise RuntimeError(
                    f"{role} offload memory evidence requires exactly 32 ranks"
                )
            seen_ranks = set()
            for row in role_rows:
                if not isinstance(row, dict) or set(row) != {
                    "rank",
                    "allocated_bytes",
                    "reserved_bytes",
                }:
                    raise RuntimeError(f"{role} offload memory row is malformed")
                rank = row["rank"]
                allocated = row["allocated_bytes"]
                reserved = row["reserved_bytes"]
                if (
                    isinstance(rank, bool)
                    or not isinstance(rank, int)
                    or not 0 <= rank < 32
                    or isinstance(allocated, bool)
                    or not isinstance(allocated, int)
                    or isinstance(reserved, bool)
                    or not isinstance(reserved, int)
                    or allocated < 0
                    or reserved < allocated
                ):
                    raise RuntimeError(
                        f"{role} offload rank {rank} memory values are invalid"
                    )
                if rank in seen_ranks:
                    raise RuntimeError(
                        f"{role} offload evidence has duplicate rank {rank}"
                    )
                seen_ranks.add(rank)
                rows.append(
                    {
                        "role": role,
                        "rank": rank,
                        "allocated_bytes": allocated,
                        "reserved_bytes": reserved,
                        "policy_cycle": policy_cycle,
                    }
                )
            if seen_ranks != set(range(32)):
                raise RuntimeError(f"{role} offload evidence rank coverage differs")

        payload = {
            "format": "dreamdojo_smoke_offload_memory",
            "format_version": 1,
            "policy_cycle": policy_cycle,
            "post_update_policy_version": policy_cycle + 1,
            "actor_rank_count": 32,
            "rows": sorted(rows, key=lambda row: (row["role"], row["rank"])),
        }
        output_root = Path(str(artifact_cfg.get("output_dir", "")))
        if not output_root.is_absolute() or output_root.is_symlink():
            raise RuntimeError(
                "smoke artifact output_dir must be an absolute real path"
            )
        cycle_dir = output_root / f"cycle_{policy_cycle:06d}"
        if cycle_dir.is_symlink() or not cycle_dir.is_dir():
            raise RuntimeError(
                "smoke trajectory cycle must exist before offload evidence is written"
            )
        output_path = cycle_dir / "offload_memory.json"
        encoded = (
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        ).encode()
        descriptor = os.open(output_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            remaining = memoryview(encoded)
            while remaining:
                written = os.write(descriptor, remaining)
                if written <= 0:
                    raise OSError("short write for smoke offload memory evidence")
                remaining = remaining[written:]
            os.fsync(descriptor)
        except BaseException:
            os.close(descriptor)
            output_path.unlink(missing_ok=True)
            raise
        os.close(descriptor)
        return payload

    def _record_pending_smoke_offload_memory(
        self, rows_by_role: dict[str, list[dict[str, int]]]
    ) -> None:
        if getattr(self, "_pending_smoke_offload_memory", None) is not None:
            raise RuntimeError("previous smoke offload memory cycle is still pending")
        self._pending_smoke_offload_memory = {
            "policy_cycle": self.global_step,
            "rows_by_role": rows_by_role,
        }

    def _finalize_pending_smoke_offload_memory(self) -> dict[str, Any] | None:
        pending = getattr(self, "_pending_smoke_offload_memory", None)
        if pending is None:
            return None
        policy_cycle = pending["policy_cycle"]
        if self.global_step != policy_cycle + 1:
            raise RuntimeError("actor offload evidence is not the next policy version")
        actor_rows = self.actor.get_offload_memory_evidence().wait()
        if not isinstance(actor_rows, list) or len(actor_rows) != 32:
            raise RuntimeError("actor offload evidence requires exactly 32 ranks")
        normalized_actor_rows = []
        for row in actor_rows:
            if not isinstance(row, dict) or set(row) != {
                "rank",
                "policy_version",
                "allocated_bytes",
                "reserved_bytes",
            }:
                raise RuntimeError("actor offload memory row is malformed")
            if row["policy_version"] != self.global_step:
                raise RuntimeError("actor offload row has the wrong policy version")
            normalized_actor_rows.append(
                {
                    "rank": row["rank"],
                    "allocated_bytes": row["allocated_bytes"],
                    "reserved_bytes": row["reserved_bytes"],
                }
            )
        rows_by_role = dict(pending["rows_by_role"])
        rows_by_role["actor"] = normalized_actor_rows
        payload = self._write_smoke_offload_memory(
            rows_by_role, policy_cycle=policy_cycle
        )
        self._pending_smoke_offload_memory = None
        return payload

    def _record_formal_smoke_evidence(
        self,
        actor_rows: list[dict[str, Any]],
        rows_by_role: dict[str, list[dict[str, int]]],
    ) -> None:
        source_version = self.global_step - 1
        actor_rows = sorted(actor_rows, key=lambda row: row["rank"])
        if {
            (row["source_policy_version"], row["policy_version"]) for row in actor_rows
        } != {(source_version, self.global_step)}:
            raise RuntimeError("formal smoke policy version differs")
        grad_norms = [float(row["policy_grad_norm"]) for row in actor_rows]
        updates = [int(row["optimizer_updates"]) for row in actor_rows]
        if not all(math.isfinite(value) and value > 0 for value in grad_norms):
            raise RuntimeError("formal smoke requires a finite nonzero policy gradient")
        if not all(value > 0 for value in updates):
            raise RuntimeError("formal smoke optimizer update did not occur")

        def fingerprint(field_name: str) -> str:
            values = "".join(f"{row['rank']}:{row[field_name]}\n" for row in actor_rows)
            return hashlib.sha256(values.encode("ascii")).hexdigest()

        before = fingerprint("parameter_fingerprint_before")
        after = fingerprint("parameter_fingerprint_after")
        if before == after:
            raise RuntimeError("formal smoke policy parameters did not change")
        if set(rows_by_role) != {"rollout", "wm"}:
            raise RuntimeError("formal smoke requires rollout and WM memory")
        if {
            row.get("policy_version") for row in rows_by_role["rollout"]
        } != {self.global_step}:
            raise RuntimeError("formal smoke rollout memory policy version differs")
        role_rows = {"actor": actor_rows, **rows_by_role}
        expected = list(
            range(
                int(
                    self.cfg.runner.dreamdojo_formal_smoke_evidence.expected_actor_ranks
                )
            )
        )
        if any(
            sorted(row["rank"] for row in rows) != expected
            for rows in role_rows.values()
        ):
            raise RuntimeError("formal smoke actor/rollout/WM rank coverage differs")
        memory_rows = [
            {
                "role": role,
                "rank": row["rank"],
                "allocated_bytes": int(row["allocated_bytes"]),
                "reserved_bytes": int(row["reserved_bytes"]),
            }
            for role, rows in role_rows.items()
            for row in rows
        ]
        memory_rows.sort(key=lambda row: (row["role"], row["rank"]))
        self._formal_smoke_evidence_steps.append(
            {
                "source_policy_version": source_version,
                "policy_version": self.global_step,
                "unique_policy_version_count": 1,
                "policy_grad_norm_min": min(grad_norms),
                "optimizer_updates_min": min(updates),
                "parameter_fingerprint_before": before,
                "parameter_fingerprint_after": after,
                "post_offload_memory_rows": memory_rows,
            }
        )
        if len(self._formal_smoke_evidence_steps) < 2:
            return
        first, second = self._formal_smoke_evidence_steps
        first_memory = {
            (row["role"], row["rank"]): row for row in first["post_offload_memory_rows"]
        }
        tolerance = int(
            self.cfg.runner.dreamdojo_formal_smoke_evidence.memory_growth_tolerance_bytes
        )
        memory_growth_rows = []
        for row in second["post_offload_memory_rows"]:
            baseline = first_memory[(row["role"], row["rank"])]
            for field in ("allocated_bytes", "reserved_bytes"):
                observed_bytes = row[field]
                baseline_bytes = baseline[field]
                if observed_bytes > baseline_bytes + tolerance:
                    memory_growth_rows.append(
                        {
                            "role": row["role"],
                            "rank": row["rank"],
                            "field": field,
                            "baseline_bytes": baseline_bytes,
                            "observed_bytes": observed_bytes,
                            "growth_bytes": observed_bytes - baseline_bytes,
                        }
                    )
        payload = {
            "format": "dreamdojo_formal_ppo_smoke_evidence",
            "cycles": self._formal_smoke_evidence_steps,
            "memory_growth_tolerance_bytes": tolerance,
            "memory_growth_rows": memory_growth_rows,
            "blocking_memory_growth_rows": [
                row for row in memory_growth_rows if row["field"] == "allocated_bytes"
            ],
        }
        payload["post_offload_memory_no_growth_beyond_tolerance"] = not payload[
            "blocking_memory_growth_rows"
        ]
        with Path(
            str(self.cfg.runner.dreamdojo_formal_smoke_evidence.output_path)
        ).open("x", encoding="utf-8") as output:
            json.dump(payload, output, sort_keys=True, separators=(",", ":"))
            output.write("\n")
        if payload["blocking_memory_growth_rows"]:
            first_growth = payload["blocking_memory_growth_rows"][0]
            raise RuntimeError(
                "formal smoke post-offload memory grew beyond tolerance: "
                f"role={first_growth['role']} rank={first_growth['rank']} "
                f"field={first_growth['field']} "
                f"growth_bytes={first_growth['growth_bytes']}"
            )

    def _write_task2_queue_collection_receipt(
        self,
        filename: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if not _is_task2_imagined_config(self.cfg):
            raise RuntimeError("Task2 queue receipt used by another environment")
        value = {
            "format": "task2_init_state_mixed_group_collection",
            "format_version": 1,
            "global_grpo_outer_step": int(self.global_step),
            **payload,
        }
        value["receipt_sha256"] = self._task2_contract_sha256(value)
        output = (
            Path(str(self.cfg.runner.logger.log_path))
            / "init_state_collection"
            / f"outer-{int(self.global_step):08d}"
            / filename
        )
        self._write_json_no_clobber(output, value)
        return {
            "path": str(output),
            "receipt_sha256": value["receipt_sha256"],
        }

    def _collect_init_state_queue_rollouts(self) -> _TrainingRolloutResult:
        queue = self._init_state_dataset_queue
        if queue is None:
            raise RuntimeError("init-state queue is not enabled")
        adv_type = str(self.cfg.algorithm.adv_type)
        grpo = adv_type == "grpo"
        rollout_epoch = int(self.cfg.env.train.rollout_epoch)
        states_per_batch = int(
            self.cfg.runner.init_state_dataset_queue.states_per_batch
        )
        rollouts_per_state = int(
            self.cfg.runner.init_state_dataset_queue.rollouts_per_state
        )
        actor_ranks = states_per_batch // rollout_epoch
        max_batches = int(
            self.cfg.runner.init_state_dataset_queue.get("max_collection_batches", 0)
        )
        if max_batches < 0:
            raise ValueError("queue max_collection_batches must be nonnegative")
        defer_offload = self.cfg.runner.get(
            "defer_rollout_env_offload_until_batch", False
        )
        if not isinstance(defer_offload, bool):
            raise TypeError("defer_rollout_env_offload_until_batch must be a boolean")
        if defer_offload and grpo:
            raise ValueError("deferred batch offload is only defined for one PPO batch")
        if defer_offload and (
            not bool(self.cfg.rollout.get("enable_offload", False))
            or not bool(self.cfg.env.train.get("enable_offload", False))
        ):
            raise ValueError(
                "deferred batch offload requires rollout and WM offload enabled"
            )

        start_time = time.monotonic()
        env_results: list[list[dict | None]] = []
        final_status: dict = {}
        attempt = 0
        identity_verified_trajectories = 0
        task2_formal = (
            _is_task2_imagined_config(self.cfg)
            and not bool(
                self.cfg.runner.get("task2_disposable_smoke", {}).get(
                    "enabled", False
                )
            )
        )
        batch_receipts: list[dict[str, Any]] = []
        while max_batches == 0 or attempt < max_batches:
            attempt += 1
            entries = (
                queue.take_unique(states_per_batch)
                if queue.dataset_size >= states_per_batch
                else queue.take(states_per_batch)
            )
            self._queue_rollout_attempt_serial += 1
            attempt_id = self._queue_rollout_attempt_serial
            schedule = self._queue_rollout_schedule(entries)
            entry_schedule = self._queue_entry_schedule(
                entries,
                rollout_attempt_id=attempt_id,
            )
            env_interact_kwargs = {
                "input_channel": self.env_channel,
                "rollout_channel": self.rollout_channel,
                "reward_channel": self.reward_channel,
                "actor_channel": self.actor_channel,
                "rollout_epoch": rollout_epoch,
                "rollout_reset_state_ids_by_rank": schedule,
                "rollout_queue_entries_by_rank": entry_schedule,
                "defer_offload": defer_offload,
            }
            if grpo:
                env_interact_kwargs["rollout_attempt_id"] = attempt_id
            env_handle: Handle = self.env.interact(**env_interact_kwargs)
            rollout_handle: Handle = self.rollout.generate(
                input_channel=self.rollout_channel,
                output_channel=self.env_channel,
                rollout_epoch=rollout_epoch,
                defer_offload=defer_offload,
            )
            reward_handle = None
            if self.reward is not None:
                reward_handle = self.reward.compute_rewards(
                    input_channel=self.reward_channel,
                    output_channel=self.env_channel,
                )

            actor_statuses = self.actor.recv_rollout_trajectories(
                input_channel=self.actor_channel,
                rollout_epoch=rollout_epoch,
            ).wait()
            rollout_handle.wait()
            if reward_handle is not None:
                reward_handle.wait()
            attempt_env_results = env_handle.wait()
            identity_verified_trajectories += self._validate_queue_identity_results(
                attempt_env_results,
                schedule,
                rollouts_per_state=rollouts_per_state,
                states_per_task=queue.states_per_task,
            )
            artifact_enabled = bool(
                self.cfg.runner.get("dreamdojo_smoke_artifacts", {}).get(
                    "enabled", False
                )
            )
            if reward_handle is not None and artifact_enabled:
                artifact_results = (
                    self.reward.execute_on(0).finalize_smoke_artifacts().wait()
                )
                if len(artifact_results) != 1 or len(artifact_results[0]) != 1:
                    raise RuntimeError(
                        "DreamDojo smoke artifact finalization returned "
                        "the wrong rank or cycle count"
                    )
                artifact_summary = artifact_results[0][0]
                expected_trajectories = int(
                    self.cfg.runner.dreamdojo_smoke_artifacts.get(
                        "expected_trajectories_per_cycle", 512
                    )
                )
                if artifact_summary != {
                    "cycle": self.global_step,
                    "trajectory_count": expected_trajectories,
                    "policy_version": self.global_step,
                }:
                    raise RuntimeError(
                        "DreamDojo smoke artifact summary does not match "
                        "the PPO policy cycle"
                    )

            offload_metrics: dict[str, float] = {}
            offload_rows_by_role: dict[str, list[dict[str, int]]] = {}
            if defer_offload:
                rollout_offload_handle = self.rollout.offload_after_rollout_batch()
                env_offload_handle = self.env.offload_after_rollout_batch()
                rollout_offload_rows = rollout_offload_handle.wait()
                env_offload_rows = env_offload_handle.wait()
                for label, rows in (
                    ("rollout", rollout_offload_rows),
                    ("wm", env_offload_rows),
                ):
                    if not isinstance(rows, list) or len(rows) != actor_ranks:
                        raise RuntimeError(
                            f"{label} batch offload rank count does not match"
                        )
                    ranks = []
                    for row in rows:
                        if not isinstance(row, dict) or set(row) != {
                            "rank",
                            "allocated_bytes",
                            "reserved_bytes",
                        }:
                            raise RuntimeError(
                                f"{label} batch offload memory row is malformed"
                            )
                        ranks.append(row["rank"])
                    if sorted(ranks) != list(range(actor_ranks)):
                        raise RuntimeError(
                            f"{label} batch offload rank identities do not match"
                        )
                    offload_rows_by_role[label] = rows
                    offload_metrics.update(
                        {
                            f"{label}_post_offload_allocated_bytes_max": float(
                                max(int(row["allocated_bytes"]) for row in rows)
                            ),
                            f"{label}_post_offload_reserved_bytes_max": float(
                                max(int(row["reserved_bytes"]) for row in rows)
                            ),
                        }
                    )
                if artifact_enabled and not bool(
                    self.cfg.runner.get("rollout_only", False)
                ):
                    self._record_pending_smoke_offload_memory(offload_rows_by_role)
            env_results.append(attempt_env_results)

            if not grpo:
                return _TrainingRolloutResult(
                    env_handle=env_handle,
                    rollout_handle=rollout_handle,
                    reward_handle=reward_handle,
                    env_results=env_results,
                    refill_metrics={
                        "collection_batches": 1.0,
                        "consumed_states": float(states_per_batch),
                        "queue_remaining": float(queue.remaining),
                        "queue_shuffle_round": float(queue.shuffle_round),
                        "identity_verified_states": float(states_per_batch),
                        "identity_verified_trajectories": float(
                            identity_verified_trajectories
                        ),
                        **offload_metrics,
                    },
                    refill_statuses={},
                    attempts=1,
                )

            task2_smoke_enabled = bool(
                self.cfg.runner.get("task2_disposable_smoke", {}).get(
                    "enabled", False
                )
            )
            if task2_smoke_enabled:
                if (
                    attempt != 1
                    or max_batches != 1
                    or states_per_batch != 8
                    or rollout_epoch != 1
                    or actor_ranks != 8
                    or any(status is not None for status in actor_statuses)
                ):
                    raise RuntimeError(
                        "Task2 disposable smoke attempted queue refill or wrong geometry"
                    )
                return _TrainingRolloutResult(
                    env_handle=env_handle,
                    rollout_handle=rollout_handle,
                    reward_handle=reward_handle,
                    env_results=env_results,
                    refill_metrics={
                        "candidate_groups": 8.0,
                        "collection_batches": 1.0,
                        "consumed_states": 8.0,
                        "identity_verified_states": 8.0,
                        "identity_verified_trajectories": float(
                            identity_verified_trajectories
                        ),
                        "queue_remaining": float(queue.remaining),
                        "queue_shuffle_round": float(queue.shuffle_round),
                        "retained_groups": 8.0,
                    },
                    refill_statuses={},
                    attempts=1,
                )

            final_status = self._validate_global_queue_refill_statuses(
                actor_statuses,
                expected_ranks=actor_ranks,
            )
            if int(final_status["attempt"]) != attempt:
                raise RuntimeError("queue actor and runner attempt counters disagree")
            batch_status = {
                "collection_batch": attempt,
                "rollout_attempt_id": attempt_id,
                "candidate_groups": int(final_status["candidate_groups"]),
                "eligible_groups": int(final_status["eligible_groups"]),
                "rejected_low_groups": int(final_status["rejected_low_groups"]),
                "rejected_high_groups": int(final_status["rejected_high_groups"]),
                "retained_groups": int(final_status["retained_groups"]),
                "overflow_groups": int(final_status["overflow_groups"]),
                "target_groups": int(final_status["target_groups"]),
                "complete": bool(final_status["complete"]),
                "group_success_histogram": final_status[
                    "group_success_histogram"
                ],
                "identity_verified_trajectories": identity_verified_trajectories,
                "queue_remaining": int(queue.remaining),
                "queue_shuffle_round": int(queue.shuffle_round),
            }
            self.logger.info(
                "GRPO init-state queue collection status: %s",
                json.dumps(
                    {
                        "event": "init_state_queue_collection_status",
                        "global_step": int(self.global_step),
                        **batch_status,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            )
            if task2_formal:
                receipt = self._write_task2_queue_collection_receipt(
                    f"BATCH_{attempt:02d}.json",
                    {
                        **batch_status,
                        "status": "complete" if final_status["complete"] else "retained_target_pending",
                    },
                )
                batch_receipts.append(
                    {"collection_batch": attempt, **receipt}
                )
            if not final_status["complete"]:
                continue

            completion = final_status.get("completion_group")
            if not isinstance(completion, dict):
                raise RuntimeError("queue completion status is missing its cutoff")
            cutoff = self._queue_completion_cutoff(
                entries,
                completion,
                attempt_id=attempt_id,
                actor_ranks=actor_ranks,
                rollout_epoch=rollout_epoch,
            )
            consumed_states = self._requeue_queue_completion_suffix(
                queue, entries, cutoff
            )
            final_env_results = []
            for rank, result in enumerate(attempt_env_results):
                rank_start = rank * rollout_epoch
                retained_states = max(
                    0,
                    min(rollout_epoch, consumed_states - rank_start),
                )
                final_env_results.append(
                    self._trim_queue_env_result(
                        result,
                        retained_states=retained_states,
                        states_per_rank=rollout_epoch,
                        rollouts_per_state=rollouts_per_state,
                    )
                )
            env_results[-1] = final_env_results
            total_consumed_states = (attempt - 1) * states_per_batch + consumed_states
            refill_metrics = self._queue_refill_metrics(
                final_status,
                attempts=attempt,
                consumed_states=total_consumed_states,
                elapsed_seconds=time.monotonic() - start_time,
            )
            refill_metrics["identity_verified_states"] = float(
                identity_verified_trajectories // rollouts_per_state
            )
            refill_metrics["identity_verified_trajectories"] = float(
                identity_verified_trajectories
            )
            if task2_formal:
                self._write_task2_queue_collection_receipt(
                    "FINAL_STATE.json",
                    {
                        "attempt_data_discarded": False,
                        "attempt_data_returned": True,
                        "batch_receipts": batch_receipts,
                        "collection_batches": attempt,
                        "consumed_states": total_consumed_states,
                        "final_status": final_status,
                        "max_collection_batches": max_batches,
                        "optimizer_update_allowed": True,
                        "optimizer_sub_step_before_collection": int(
                            self.global_step
                        )
                        * 3,
                        "queue_final_state": queue.state_dict(),
                        "status": "complete_64_mixed_groups",
                        "target_groups": 64,
                    },
                )
            return _TrainingRolloutResult(
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                reward_handle=reward_handle,
                env_results=env_results,
                refill_metrics=refill_metrics,
                refill_statuses={0: final_status},
                attempts=attempt,
            )

        if task2_formal:
            self._write_task2_queue_collection_receipt(
                "FINAL_STATE.json",
                {
                    "attempt_data_discarded": True,
                    "attempt_data_returned": False,
                    "batch_receipts": batch_receipts,
                    "collection_batches": attempt,
                    "final_status": final_status,
                    "max_collection_batches": max_batches,
                    "optimizer_update_allowed": False,
                    "optimizer_sub_step_before_collection": int(self.global_step)
                    * 3,
                    "queue_final_state": queue.state_dict(),
                    "status": "failed_closed_insufficient_mixed_groups",
                    "target_groups": 64,
                },
            )
        raise RuntimeError(
            "GRPO init-state queue did not collect 64 mixed groups after "
            f"{max_batches} batches: {final_status}"
        )

    def _collect_training_rollouts(self) -> _TrainingRolloutResult:
        if getattr(self, "_init_state_dataset_queue", None) is not None:
            return self._collect_init_state_queue_rollouts()
        refill_enabled = self._refill_rollouts_enabled()
        defer_offload = self.cfg.runner.get(
            "defer_rollout_env_offload_until_batch", False
        )
        if not isinstance(defer_offload, bool):
            raise TypeError("defer_rollout_env_offload_until_batch must be a boolean")
        if defer_offload and refill_enabled:
            raise ValueError(
                "deferred batch offload does not support filtered rollout refill"
            )
        if defer_offload and (
            not bool(self.cfg.rollout.get("enable_offload", False))
            or not bool(self.cfg.env.train.get("enable_offload", False))
        ):
            raise ValueError(
                "deferred batch offload requires rollout and WM offload enabled"
            )
        shrink_env_groups = bool(
            self.cfg.algorithm.get("refill_shrink_env_groups", False)
        )
        train_env_cfg = self.cfg.get("env", {}).get("train", {})
        configured_rollout_epoch = int(train_env_cfg.get("rollout_epoch", 1))
        refill_rollout_epoch = int(
            self.cfg.algorithm.get(
                "refill_rollout_epoch_after_first_attempt",
                configured_rollout_epoch,
            )
        )
        task_affinity = bool(self.cfg.algorithm.get("refill_task_affinity", False))
        if shrink_env_groups and not refill_enabled:
            raise ValueError("refill EnvGroup shrink requires filtered rollout refill")
        if shrink_env_groups and self.reward is not None:
            raise ValueError("refill EnvGroup shrink does not support a reward worker")
        if refill_rollout_epoch != configured_rollout_epoch and not shrink_env_groups:
            raise ValueError("dynamic refill rollout epoch requires EnvGroup shrink")
        if not 1 <= refill_rollout_epoch <= configured_rollout_epoch:
            raise ValueError(
                "refill rollout epoch must be between one and the configured epoch"
            )
        configured_priority_task_ids = self._configured_refill_priority_task_ids()
        scheduled_task_ids = self._configured_refill_task_schedule()
        if task_affinity and (
            not shrink_env_groups or not configured_priority_task_ids
        ):
            raise ValueError(
                "refill task affinity requires shrinking prioritized task refill"
            )
        if scheduled_task_ids:
            if not shrink_env_groups:
                raise ValueError("refill task schedule requires EnvGroup shrink")
            if task_affinity or configured_priority_task_ids:
                raise ValueError(
                    "refill task schedule is incompatible with adaptive task routing"
                )
            if self.cfg.algorithm.get("refill_balance_tasks", False):
                raise ValueError(
                    "refill task schedule is incompatible with balanced task refill"
                )
            if self.overlap_env_bootstrap:
                raise ValueError(
                    "refill task schedule is incompatible with bootstrap prefetch"
                )
            expected_ranks, _, _ = self._refill_rank_geometry()
            total_envs = int(train_env_cfg.get("total_num_envs", 0))
            group_size = int(self.cfg.algorithm.group_size)
            if total_envs != expected_ranks * group_size:
                raise ValueError(
                    "refill task schedule requires one candidate group per rank and epoch"
                )
        min_retained_groups = None
        if self.cfg.algorithm.get("refill_balance_tasks", False):
            global_target_groups = get_retained_trajectory_batch_size(self.cfg) // int(
                self.cfg.algorithm.group_size
            )
            min_retained_groups = global_target_groups // len(
                configured_priority_task_ids
            )
            if min_retained_groups <= 0:
                raise ValueError(
                    "balanced task refill requires at least one group per task"
                )
        priority_task_ids: tuple[int, ...] = ()
        max_attempts = (
            int(self.cfg.algorithm.get("max_refill_rollout_attempts", 8))
            if refill_enabled
            else 1
        )
        if max_attempts <= 0:
            raise ValueError("max_refill_rollout_attempts must be positive")

        env_results: list[list[dict | None]] = []
        env_groups_per_attempt: list[int] = []
        candidate_capacity_per_attempt: list[int] = []
        final_statuses: dict[int, dict] = {}
        if shrink_env_groups:
            expected_ranks, _, _ = self._refill_rank_geometry()
        else:
            expected_ranks = 0
        active_ranks: tuple[int, ...] | None = None
        candidate_task_index = int(self.global_step) % max(len(scheduled_task_ids), 1)
        for attempt in range(1, max_attempts + 1):
            attempt_rollout_epoch = (
                configured_rollout_epoch if attempt == 1 else refill_rollout_epoch
            )
            if shrink_env_groups:
                _, _, groups_per_rank = self._refill_rank_geometry(
                    rollout_epoch=attempt_rollout_epoch
                )
                active_ranks = (
                    tuple(range(expected_ranks))
                    if attempt == 1
                    else self._select_refill_env_ranks(
                        final_statuses,
                        attempt=attempt,
                        rollout_epoch=attempt_rollout_epoch,
                    )
                )
                if not active_ranks:
                    raise RuntimeError(
                        "refill EnvGroup shrink has no ranks before node completion"
                    )
                env_groups_per_attempt.append(len(active_ranks))
                candidate_capacity_per_attempt.append(
                    len(active_ranks) * groups_per_rank
                )
                self.logger.info(
                    "[filtered_rollout_refill_env_shrink] "
                    f"step={self.global_step} attempt={attempt}/{max_attempts} "
                    f"active_ranks={list(active_ranks)} "
                    f"env_groups={len(active_ranks)} "
                    f"rollout_epoch={attempt_rollout_epoch} "
                    f"candidate_capacity_groups={len(active_ranks) * groups_per_rank}"
                )
            rollout_task_ids_by_rank = None
            if scheduled_task_ids:
                assert active_ranks is not None
                rollout_task_ids_by_rank, candidate_task_index = (
                    self._round_robin_candidate_task_ids(
                        active_ranks=active_ranks,
                        rollout_epoch=attempt_rollout_epoch,
                        task_ids=scheduled_task_ids,
                        start_index=candidate_task_index,
                    )
                )
                self.logger.info(
                    "[filtered_rollout_refill_task_schedule] "
                    f"step={self.global_step} attempt={attempt}/{max_attempts} "
                    f"schedule=round_robin task_ids={list(scheduled_task_ids)} "
                    f"active_ranks={list(active_ranks)} "
                    f"task_ids_by_rank={rollout_task_ids_by_rank}"
                )
            if task_affinity:
                assert active_ranks is not None
                task_ids_by_rank = self._refill_task_affinity_assignments(
                    active_ranks=active_ranks,
                    attempt=attempt,
                    configured_task_ids=configured_priority_task_ids,
                    priority_task_ids=priority_task_ids,
                )
                self._route_refill_env_tasks(
                    priority_task_ids,
                    attempt=attempt,
                    active_ranks=active_ranks,
                    task_ids_by_rank=task_ids_by_rank,
                )
            elif configured_priority_task_ids:
                self._route_refill_env_tasks(
                    priority_task_ids,
                    attempt=attempt,
                    active_ranks=active_ranks,
                )
            env_workers = (
                self.env.execute_on(*active_ranks)
                if active_ranks is not None
                else self.env
            )
            rollout_workers = (
                self.rollout.execute_on(*active_ranks)
                if active_ranks is not None
                else self.rollout
            )
            env_interact_kwargs = {
                "input_channel": self.env_channel,
                "rollout_channel": self.rollout_channel,
                "reward_channel": self.reward_channel,
                "actor_channel": self.actor_channel,
                "defer_offload": defer_offload,
            }
            if shrink_env_groups:
                env_interact_kwargs["rollout_attempt_id"] = (
                    int(self.global_step) * max_attempts + attempt
                )
                env_interact_kwargs["rollout_epoch"] = attempt_rollout_epoch
            if rollout_task_ids_by_rank is not None:
                env_interact_kwargs["rollout_task_ids_by_rank"] = (
                    rollout_task_ids_by_rank
                )
            env_handle: Handle = env_workers.interact(
                **env_interact_kwargs,
            )
            rollout_generate_kwargs = {
                "input_channel": self.rollout_channel,
                "output_channel": self.env_channel,
                "defer_offload": defer_offload,
            }
            if shrink_env_groups:
                rollout_generate_kwargs["rollout_epoch"] = attempt_rollout_epoch
            rollout_handle: Handle = rollout_workers.generate(
                **rollout_generate_kwargs,
            )
            reward_handle = None
            if self.reward is not None:
                reward_handle = self.reward.compute_rewards(
                    input_channel=self.reward_channel,
                    output_channel=self.env_channel,
                )

            actor_recv_kwargs = {"input_channel": self.actor_channel}
            if refill_enabled:
                actor_recv_kwargs["priority_task_ids"] = priority_task_ids
            if shrink_env_groups:
                actor_recv_kwargs["active_env_ranks"] = active_ranks
                actor_recv_kwargs["rollout_epoch"] = attempt_rollout_epoch
            actor_statuses = self.actor.recv_rollout_trajectories(
                **actor_recv_kwargs
            ).wait()
            rollout_handle.wait()
            if reward_handle is not None:
                reward_handle.wait()
            attempt_env_results = env_handle.wait()
            offload_metrics: dict[str, float] = {}
            offload_rows_by_role: dict[str, list[dict[str, int]]] = {}
            if defer_offload:
                rollout_offload_rows = self.rollout.offload_after_rollout_batch().wait()
                env_offload_rows = self.env.offload_after_rollout_batch().wait()
                if (
                    not isinstance(rollout_offload_rows, list)
                    or not rollout_offload_rows
                ):
                    raise RuntimeError("rollout batch offload returned no rank rows")
                expected_ranks = len(rollout_offload_rows)
                for label, rows in (
                    ("rollout", rollout_offload_rows),
                    ("wm", env_offload_rows),
                ):
                    if not isinstance(rows, list) or len(rows) != expected_ranks:
                        raise RuntimeError(
                            f"{label} batch offload rank count does not match"
                        )
                    ranks = []
                    for row in rows:
                        if not isinstance(row, dict) or set(row) != {
                            "rank",
                            "allocated_bytes",
                            "reserved_bytes",
                        }:
                            raise RuntimeError(
                                f"{label} batch offload memory row is malformed"
                            )
                        ranks.append(row["rank"])
                    if sorted(ranks) != list(range(expected_ranks)):
                        raise RuntimeError(
                            f"{label} batch offload rank identities do not match"
                        )
                    offload_rows_by_role[label] = rows
                    offload_metrics.update(
                        {
                            f"{label}_post_offload_allocated_bytes_max": float(
                                max(int(row["allocated_bytes"]) for row in rows)
                            ),
                            f"{label}_post_offload_reserved_bytes_max": float(
                                max(int(row["reserved_bytes"]) for row in rows)
                            ),
                        }
                    )
            if shrink_env_groups:
                attempt_env_results = self._pad_rank_results(
                    attempt_env_results,
                    active_ranks=active_ranks,
                    expected_ranks=expected_ranks,
                )
            env_results.append(attempt_env_results)

            if not refill_enabled:
                return _TrainingRolloutResult(
                    env_handle=env_handle,
                    rollout_handle=rollout_handle,
                    reward_handle=reward_handle,
                    env_results=env_results,
                    refill_metrics=offload_metrics,
                    refill_statuses={},
                    attempts=attempt,
                    env_groups_per_attempt=tuple(env_groups_per_attempt),
                    candidate_capacity_per_attempt=tuple(
                        candidate_capacity_per_attempt
                    ),
                    offload_rows_by_role=offload_rows_by_role,
                )

            final_statuses = self._validate_refill_statuses(
                actor_statuses,
                attempt=attempt,
                priority_task_ids=priority_task_ids,
                enforce_priority=bool(configured_priority_task_ids),
            )
            complete = all(
                status["node_complete"] for status in final_statuses.values()
            )
            self.logger.info(
                "[filtered_rollout_refill] "
                f"step={self.global_step} attempt={attempt}/{max_attempts} "
                f"nodes={final_statuses}"
            )
            if complete:
                return _TrainingRolloutResult(
                    env_handle=env_handle,
                    rollout_handle=rollout_handle,
                    reward_handle=reward_handle,
                    env_results=env_results,
                    refill_metrics=self._refill_metrics(
                        final_statuses,
                        attempt,
                        env_groups_per_attempt=tuple(env_groups_per_attempt),
                        candidate_capacity_per_attempt=tuple(
                            candidate_capacity_per_attempt
                        ),
                    ),
                    refill_statuses=final_statuses,
                    attempts=attempt,
                    env_groups_per_attempt=tuple(env_groups_per_attempt),
                    candidate_capacity_per_attempt=tuple(
                        candidate_capacity_per_attempt
                    ),
                    offload_rows_by_role=offload_rows_by_role,
                )
            priority_task_ids = self._next_refill_priority_task_ids(
                final_statuses,
                configured_priority_task_ids,
                min_retained_groups=min_retained_groups,
            )

        raise RuntimeError(
            "filtered rollout refill did not fill every node "
            f"after {max_attempts} attempts: {final_statuses}"
        )

    @staticmethod
    def _task2_env_metric_vector(
        env_results_list: list[dict], key: str
    ) -> torch.Tensor:
        shards = []
        for result in env_results_list:
            if key not in result:
                raise RuntimeError(f"Task2 environment metric {key!r} is missing")
            shards.append(
                torch.as_tensor(result[key]).detach().cpu().reshape(-1).float()
            )
        if not shards:
            raise RuntimeError("Task2 environment returned no metric shards")
        return torch.cat(shards, dim=0)

    def _task2_fd10000_outer_step_metrics(
        self,
        env_results_list: list[dict],
        refill_metrics: dict[str, int] | None,
    ) -> dict[str, float]:
        scores = self._task2_env_metric_vector(
            env_results_list, "rm_episode_score"
        )
        binary = self._task2_env_metric_vector(env_results_list, "binary_trigger")
        rewards = self._task2_env_metric_vector(
            env_results_list, "imagined_reward"
        )
        reported_group_variance = self._task2_env_metric_vector(
            env_results_list, "group_reward_variance"
        )
        if scores.numel() == 0 or scores.numel() % 8:
            raise RuntimeError("Task2 generated trajectories are not complete groups of 8")
        for name, values in (("scores", scores), ("binary", binary), ("rewards", rewards)):
            if not torch.isfinite(values).all():
                raise RuntimeError(f"Task2 {name} contain non-finite values")
        if bool(((scores < 0) | (scores > 1)).any()):
            raise RuntimeError("Task2 RM episode scores are outside [0,1]")
        if not torch.equal(binary, binary.bool().float()):
            raise RuntimeError("Task2 binary triggers are not binary")
        if not torch.equal(rewards, binary.mul(5.0)):
            raise RuntimeError("Task2 training rewards are not terminal 5*binary")

        grouped_binary = binary.reshape(-1, 8)
        grouped_rewards = rewards.reshape(-1, 8)
        group_variance = grouped_rewards.var(dim=1, unbiased=False)
        expected_reported_variance = group_variance.repeat_interleave(8)
        if not torch.equal(reported_group_variance, expected_reported_variance):
            raise RuntimeError("Task2 reported group reward variance differs")
        group_positive_count = grouped_binary.sum(dim=1)
        all_positive = int(group_positive_count.eq(8).sum().item())
        all_negative = int(group_positive_count.eq(0).sum().item())
        zero_variance = int(group_variance.eq(0).sum().item())
        if zero_variance != all_positive + all_negative:
            raise RuntimeError("Task2 zero-variance group accounting differs")

        refill = refill_metrics or {}
        generated_groups = int(scores.numel() // 8)
        candidate_groups = int(refill.get("candidate_groups", generated_groups))
        retained_groups = int(refill.get("retained_groups", -1))
        smoke_enabled = bool(
            self.cfg.runner.get("task2_disposable_smoke", {}).get(
                "enabled", False
            )
        )
        expected_retained_trajectories = 64 if smoke_enabled else 512
        expected_retained_groups = expected_retained_trajectories // 8
        if candidate_groups != generated_groups:
            raise RuntimeError(
                "Task2 candidate-group count differs from environment trajectories"
            )
        if retained_groups != expected_retained_groups:
            raise RuntimeError(
                "Task2 retained batch must contain exactly "
                f"{expected_retained_groups} groups"
            )

        quantile_values = torch.quantile(
            scores.to(dtype=torch.float64),
            torch.tensor(
                [0.05, 0.25, 0.5, 0.75, 0.95], dtype=torch.float64
            ),
        ).tolist()
        action_abs_max = self._task2_env_metric_vector(
            env_results_list, "action_abs_max"
        )
        action_nonfinite = self._task2_env_metric_vector(
            env_results_list, "action_nonfinite_count"
        )
        if not torch.isfinite(action_abs_max).all() or action_nonfinite.sum().item() != 0:
            raise RuntimeError("Task2 Policy emitted non-finite actions")

        fd_seconds = self._task2_env_metric_vector(env_results_list, "fd_seconds")
        rm_seconds = self._task2_env_metric_vector(env_results_list, "rm_seconds")
        for name, values in (("FD durations", fd_seconds), ("RM durations", rm_seconds)):
            if not torch.isfinite(values).all() or bool((values < 0).any()):
                raise RuntimeError(f"Task2 {name} are invalid")
        grouped_fd_seconds = fd_seconds.reshape(-1, 8)
        grouped_rm_seconds = rm_seconds.reshape(-1, 8)
        if not torch.equal(
            grouped_fd_seconds, grouped_fd_seconds[:, :1].expand_as(grouped_fd_seconds)
        ) or not torch.equal(
            grouped_rm_seconds, grouped_rm_seconds[:, :1].expand_as(grouped_rm_seconds)
        ):
            raise RuntimeError("Task2 group runtime diagnostics differ across lanes")

        metrics = {
            "generated_trajectories": float(scores.numel()),
            "generated_groups": float(generated_groups),
            "retained_trajectories": float(expected_retained_trajectories),
            "retained_groups": float(expected_retained_groups),
            "rm_positive_count": float(binary.sum().item()),
            "rm_positive_rate": float(binary.mean().item()),
            "rm_score_min": float(scores.min().item()),
            "rm_score_mean": float(scores.mean().item()),
            "rm_score_median": float(quantile_values[2]),
            "rm_score_max": float(scores.max().item()),
            "rm_score_p05": float(quantile_values[0]),
            "rm_score_p25": float(quantile_values[1]),
            "rm_score_p75": float(quantile_values[3]),
            "rm_score_p95": float(quantile_values[4]),
            "all_positive_groups": float(all_positive),
            "all_negative_groups": float(all_negative),
            "zero_variance_groups": float(zero_variance),
            "mixed_groups": float(generated_groups - zero_variance),
            "group_reward_variance_mean": float(group_variance.mean().item()),
            "group_reward_variance_max": float(group_variance.max().item()),
            "action_abs_max": float(action_abs_max.max().item()),
            "action_nonfinite_count": float(action_nonfinite.sum().item()),
            "fd_rank_seconds_sum": float(grouped_fd_seconds[:, 0].sum().item()),
            "fd_group_seconds_mean": float(grouped_fd_seconds[:, 0].mean().item()),
            "rm_rank_seconds_sum": float(grouped_rm_seconds[:, 0].sum().item()),
            "rm_group_seconds_mean": float(grouped_rm_seconds[:, 0].mean().item()),
        }
        for key in (
            "action_abs_ge_0_999_rate",
            "action_abs_gt_1_rate",
            "action_abs_gt_3_rate",
        ):
            values = self._task2_env_metric_vector(env_results_list, key)
            if not torch.isfinite(values).all():
                raise RuntimeError(f"Task2 action diagnostic {key} is non-finite")
            metrics[key] = float(values.mean().item())
        return metrics

    @staticmethod
    def _task2_numeric_metrics(metrics: dict[str, Any]) -> dict[str, float]:
        result = {}
        for key, value in metrics.items():
            if isinstance(value, torch.Tensor):
                if value.numel() != 1:
                    continue
                value = value.detach().cpu().item()
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number):
                raise RuntimeError(f"Task2 metric {key!r} is non-finite")
            result[str(key)] = number
        return dict(sorted(result.items()))

    def _write_task2_fd10000_outer_step_receipt(
        self,
        *,
        environment_metrics: dict[str, float],
        rollout_metrics: dict[str, Any],
        training_metrics: dict[str, Any],
        time_metrics: dict[str, Any],
        refill_metrics: dict[str, Any] | None,
    ) -> None:
        contract_cfg = self.cfg.runner.get(
            "task2_fd10000_imagined_checkpoint_contract", {}
        )
        smoke_cfg = self.cfg.runner.get("task2_disposable_smoke", {})
        if not bool(contract_cfg.get("enabled", False)) and not bool(
            smoke_cfg.get("enabled", False)
        ):
            return
        if not 1 <= int(self.global_step) <= 200:
            raise RuntimeError("Task2 outer-step receipt step is outside 1..200")
        _, frozen_runtime = self._collect_task2_fd10000_frozen_reports(contract_cfg)
        rollout_numeric = self._task2_numeric_metrics(rollout_metrics)
        training_numeric = self._task2_numeric_metrics(training_metrics)
        time_numeric = self._task2_numeric_metrics(time_metrics)
        refill_numeric = self._task2_numeric_metrics(refill_metrics or {})

        advantage_std = rollout_numeric.get(
            "rollout/advantage/raw_local_std",
            rollout_numeric.get("rollout/advantages_std", 0.0),
        )
        audit = {
            "advantage_mean": rollout_numeric.get(
                "rollout/advantage/raw_local_mean",
                rollout_numeric.get("rollout/advantages_mean"),
            ),
            "advantage_variance": advantage_std * advantage_std,
            "approx_kl": training_numeric.get("train/actor/approx_kl"),
            "clip_fraction": training_numeric.get("train/actor/clip_fraction"),
            "entropy_mean": training_numeric.get("train/actor/entropy_mean"),
            "grad_norm": training_numeric.get("train/actor/grad_norm"),
            "importance_ratio_mean": training_numeric.get("train/actor/ratio"),
            "new_logprob_mean": training_numeric.get(
                "train/actor/new_logprob_mean"
            ),
            "old_logprob_mean": training_numeric.get(
                "train/actor/old_logprob_mean"
            ),
            "parameter_sample_delta_l2": training_numeric.get(
                "train/actor/policy_parameter_sample_delta_l2"
            ),
            "parameter_sample_delta_rms": training_numeric.get(
                "train/actor/policy_parameter_sample_delta_rms"
            ),
        }
        missing = [key for key, value in audit.items() if value is None]
        if missing:
            raise RuntimeError(
                f"Task2 required training diagnostics are missing: {missing}"
            )
        payload = {
            "format": "cosmos3_edge_task2_fd10000_outer_step",
            "format_version": 1,
            "status": "training_heartbeat",
            "run_id": str(contract_cfg.get("run_id")),
            "global_grpo_outer_step": int(self.global_step),
            "optimizer_sub_step": int(self.global_step) * 3,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": self._task2_numeric_metrics(environment_metrics),
            "refill": refill_numeric,
            "policy_update": audit,
            "rollout_metrics": rollout_numeric,
            "training_metrics": training_numeric,
            "time_metrics": time_numeric,
            "frozen_runtime": frozen_runtime,
        }
        payload["receipt_sha256"] = self._task2_contract_sha256(payload)
        log_root = Path(str(self.cfg.runner.logger.log_path)).resolve()
        self._write_json_no_clobber(
            log_root / "metrics" / f"global_step_{self.global_step:08d}.json",
            payload,
        )
        self._write_json_no_clobber(
            log_root / "heartbeats" / f"training_{self.global_step:08d}.json",
            {
                "global_grpo_outer_step": int(self.global_step),
                "optimizer_sub_step": int(self.global_step) * 3,
                "receipt_sha256": payload["receipt_sha256"],
                "run_id": payload["run_id"],
                "status": payload["status"],
                "timestamp_utc": payload["timestamp_utc"],
            },
        )

    def _log_step_metrics(
        self,
        step: int,
        start_time: float,
        start_step: int,
        env_handle: Handle,
        rollout_handle: Handle,
        actor_training_handle: Handle,
        reward_handle: Handle | None,
        actor_rollout_metrics: list[dict],
        actor_training_metrics: list[dict],
        eval_metrics: dict,
        env_attempt_results: list[list[dict | None]] | None = None,
        refill_metrics: dict[str, int] | None = None,
    ) -> None:
        time_metrics = self.timer.consume_durations()
        time_metrics = {f"time/{k}": v for k, v in time_metrics.items()}
        env_time_metrics, env_time_metrics_per_rank = env_handle.consume_durations(
            return_per_rank=True
        )
        rollout_time_metrics, rollout_time_metrics_per_rank = (
            rollout_handle.consume_durations(return_per_rank=True)
        )
        actor_time_metrics, actor_time_metrics_per_rank = (
            actor_training_handle.consume_durations(return_per_rank=True)
        )
        time_metrics.update({f"time/env/{k}": v for k, v in env_time_metrics.items()})
        time_metrics.update(
            {f"time/rollout/{k}": v for k, v in rollout_time_metrics.items()}
        )
        time_metrics.update(
            {f"time/actor/{k}": v for k, v in actor_time_metrics.items()}
        )
        if self.reward is not None:
            assert reward_handle is not None
            reward_time_metrics, reward_time_metrics_per_rank = (
                reward_handle.consume_durations(return_per_rank=True)
            )
            time_metrics.update(
                {f"time/reward/{k}": v for k, v in reward_time_metrics.items()}
            )

        if env_attempt_results is None:
            env_attempt_results = [env_handle.wait()]
        env_results_list = [
            result
            for attempt_results in env_attempt_results
            for result in attempt_results
            if result is not None
        ]
        task2_environment_metrics = {}
        if _is_task2_imagined_config(self.cfg):
            task2_environment_metrics = self._task2_fd10000_outer_step_metrics(
                env_results_list,
                refill_metrics,
            )
        env_metrics = compute_evaluate_metrics(env_results_list)
        env_metrics = {f"env/{k}": v for k, v in env_metrics.items()}
        env_metrics.update(
            {
                f"env/task2/{key}": value
                for key, value in task2_environment_metrics.items()
            }
        )
        ranked_env_results = [
            {"rank": rank, "env": rank_metrics}
            for attempt_results in env_attempt_results
            for rank, rank_metrics in enumerate(attempt_results)
            if rank_metrics is not None
        ]
        _, env_metrics_per_rank = self._process_ranked_eval_results(
            ranked_env_results, metric_field="env"
        )

        rollout_metrics = {
            f"rollout/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_rollout_metrics).items()
        }
        rollout_metrics.update(
            {
                f"rollout/refill_{key}": value
                for key, value in (refill_metrics or {}).items()
            }
        )
        training_metrics = {
            f"train/{k}": v
            for k, v in self._aggregate_numeric_metrics(actor_training_metrics).items()
        }

        self.metric_logger.log(env_metrics, step)
        self.metric_logger.log(rollout_metrics, step)
        self.metric_logger.log(time_metrics, step)
        self.metric_logger.log(training_metrics, step)
        self._log_ranked_metrics(
            metrics_list=actor_rollout_metrics,
            step=step,
            prefix="rollout",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_training_metrics,
            step=step,
            prefix="train",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=actor_time_metrics_per_rank,
            step=step,
            prefix="time/actor",
            worker_group_name=self.actor.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=rollout_time_metrics_per_rank,
            step=step,
            prefix="time/rollout",
            worker_group_name=self.rollout.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_time_metrics_per_rank,
            step=step,
            prefix="time/env",
            worker_group_name=self.env.worker_group_name,
        )
        self._log_ranked_metrics(
            metrics_list=env_metrics_per_rank,
            step=step,
            prefix="env",
            worker_group_name=self.env.worker_group_name,
        )
        if self.reward is not None:
            self._log_ranked_metrics(
                metrics_list=reward_time_metrics_per_rank,
                step=step,
                prefix="time/reward",
                worker_group_name=self.reward.worker_group_name,
            )

        logging_metrics = time_metrics
        logging_metrics.update(eval_metrics)
        logging_metrics.update(env_metrics)
        logging_metrics.update(rollout_metrics)
        logging_metrics.update(training_metrics)

        if task2_environment_metrics:
            self._write_task2_fd10000_outer_step_receipt(
                environment_metrics=task2_environment_metrics,
                rollout_metrics=rollout_metrics,
                training_metrics=training_metrics,
                time_metrics=time_metrics,
                refill_metrics=refill_metrics,
            )

        self.print_metrics_table_async(
            step, self.max_steps, start_time, logging_metrics, start_step
        )

    def _finish_run(self) -> None:
        try:
            self._advance_checkpoint_pipeline(wait=True)
        finally:
            self.metric_logger.finish()

            # Stop logging thread
            self.stop_logging = True
            self.log_queue.join()  # Wait for all queued logs to be processed
            self.log_thread.join(timeout=1.0)

    def _write_task2_fd10000_training_complete(self) -> None:
        """Validate every formal anchor before publishing TRAINING_COMPLETE."""
        if not _is_task2_imagined_config(self.cfg):
            return
        if int(self.global_step) != 200 or int(self.max_steps) != 200:
            return
        contract_cfg = self.cfg.runner.get(
            "task2_fd10000_imagined_checkpoint_contract", {}
        )
        if not bool(contract_cfg.get("enabled", False)):
            raise RuntimeError("Task2 formal completion requires checkpoint contract")
        self._advance_checkpoint_pipeline(wait=True)
        checkpoint_root = str(self.cfg.runner.checkpoint_path).rstrip("/")
        if not checkpoint_root.endswith("/checkpoints"):
            raise RuntimeError("Task2 checkpoint root must end in /checkpoints")
        expected_shards = int(self.cfg.runner.checkpoint_expected_dcp_shards)
        if expected_shards != 8:
            raise RuntimeError("Task2 formal completion requires eight DCP shards")
        config_provenance = self._task2_config_provenance
        if config_provenance is None:
            raise RuntimeError("Task2 formal completion lacks config provenance")
        log_root = Path(str(self.cfg.runner.logger.log_path)).resolve()
        digits = self._async_checkpoint_step_digits()
        anchors = []
        for anchor_step in range(0, 201, 10):
            checkpoint_uri = join_checkpoint_path(
                checkpoint_root, f"iter_{anchor_step:0{digits}d}"
            )
            checkpoint = validate_s3_checkpoint(
                checkpoint_uri, expected_dcp_shards=expected_shards
            )
            if checkpoint["global_step"] != anchor_step:
                raise RuntimeError("Task2 checkpoint global step differs")
            dcp = inspect_actor_dcp(
                join_checkpoint_path(checkpoint_uri, "actor"),
                expected_shards=expected_shards,
                load_source_values=False,
            )
            if (
                dcp["shard_count"] != expected_shards
                or any(
                    int(dcp["state_counts"].get(name, 0)) <= 0
                    for name in (
                        "model",
                        "optimizer_state",
                        "optimizer_param_groups",
                        "lr_schedulers",
                        "rng",
                        "fsdp_version",
                    )
                )
            ):
                raise RuntimeError("Task2 checkpoint lacks complete resume state")
            simulator_path = (
                log_root
                / "canonical_results"
                / f"step-{anchor_step:08d}"
                / "RESULT_MANIFEST.json"
            )
            closed_path = (
                log_root
                / "closed_loop_results"
                / f"step-{anchor_step:08d}"
                / "RESULT.json"
            )
            checkpoint_contract_uri = join_checkpoint_path(
                checkpoint_uri, TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME
            )
            simulator = json.loads(simulator_path.read_text(encoding="utf-8"))
            closed = json.loads(closed_path.read_text(encoding="utf-8"))
            checkpoint_contract = read_s3_json(checkpoint_contract_uri)
            simulator_successes = simulator.get("result", {}).get("success_count")
            if (
                simulator.get("evaluation", {}).get("global_step") != anchor_step
                or simulator.get("result", {}).get("episode_count") != 50
                or type(simulator_successes) is not int
                or not 0 <= simulator_successes <= 50
                or closed.get("evaluation_step") != anchor_step
                or closed.get("status") != "complete"
                or checkpoint_contract.get("global_step") != anchor_step
                or checkpoint_contract.get("optimizer_sub_step") != anchor_step * 3
                or checkpoint.get("dcp_complete_readback_verified") is not True
                or checkpoint.get("dcp_complete_uri")
                != join_checkpoint_path(checkpoint_uri, "DCP_COMPLETE")
                or not isinstance(checkpoint.get("dcp_complete_sha256"), str)
                or len(checkpoint["dcp_complete_sha256"]) != 64
                or checkpoint.get("config_provenance") != config_provenance
                or {
                    key: checkpoint_contract.get("source", {}).get(key)
                    for key in _TASK2_CONFIG_PROVENANCE_ENV
                }
                != config_provenance
            ):
                raise RuntimeError("Task2 anchor evaluation/checkpoint identity differs")
            outer_step = None
            if anchor_step > 0:
                outer_path = (
                    log_root
                    / "metrics"
                    / f"global_step_{anchor_step:08d}.json"
                )
                outer_step = json.loads(outer_path.read_text(encoding="utf-8"))
                if (
                    outer_step.get("global_grpo_outer_step") != anchor_step
                    or outer_step.get("optimizer_sub_step") != anchor_step * 3
                ):
                    raise RuntimeError("Task2 outer-step receipt identity differs")
            paired_audit = None
            if anchor_step in {0, 100, 200}:
                paired_path = (
                    log_root
                    / "paired_audits"
                    / f"step-{anchor_step:08d}"
                    / "RESULT.json"
                )
                paired_audit = json.loads(paired_path.read_text(encoding="utf-8"))
                if (
                    paired_audit.get("evaluation_step") != anchor_step
                    or paired_audit.get("status") != "complete"
                ):
                    raise RuntimeError("Task2 paired-audit identity differs")
            anchors.append(
                {
                    "global_grpo_outer_step": anchor_step,
                    "optimizer_sub_step": anchor_step * 3,
                    "checkpoint": checkpoint,
                    "config_provenance": dict(config_provenance),
                    "dcp_resume_state": {
                        "metadata_sha256": dcp["metadata_sha256"],
                        "rng_restore_semantics": dcp["rng_restore_semantics"],
                        "size_inventory_sha256": dcp["size_inventory_sha256"],
                        "state_counts": dcp["state_counts"],
                    },
                    "imagined_rm": {
                        "positive_count": int(
                            closed["metrics"]["predicted_positive_count"]
                        ),
                        "positive_rate": closed["metrics"][
                            "predicted_positive_rate"
                        ],
                        "score_mean": closed["metrics"]["rm_score_mean"],
                    },
                    "simulator_exact50": {
                        "successes": simulator_successes,
                        "success_rate": simulator_successes / 50.0,
                    },
                    "model_exploitation_warning": bool(
                        closed["model_exploitation_warning"]
                    ),
                    "training_audit": (
                        None if outer_step is None else outer_step["policy_update"]
                    ),
                    "frozen_runtime": checkpoint_contract["frozen_runtime"],
                    "paired_audit": paired_audit,
                    "s3_readback": True,
                }
            )
        _reports, terminal_frozen = self._collect_task2_fd10000_frozen_reports(
            contract_cfg
        )
        best = max(
            anchors,
            key=lambda row: (
                row["simulator_exact50"]["successes"],
                -row["global_grpo_outer_step"],
            ),
        )
        payload = {
            "format": "cosmos3_edge_task2_fd10000_imagined_grpo_training_complete",
            "format_version": 1,
            "status": "TRAINING_COMPLETE",
            "run_id": str(contract_cfg.get("run_id")),
            "ray_submission_id": os.environ.get("TASK2_RAY_SUBMISSION_ID"),
            "workflow_id": os.environ.get("TASK2_WORKFLOW_ID"),
            "global_grpo_outer_step": 200,
            "optimizer_sub_step": 600,
            "checkpoint_count": 21,
            "config_provenance": {
                **config_provenance,
                "all_checkpoint_contract_manifest_receipts_identical": True,
                "checkpoint_count": 21,
            },
            "anchors": anchors,
            "primary_scientific_endpoint": {
                "name": "step200_simulator_task2_exact50_success_rate",
                "successes": anchors[-1]["simulator_exact50"]["successes"],
                "success_rate": anchors[-1]["simulator_exact50"]["success_rate"],
            },
            "step0_baseline": dict(anchors[0]["simulator_exact50"]),
            "historical_step0_baseline": {
                "comparison_to_current_is_training_improvement": False,
                "experiment_result": False,
                "successes": 38,
                "success_rate": 0.76,
            },
            "historical_positive_control": {
                "experiment_result": False,
                "global_step": 4,
                "successes": 45,
                "success_rate": 0.9,
            },
            "best_observed": {
                "global_grpo_outer_step": best["global_grpo_outer_step"],
                **best["simulator_exact50"],
            },
            "terminal_frozen_runtime": terminal_frozen,
            "imagined_reward_is_simulator_success": False,
        }
        payload["receipt_sha256"] = self._task2_contract_sha256(payload)
        local_path = log_root / "TRAINING_COMPLETE.json"
        self._write_json_no_clobber(local_path, payload)
        s3_root = checkpoint_root[: -len("/checkpoints")]
        remote_uri = join_checkpoint_path(s3_root, "TRAINING_COMPLETE.json")
        write_s3_json_exclusive(remote_uri, payload)
        if read_s3_json(remote_uri) != payload:
            raise RuntimeError("Task2 TRAINING_COMPLETE S3 readback differs")

    def _should_profile_step(self, step_idx: int) -> bool:
        return self._profile_all_steps or (
            self._profile_steps is not None and step_idx in self._profile_steps
        )

    def _open_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``start_profile`` to all compute worker groups for this step."""
        self.logger.info(f"Opening profiling window at step {step_idx}")
        self.actor.start_profile(step_idx).wait()
        self.rollout.start_profile(step_idx).wait()
        self.env.start_profile(step_idx).wait()

    def _close_profiling_window(self, step_idx: int) -> None:
        """Dispatch ``stop_profile`` to all compute worker groups."""
        self.actor.stop_profile().wait()
        self.rollout.stop_profile().wait()
        self.env.stop_profile().wait()
        self.logger.info(f"Closed profiling window at step {step_idx}")

    def _enforce_step0_eval_gate(self) -> None:
        reference_path = self.cfg.runner.get("step0_eval_reference_path")
        reference_sha256 = self.cfg.runner.get("step0_eval_reference_sha256")
        expected_successes = self.cfg.runner.get("step0_expected_successes")
        mode = str(self.cfg.runner.get("step0_eval_reference_mode", "compare"))
        if mode not in {"compare", "record"}:
            raise ValueError(f"unsupported step-0 eval reference mode: {mode}")
        if reference_path is None and reference_sha256 is None:
            if expected_successes is None:
                return
            log_path = Path(str(self.cfg.runner.logger.log_path)).resolve()
            result = enforce_ppo_eval_success_count(
                results_root=log_path / "canonical_results/step-00000000",
                output_path=log_path / "step0_eval_success_gate.json",
                expected_tasks=self.cfg.env.eval.get("canonical_eval_tasks"),
                expected_successes=expected_successes,
                success_tolerance=self.cfg.runner.get(
                    "step0_eval_success_tolerance", 0
                ),
            )
            self.logger.info(
                "[eval_at_start] step-0 success gate accepted: %s",
                result["observed"],
            )
            return
        if not isinstance(reference_path, str) or not reference_path:
            raise ValueError("step-0 eval gate reference path is required")
        if not isinstance(reference_sha256, str) or not reference_sha256:
            raise ValueError("step-0 eval gate reference SHA-256 is required")

        log_path = Path(str(self.cfg.runner.logger.log_path)).resolve()
        gate_kwargs = {
            "results_root": log_path / "canonical_results/step-00000000",
            "reference_path": reference_path,
            "reference_sha256": reference_sha256,
            "output_path": log_path / "step0_eval_gate.json",
        }
        if mode == "compare":
            result = enforce_ppo_step0_reference(
                **gate_kwargs,
                expected_tasks=self.cfg.env.eval.get("canonical_eval_tasks"),
                success_tolerance_per_task=self.cfg.runner.get(
                    "step0_eval_success_tolerance", 0
                ),
            )
        else:
            result = record_step0_baseline(
                **gate_kwargs,
                expected_tasks=self.cfg.env.eval.get("canonical_eval_tasks"),
                expected_task_ids=self.cfg.env.eval.get(
                    "canonical_eval_task_ids"
                ),
            )
        self.logger.info(
            f"[eval_at_start] step-0 {mode} gate accepted: {result['observed']}"
        )
        if expected_successes is not None:
            result = enforce_ppo_eval_success_count(
                results_root=log_path / "canonical_results/step-00000000",
                output_path=log_path / "step0_eval_success_gate.json",
                expected_tasks=self.cfg.env.eval.get("canonical_eval_tasks"),
                expected_successes=expected_successes,
                success_tolerance=self.cfg.runner.get(
                    "step0_eval_success_tolerance", 0
                ),
            )
            self.logger.info(
                "[eval_at_start] step-0 success gate accepted: %s",
                result["observed"],
            )

    def _enforce_resume_eval_gate(self) -> None:
        expected_successes = self.cfg.runner.get("resume_eval_expected_successes", None)
        if expected_successes is None:
            return
        if self.global_step <= 0:
            raise ValueError("resume eval gate requires a positive global step")

        log_path = Path(str(self.cfg.runner.logger.log_path)).resolve()
        step_name = f"step-{self.global_step:08d}"
        result = enforce_ppo_eval_success_count(
            results_root=log_path / "canonical_results" / step_name,
            output_path=log_path / f"resume_eval_gate_{step_name}.json",
            expected_tasks=self.cfg.env.eval.get("canonical_eval_tasks"),
            expected_successes=expected_successes,
            success_tolerance=self.cfg.runner.get(
                "resume_eval_success_tolerance", 0
            ),
        )
        self.logger.info(
            f"[eval_at_start] PPO resume gate accepted: {result['observed']}"
        )

    def _eval_early_stop_spec(self) -> tuple[str, int, int] | None:
        config = self.cfg.runner.get("eval_early_stop")
        if config is None:
            return None
        if not isinstance(config, (dict, DictConfig)):
            raise TypeError("runner.eval_early_stop must be a mapping")
        enabled = config.get("enabled", False)
        if type(enabled) is not bool:
            raise TypeError("runner.eval_early_stop.enabled must be a boolean")
        if not enabled:
            return None
        expected_keys = {"enabled", "min_successes", "expected_episodes"}
        if set(config) != expected_keys:
            raise ValueError(
                "enabled runner.eval_early_stop requires exactly enabled, "
                "min_successes, and expected_episodes"
            )

        min_successes = config.get("min_successes")
        expected_episodes = config.get("expected_episodes")
        if type(expected_episodes) is not int or expected_episodes != 50:
            raise ValueError("runner.eval_early_stop requires exactly 50 episodes")
        if (
            type(min_successes) is not int
            or not 0 <= min_successes <= expected_episodes
        ):
            raise ValueError("runner.eval_early_stop.min_successes is invalid")

        tasks = self.cfg.env.eval.get("canonical_eval_tasks")
        if not isinstance(tasks, (list, tuple, ListConfig)) or len(tasks) != 1:
            raise ValueError(
                "runner.eval_early_stop requires one explicit canonical eval task"
            )
        task = tasks[0]
        if not isinstance(task, str) or task not in LIBERO_SPATIAL_TASKS:
            raise ValueError(
                "runner.eval_early_stop canonical task is not a LIBERO Spatial task"
            )
        return task, min_successes, expected_episodes

    def _maybe_enforce_eval_early_stop(self, step: int) -> bool:
        spec = self._eval_early_stop_spec()
        if spec is None:
            return False
        task, min_successes, expected_episodes = spec
        log_path = Path(str(self.cfg.runner.logger.log_path)).resolve()
        step_name = f"step-{step:08d}"
        result = enforce_ppo_eval_early_stop(
            results_root=log_path / "canonical_results" / step_name,
            output_path=log_path / f"eval_early_stop_{step_name}.json",
            step=step,
            expected_task=task,
            min_successes=min_successes,
            expected_episodes=expected_episodes,
        )
        self.logger.info(
            "[eval_early_stop] step-%d %s: %d/%d successes (threshold=%d)",
            step,
            result["status"],
            result["successes"],
            result["episodes"],
            result["threshold_successes"],
        )
        return result["status"] == "triggered"

    def _uses_actor_proximal_logprobs(self) -> bool:
        algorithm = self.cfg.get("algorithm", {})
        recompute = bool(algorithm.get("recompute_logprobs", False))
        loss_type = str(algorithm.get("loss_type", ""))
        if loss_type == "decoupled_actor_critic":
            if not recompute:
                raise ValueError(
                    "PPO actor-proximal decoupled_actor_critic requires "
                    "recompute_logprobs=true"
                )
            return True

        config = self.cfg.runner.get("preupdate_diagnostic", {})
        baseline = str(config.get("baseline_logprobs", "rollout"))
        if baseline == "actor_proximal":
            if str(config.get("execution_worker", "actor")) != "actor":
                raise ValueError(
                    "actor proximal log-probs require execution_worker=actor"
                )
            if not recompute:
                raise ValueError(
                    "actor proximal log-probs require recompute_logprobs=true"
                )
            if loss_type != "decoupled_actor":
                raise ValueError(
                    "GRPO actor proximal log-probs require loss_type=decoupled_actor"
                )
            return True
        if baseline != "rollout":
            raise ValueError(f"unsupported preupdate log-prob baseline: {baseline}")
        if recompute:
            raise ValueError(
                "recompute_logprobs=true requires a decoupled actor loss and "
                "an actor-proximal baseline"
            )
        return False

    def _logprob_contract_gate_active(self) -> bool:
        config = self.cfg.runner.get("logprob_contract_gate", {})
        return bool(config.get("enabled", False)) and self.global_step == int(
            config.get("step", 0)
        )

    def _preupdate_diagnostic_gate_active(self) -> bool:
        config = self.cfg.runner.get("preupdate_diagnostic", {})
        if not bool(config.get("enabled", False)):
            return False
        step = config.get("step", None)
        if step is None:
            return True
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("runner.preupdate_diagnostic.step must be nonnegative")
        return self.global_step == step

    @staticmethod
    def _ordered_logprob_contract_results(
        label: str, results: list[dict], expected_ranks: int
    ) -> list[dict]:
        if len(results) != expected_ranks:
            raise RuntimeError(
                f"{label} logprob contract rank count mismatch: "
                f"expected {expected_ranks}, observed {len(results)}"
            )
        ordered = sorted(results, key=lambda result: int(result["rank"]))
        observed = [int(result["rank"]) for result in ordered]
        if observed != list(range(expected_ranks)):
            raise RuntimeError(
                f"{label} logprob contract rank set mismatch: {observed}"
            )
        return ordered

    @staticmethod
    def _merge_logprob_contract_histograms(results: list[dict]) -> dict[str, int]:
        merged: dict[str, int] = defaultdict(int)
        for result in results:
            for step, count in result["denoise_histogram"].items():
                merged[str(step)] += int(count)
        return dict(merged)

    @staticmethod
    def _merge_logprob_contract_per_step(results: list[dict]) -> dict[str, dict]:
        grouped: dict[str, list] = defaultdict(list)
        for result in results:
            for step, payload in result.get("per_denoise_step", {}).items():
                grouped[str(step)].append(
                    logprob_contract_stats_from_payload(payload)
                )
        return {
            step: logprob_contract_payload(merge_logprob_contract_stats(stats))
            for step, stats in sorted(grouped.items(), key=lambda item: int(item[0]))
        }

    def _write_logprob_contract_artifact(self, payload: dict) -> Path:
        destination = (
            Path(str(self.cfg.runner.logger.log_path))
            / f"logprob_contract_step_{self.global_step:08d}.json"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
        with staging.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staging, destination)
        return destination

    def _run_logprob_contract_gate(self) -> dict[str, float]:
        config = self.cfg.runner.logprob_contract_gate
        expected_ranks = int(config.expected_actor_ranks)
        rollout_results = self.rollout.get_rollout_logprob_contract_result().wait()
        actor_results = self.actor.verify_rollout_logprob_contract().wait()
        rollout_results = self._ordered_logprob_contract_results(
            "rollout", rollout_results, expected_ranks
        )
        actor_results = self._ordered_logprob_contract_results(
            "actor", actor_results, expected_ranks
        )

        versions = {
            int(result["policy_version"])
            for result in [*rollout_results, *actor_results]
        }
        if versions != {self.global_step}:
            raise RuntimeError(
                "logprob contract policy-version mismatch: "
                f"expected {self.global_step}, observed {sorted(versions)}"
            )

        rollout_stats = merge_logprob_contract_stats(
            logprob_contract_stats_from_payload(result["stats"])
            for result in rollout_results
        )
        actor_stats = merge_logprob_contract_stats(
            logprob_contract_stats_from_payload(result["stats"])
            for result in actor_results
        )
        rollout_payload = logprob_contract_payload(rollout_stats)
        actor_payload = logprob_contract_payload(actor_stats)
        rollout_histogram = self._merge_logprob_contract_histograms(rollout_results)
        actor_histogram = self._merge_logprob_contract_histograms(actor_results)
        actor_per_denoise_step = self._merge_logprob_contract_per_step(actor_results)

        model_cfg = self.cfg.actor.model
        rl_head_cfg = model_cfg.get("rl_head_config", {})
        expected_steps = {
            str(step)
            for step in range(
                n2_stochastic_denoise_step_count(
                    int(model_cfg.get("num_steps", 4)),
                    rl_head_cfg.get("noise_method", "flow_sde"),
                )
            )
        }
        threshold = float(config.abs_max_threshold)
        failure = None
        try:
            if set(rollout_histogram) != expected_steps:
                raise RuntimeError(
                    "rollout self-replay denoise coverage mismatch: "
                    f"{rollout_histogram}"
                )
            if set(actor_histogram) != expected_steps:
                raise RuntimeError(
                    f"actor replay denoise coverage mismatch: {actor_histogram}"
                )
            if (
                model_cfg.get("model_type", None) == "cosmos3"
                and set(actor_per_denoise_step) != expected_steps
            ):
                raise RuntimeError(
                    "Cosmos3 actor replay per-step coverage mismatch: "
                    f"{actor_per_denoise_step}"
                )
            assert_logprob_contract_closure(
                rollout_payload, abs_max_threshold=threshold
            )
            assert_logprob_contract_closure(actor_payload, abs_max_threshold=threshold)
        except RuntimeError as exc:
            failure = str(exc)

        payload = {
            "accepted": failure is None,
            "abs_max_threshold": threshold,
            "actor_replay": {
                "global": actor_payload,
                "denoise_histogram": actor_histogram,
                "per_denoise_step": actor_per_denoise_step,
                "per_rank": actor_results,
            },
            "failure": failure,
            "policy_version": self.global_step,
            "rollout_self_replay": {
                "global": rollout_payload,
                "denoise_histogram": rollout_histogram,
                "per_rank": rollout_results,
            },
            "step": self.global_step,
        }
        artifact_path = self._write_logprob_contract_artifact(payload)
        if failure is not None:
            raise RuntimeError(
                f"PPO logprob contract gate failed ({artifact_path}): {failure}"
            )
        self.logger.info(f"PPO logprob contract gate accepted: {artifact_path}")
        return {
            "logprob_contract/actor_replay_abs_max": float(
                actor_payload["logratio_abs_max"]
            ),
            "logprob_contract/actor_replay_abs_mean": float(
                actor_payload["logratio_abs_mean"]
            ),
            "logprob_contract/actor_replay_clip_fraction": float(
                actor_payload["ratio_clip_fraction"]
            ),
            "logprob_contract/rollout_self_abs_max": float(
                rollout_payload["logratio_abs_max"]
            ),
            "logprob_contract/rollout_self_abs_mean": float(
                rollout_payload["logratio_abs_mean"]
            ),
            "logprob_contract/rollout_self_clip_fraction": float(
                rollout_payload["ratio_clip_fraction"]
            ),
        }

    def _validate_rollout_only_mode(self) -> None:
        if int(self.cfg.runner.get("max_steps", -1)) != 1:
            raise ValueError("rollout-only mode requires runner.max_steps=1")
        if int(self.cfg.runner.get("save_interval", 0)) != -1:
            raise ValueError("rollout-only mode requires checkpoint saving disabled")
        if int(self.cfg.runner.get("val_check_interval", 0)) != -1:
            raise ValueError("rollout-only mode requires validation disabled")
        if self._init_state_dataset_queue is None:
            raise ValueError("rollout-only mode requires the init-state FIFO queue")
        if str(self.cfg.algorithm.get("adv_type", "")) != "gae":
            raise ValueError("rollout-only mode is defined for the PPO batch")
        queue_cfg = self.cfg.runner.init_state_dataset_queue
        trajectory_count = int(queue_cfg.states_per_batch) * int(
            queue_cfg.rollouts_per_state
        )
        if trajectory_count != 512:
            raise ValueError("rollout-only mode requires exactly 512 trajectories")
        if int(queue_cfg.get("max_collection_batches", 0)) != 1:
            raise ValueError("rollout-only mode requires one FIFO collection batch")
        artifact_cfg = self.cfg.runner.get("dreamdojo_smoke_artifacts", {})
        if not bool(artifact_cfg.get("enabled", False)):
            raise ValueError("rollout-only mode requires trajectory artifacts")
        if int(artifact_cfg.get("expected_trajectories_per_cycle", 0)) != 512:
            raise ValueError("rollout-only artifacts must contain 512 trajectories")
        if self.reward is None:
            raise ValueError("rollout-only mode requires the RM worker")
        if not bool(
            self.cfg.runner.get("defer_rollout_env_offload_until_batch", False)
        ):
            raise ValueError("rollout-only mode requires deferred batch offload")
        if not bool(self.cfg.actor.get("enable_offload", False)):
            raise ValueError("rollout-only mode requires actor offload")
        if not bool(self.cfg.rollout.get("enable_offload", False)):
            raise ValueError("rollout-only mode requires rollout offload")
        if not bool(self.cfg.env.train.get("enable_offload", False)):
            raise ValueError("rollout-only mode requires WM offload")
        if bool(self.cfg.runner.get("eval_at_start", False)):
            raise ValueError("rollout-only mode cannot evaluate before collection")

    def _assert_rollout_only_actor_offloaded(self) -> None:
        rows = self.actor.get_offload_memory_evidence().wait()
        rollout_epoch = int(self.cfg.env.train.rollout_epoch)
        expected_ranks = (
            int(self.cfg.runner.init_state_dataset_queue.states_per_batch)
            // rollout_epoch
        )
        if not isinstance(rows, list) or len(rows) != expected_ranks:
            raise RuntimeError("rollout-only actor offload rank count does not match")
        ranks = set()
        for row in rows:
            if not isinstance(row, dict) or set(row) != {
                "rank",
                "policy_version",
                "allocated_bytes",
                "reserved_bytes",
            }:
                raise RuntimeError("rollout-only actor offload row is malformed")
            rank = row["rank"]
            if row["policy_version"] != self.global_step:
                raise RuntimeError(
                    "rollout-only actor offload policy version does not match"
                )
            if rank in ranks:
                raise RuntimeError("rollout-only actor offload rank is duplicated")
            ranks.add(rank)
        if ranks != set(range(expected_ranks)):
            raise RuntimeError(
                "rollout-only actor offload rank identities do not match"
            )

    @staticmethod
    def _annotate_cleanup_failure(
        primary_error: BaseException,
        cleanup_error: BaseException,
        *,
        cleanup_label: str = "run cleanup",
    ) -> None:
        add_note = getattr(primary_error, "add_note", None)
        if add_note is not None:
            add_note(f"{cleanup_label} also failed: {cleanup_error!r}")

    def _run_with_finish(self, implementation):
        try:
            result = implementation()
        except BaseException as primary_error:
            try:
                self._finish_run()
            except BaseException as cleanup_error:
                self._annotate_cleanup_failure(primary_error, cleanup_error)
            raise
        self._write_task2_fd10000_training_complete()
        self._finish_run()
        return result

    def run(self):
        return self._run_with_finish(self._run)

    def _run(self):
        rollout_only = self.cfg.runner.get("rollout_only", False)
        if not isinstance(rollout_only, bool):
            raise TypeError("runner.rollout_only must be a boolean")
        self._eval_early_stop_requested = False
        self._eval_early_stop_spec()
        if self.cfg.runner.get("use_training_pipeline", False):
            if rollout_only:
                raise ValueError("rollout-only mode does not support training pipeline")
            if self._refill_rollouts_enabled():
                raise ValueError(
                    "filtered rollout refill is not supported by the training pipeline"
                )
            return self._run_pipeline()
        if rollout_only:
            self._validate_rollout_only_mode()
        formal_cfg = self.cfg.runner.get("dreamdojo_formal_smoke_evidence", {})
        formal_smoke_evidence_enabled = bool(formal_cfg.get("enabled", False))
        if formal_smoke_evidence_enabled and (
            self.global_step != int(formal_cfg.expected_start_policy_version)
            or self.max_steps != self.global_step + 2
            or not bool(self.cfg.runner.defer_rollout_env_offload_until_batch)
        ):
            raise ValueError(
                "formal smoke requires exactly two updates from its start version"
            )

        start_step = self.global_step
        task2_step0_paired_required = (
            _is_task2_imagined_config(self.cfg)
            and self.global_step == 0
        )
        task2_step0_admitted = not task2_step0_paired_required
        start_time = time.time()
        preupdate_cfg = self.cfg.runner.get("preupdate_diagnostic", {})
        group_diagnostic_cfg = self.cfg.runner.get("group_diagnostic", {})
        if group_diagnostic_cfg.get("enabled", False):
            if not self._refill_rollouts_enabled():
                raise ValueError("group diagnostics require filtered rollout refill")
            if (
                group_diagnostic_cfg.get("diagnostic_only", False)
                and self._preupdate_diagnostic_gate_active()
            ):
                raise ValueError(
                    "diagnostic-only group diagnostics cannot run a preupdate gate"
                )
        use_actor_proximal = self._uses_actor_proximal_logprobs()
        ppo_actor_proximal = (
            str(self.cfg.algorithm.get("loss_type", "")) == "decoupled_actor_critic"
        )
        preupdate_actor_proximal = use_actor_proximal and not ppo_actor_proximal
        deferred_batch_offload = bool(
            self.cfg.runner.get("defer_rollout_env_offload_until_batch", False)
        )
        if deferred_batch_offload and self.weight_sync_interval != 1:
            raise ValueError(
                "deferred rollout/WM offload requires weight_sync_interval=1"
            )
        capsule_input_root = preupdate_cfg.get("capsule_input_root")
        capsule_output_root = preupdate_cfg.get("capsule_output_root")
        if capsule_input_root and capsule_output_root:
            raise ValueError(
                "preupdate capsule input and output roots are mutually exclusive"
            )
        if capsule_input_root and self.cfg.runner.get("eval_at_start", False):
            raise ValueError("preupdate capsule replay requires eval_at_start=false")
        if capsule_input_root and not preupdate_cfg.get("diagnostic_only", False):
            raise ValueError("preupdate capsule replay requires diagnostic_only=true")

        save_at_start = self.cfg.runner.get("save_at_start", False)
        if not isinstance(save_at_start, bool):
            raise TypeError("runner.save_at_start must be a boolean")
        if save_at_start and self.global_step == 0:
            # Seal the exact initialization before evaluation or any optimizer
            # update.  Async checkpointing may upload in the background, but its
            # immutable actor snapshot is staged before this call returns.
            self._set_worker_global_step()
            self._save_checkpoint()
            if self.cfg.runner.get("task2_paired", {}).get("enabled", False):
                task2_step0_admitted = self._wait_paired_step0_gate()

        # Optional anchor: evaluate the freshly-loaded policy BEFORE any optimizer
        # update, so step-0 records the init (e.g. pretrained checkpoint) eval SR.
        resume_eval_gate = self.cfg.runner.get("resume_eval_expected_successes", None)
        eval_at_resume_start = self.cfg.runner.get("eval_at_resume_start", False)
        if not isinstance(eval_at_resume_start, bool):
            raise TypeError("runner.eval_at_resume_start must be a boolean")
        eval_at_start = self.cfg.runner.get("eval_at_start", False) and (
            self.global_step == 0
            or resume_eval_gate is not None
            or eval_at_resume_start
        )
        if eval_at_start:
            with self.timer("eval"):
                self._set_worker_global_step()
                self.update_rollout_weights()
                self._write_live_eval_sync_fingerprint_receipt()
                eval_metrics = self.evaluate(evaluation_step=self.global_step)
                eval_metrics = {f"eval/{k}": v for k, v in eval_metrics.items()}
                if _is_task2_imagined_config(self.cfg):
                    imagined_eval_metrics = self.evaluate_task2_imagined(
                        self.global_step
                    )
                    eval_metrics.update(
                        {
                            f"eval/task2_imagined/{key}": value
                            for key, value in imagined_eval_metrics.items()
                        }
                    )
                    if self.global_step in {0, 100, 200}:
                        paired_audit_metrics = self.evaluate_task2_paired_audit(
                            self.global_step
                        )
                        if self.global_step == 0:
                            task2_step0_admitted = True
                        eval_metrics.update(
                            {
                                f"eval/task2_paired/{key}": value
                                for key, value in paired_audit_metrics.items()
                            }
                        )
                self.metric_logger.log(data=eval_metrics, step=self.global_step)
                if self.global_step == 0:
                    self._enforce_step0_eval_gate()
                else:
                    self._enforce_resume_eval_gate()
                self._eval_early_stop_requested = self._maybe_enforce_eval_early_stop(
                    self.global_step
                )
            # Startup eval is outside the training-step logger, so consume its
            # timer here before the regular validation path reuses "eval".
            time_metrics = {
                f"time/{k}": v for k, v in self.timer.consume_durations().items()
            }
            if time_metrics:
                self.metric_logger.log(data=time_metrics, step=self.global_step)
            self.logger.info(
                f"[eval_at_start] step-{self.global_step} anchor: {eval_metrics}"
            )
            if self._eval_early_stop_requested:
                return

        if not task2_step0_admitted:
            raise RuntimeError(
                "Task2 correct step0 paired panel must pass before optimizer input"
            )

        for _step in range(start_step, self.max_steps):
            self._advance_checkpoint_pipeline(wait=False)
            # set global step
            self._set_worker_global_step()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step"):
                with self.timer("sync_weights"):
                    if deferred_batch_offload:
                        if _step == start_step:
                            self.update_rollout_weights()
                    elif _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()

                if capsule_input_root:
                    capsule_descriptors = self._load_preupdate_capsule_manifest(
                        capsule_input_root
                    )
                    expected_sha256 = {
                        str(descriptor["rank"]): descriptor["sha256"]
                        for descriptor in capsule_descriptors
                    }
                    loaded = self.actor.load_preupdate_capsule(
                        capsule_input_root,
                        expected_sha256=expected_sha256,
                    ).wait()
                    if len(loaded) != int(preupdate_cfg.expected_actor_ranks):
                        raise RuntimeError("preupdate capsule load rank count mismatch")
                    if preupdate_actor_proximal:
                        self.actor.compute_proximal_logprobs().wait()
                    self._run_preupdate_on_policy_gate(capsule_descriptors)
                    if profiled_step is not None:
                        self._close_profiling_window(profiled_step)
                    return

                with self.timer("generate_rollouts"):
                    rollout_result = self._collect_training_rollouts()
                    env_handle = rollout_result.env_handle
                    rollout_handle = rollout_result.rollout_handle
                    reward_handle = rollout_result.reward_handle

                if rollout_only:
                    self._assert_rollout_only_actor_offloaded()
                    self.logger.info(
                        "DREAMDOJO_ROLLOUT_ONLY_COMPLETE "
                        f"policy_version={self.global_step} trajectories=512 "
                        "actor=cpu rollout=cpu wm=cpu"
                    )
                    if profiled_step is not None:
                        self._close_profiling_window(profiled_step)
                    self._finish_run()
                    return

                if group_diagnostic_cfg.get("enabled", False):
                    self._run_group_diagnostic_gate(
                        rollout_result.refill_statuses,
                        attempts=rollout_result.attempts,
                        env_groups_per_attempt=(rollout_result.env_groups_per_attempt),
                        candidate_capacity_per_attempt=(
                            rollout_result.candidate_capacity_per_attempt
                        ),
                    )
                    if group_diagnostic_cfg.get("diagnostic_only", False):
                        if profiled_step is not None:
                            self._close_profiling_window(profiled_step)
                        return

                if preupdate_actor_proximal:
                    self.actor.compute_proximal_logprobs(
                        verify_preupdate=self._preupdate_diagnostic_gate_active()
                    ).wait()

                if self._preupdate_diagnostic_gate_active():
                    capsule_descriptors = []
                    if capsule_output_root:
                        capsule_descriptors = self.actor.write_preupdate_capsule(
                            capsule_output_root
                        ).wait()
                        capsule_descriptors = self._write_preupdate_capsule_manifest(
                            capsule_output_root,
                            capsule_descriptors,
                        )
                    capsule_only = bool(preupdate_cfg.get("capsule_only", False))
                    if capsule_only:
                        if not capsule_output_root:
                            raise RuntimeError(
                                "capsule-only diagnostic requires an output root"
                            )
                        if not preupdate_cfg.get("diagnostic_only", False):
                            raise RuntimeError(
                                "capsule-only diagnostic must stop before training"
                            )
                        if not preupdate_cfg.get("full_training_batch", False):
                            raise RuntimeError(
                                "capsule-only diagnostic requires the full batch"
                            )
                        if self._logprob_contract_gate_active():
                            self._run_logprob_contract_gate()
                    else:
                        self._run_preupdate_on_policy_gate(capsule_descriptors)
                    if preupdate_cfg.get("diagnostic_only", False):
                        if profiled_step is not None:
                            self._close_profiling_window(profiled_step)
                        return

                contract_metrics = {}
                if self._logprob_contract_gate_active():
                    with self.timer("logprob_contract_gate"):
                        contract_metrics = self._run_logprob_contract_gate()

                # compute advantages and returns.
                with self.timer("cal_adv_and_returns"):
                    actor_rollout_metrics = (
                        self.actor.compute_advantages_and_returns().wait()
                    )
                for rank_metrics in actor_rollout_metrics:
                    rank_metrics.update(contract_metrics)

                if ppo_actor_proximal:
                    with self.timer("compute_proximal"):
                        proximal_metrics = self.actor.compute_proximal_logprobs(
                            verify_preupdate=(
                                self._preupdate_diagnostic_gate_active()
                                or self.global_step == 0
                            )
                        ).wait()
                    if len(proximal_metrics) != len(actor_rollout_metrics):
                        raise RuntimeError(
                            "actor-proximal metric rank count does not match "
                            "advantage metric rank count"
                        )
                    for rank, rank_metrics in enumerate(proximal_metrics):
                        if not isinstance(rank_metrics, dict):
                            raise RuntimeError(
                                f"actor-proximal rank {rank} returned invalid metrics"
                            )
                        actor_rollout_metrics[rank].update(rank_metrics)

                if (
                    _is_task2_imagined_config(self.cfg)
                    and self.global_step == 0
                    and not task2_step0_admitted
                ):
                    raise RuntimeError(
                        "Task2 step0 paired technical gate is incomplete before update"
                    )

                # actor training.
                actor_training_handle: Handle = self.actor.run_training()
                env_bootstrap_handle: Handle | None = None
                if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                    env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                        rollout_channel=self.rollout_channel
                    )

                actor_training_metrics = actor_training_handle.wait()
                if env_bootstrap_handle is not None:
                    env_bootstrap_handle.wait()
                if (
                    os.getenv(
                        _COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC_ENV,
                        "",
                    )
                    == "1"
                ):
                    for rank, rank_metrics in enumerate(actor_training_metrics):
                        if (
                            float(
                                rank_metrics.get(
                                    "actor/postshuffle_replay_diagnostic",
                                    0.0,
                                )
                            )
                            != 1.0
                            or float(
                                rank_metrics.get("actor/optimizer_updates", -1.0)
                            )
                            != 0.0
                        ):
                            raise RuntimeError(
                                "post-shuffle replay diagnostic returned an invalid "
                                f"frozen-optimizer receipt for actor rank {rank}"
                            )
                    self.logger.info(
                        "COSMOS3_POSTSHUFFLE_REPLAY_DIAGNOSTIC_COMPLETE "
                        "policy_version=%d optimizer_updates=0",
                        self.global_step,
                    )
                    if profiled_step is not None:
                        self._close_profiling_window(profiled_step)
                    return
                self._enforce_optimizer_update_contract(
                    actor_training_metrics
                )

                self.global_step += 1
                if deferred_batch_offload:
                    self._set_worker_global_step()
                    with self.timer("sync_weights_after_update"):
                        rollout_post_sync_rows = self.update_rollout_weights()
                    offload_memory = self._finalize_pending_smoke_offload_memory()
                    if offload_memory is not None:
                        actor_rows = [
                            row
                            for row in offload_memory["rows"]
                            if row["role"] == "actor"
                        ]
                        rollout_result.refill_metrics.update(
                            {
                                "actor_post_offload_allocated_bytes_max": float(
                                    max(row["allocated_bytes"] for row in actor_rows)
                                ),
                                "actor_post_offload_reserved_bytes_max": float(
                                    max(row["reserved_bytes"] for row in actor_rows)
                                ),
                            }
                        )
                    if formal_smoke_evidence_enabled:
                        formal_rows_by_role = dict(
                            rollout_result.offload_rows_by_role
                        )
                        formal_rows_by_role["rollout"] = rollout_post_sync_rows
                        self._record_formal_smoke_evidence(
                            self.actor.get_formal_smoke_update_evidence().wait(),
                            formal_rows_by_role,
                        )
                    self.logger.info(
                        "DREAMDOJO_PHASE_SYNC policy_version=%d "
                        "actor=cpu rollout=cpu wm=cpu",
                        self.global_step,
                    )
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
                env_attempt_results=rollout_result.env_results,
                refill_metrics=rollout_result.refill_metrics,
            )
            if self._eval_early_stop_requested:
                break

    def run_pipeline(self):
        return self._run_with_finish(self._run_pipeline)

    def _run_pipeline(self):
        if self._refill_rollouts_enabled():
            raise ValueError(
                "filtered rollout refill is not supported by the training pipeline"
            )
        start_step = self.global_step
        start_time = time.time()
        for _step in range(start_step, self.max_steps):
            self._advance_checkpoint_pipeline(wait=False)
            # set global step
            self._set_worker_global_step()

            profiled_step = (
                self.global_step
                if self._should_profile_step(self.global_step)
                else None
            )
            if profiled_step is not None:
                self._open_profiling_window(profiled_step)

            with self.timer("step"):
                with self.timer("sync_weights"):
                    if _step % self.weight_sync_interval == 0:
                        self.update_rollout_weights()
                env_handle: Handle = self.env.interact(
                    input_channel=self.env_channel,
                    rollout_channel=self.rollout_channel,
                    reward_channel=self.reward_channel,
                    actor_channel=self.actor_channel,
                )
                rollout_handle: Handle = self.rollout.generate(
                    input_channel=self.rollout_channel,
                    output_channel=self.env_channel,
                )
                reward_handle = None
                if self.reward is not None:
                    reward_handle: Handle = self.reward.compute_rewards(
                        input_channel=self.reward_channel,
                        output_channel=self.env_channel,
                    )
                # actor training.
                actor_training_handle: Handle = self.actor.run_training(
                    input_channel=self.actor_channel
                )
                with self.timer("generate_rollouts"):
                    rollout_handle.wait()
                    if self.reward is not None:
                        reward_handle.wait()

                env_bootstrap_handle: Handle | None = None
                if self.overlap_env_bootstrap and _step + 1 < self.max_steps:
                    env_bootstrap_handle = self.env.prefetch_train_bootstrap(
                        rollout_channel=self.rollout_channel
                    )

                actor_results = actor_training_handle.wait()
                actor_rollout_metrics, actor_training_metrics = (
                    self._split_pipeline_actor_results(actor_results)
                )
                if env_bootstrap_handle is not None:
                    env_bootstrap_handle.wait()

                self.global_step += 1
                eval_metrics = self._maybe_eval_and_checkpoint(_step)

            if profiled_step is not None:
                self._close_profiling_window(profiled_step)

            self._log_step_metrics(
                step=_step,
                start_time=start_time,
                start_step=start_step,
                env_handle=env_handle,
                rollout_handle=rollout_handle,
                actor_training_handle=actor_training_handle,
                reward_handle=reward_handle,
                actor_rollout_metrics=actor_rollout_metrics,
                actor_training_metrics=actor_training_metrics,
                eval_metrics=eval_metrics,
            )
            if self._eval_early_stop_requested:
                break

    def _checkpoint_output_dir(self) -> str:
        checkpoint_root = self.cfg.runner.get("checkpoint_path")
        if checkpoint_root:
            root = str(checkpoint_root)
            if not is_s3_checkpoint_uri(root):
                raise ValueError("runner.checkpoint_path must use s3://")
            step_name = (
                self._async_checkpoint_step_name()
                if self._async_checkpoint_enabled()
                else f"global_step_{self.global_step}"
            )
            return join_checkpoint_path(root, step_name)
        return os.path.join(
            self.cfg.runner.logger.log_path,
            self.cfg.runner.logger.experiment_name,
            f"checkpoints/global_step_{self.global_step}",
        )

    def _async_checkpoint_enabled(self) -> bool:
        return bool(
            self.cfg.runner.get("async_checkpoint", {}).get("enabled", False)
        )

    def _async_checkpoint_step_digits(self) -> int:
        checkpoint_cfg = self.cfg.runner.get("async_checkpoint", {})
        digits = int(checkpoint_cfg.get("step_digits", 8))
        if digits not in {8, 9}:
            raise ValueError("async checkpoint step_digits must be 8 or 9")
        return digits

    def _async_checkpoint_step_name(self) -> str:
        digits = self._async_checkpoint_step_digits()
        return f"iter_{self.global_step:0{digits}d}"

    def _eval_weights_output_dir(self) -> str | None:
        root = str(self.cfg.runner.get("eval_weights_path", ""))
        if not root:
            return None
        if not is_s3_checkpoint_uri(root):
            raise ValueError(
                "runner.eval_weights_path must use s3:// when configured"
            )
        return join_checkpoint_path(root, self._async_checkpoint_step_name())

    def _policy_configs_output_dir(self) -> str | None:
        root = str(self.cfg.runner.get("policy_configs_path", ""))
        if not root:
            return None
        if not is_s3_checkpoint_uri(root):
            raise ValueError(
                "runner.policy_configs_path must use s3:// when configured"
            )
        return join_checkpoint_path(root, self._async_checkpoint_step_name())

    def _legacy_policy_checkpoint_output_dir(self) -> str | None:
        root = str(self.cfg.runner.get("legacy_policy_checkpoint_path", ""))
        if not root:
            return None
        if not is_s3_checkpoint_uri(root):
            raise ValueError(
                "runner.legacy_policy_checkpoint_path must use s3:// when configured"
            )
        return join_checkpoint_path(root, f"checkpoint-{self.global_step}")

    @staticmethod
    def _validate_checkpoint_actor_statuses(
        statuses: list[dict],
        *,
        expected_count: int,
        expected_step: int,
        expected_status: str | None = None,
    ) -> None:
        if len(statuses) != expected_count:
            raise RuntimeError(
                "asynchronous checkpoint actor count mismatch: "
                f"{len(statuses)} != {expected_count}"
            )
        ranks = set()
        for status in statuses:
            if not isinstance(status, dict):
                raise RuntimeError("invalid asynchronous checkpoint actor status")
            if status.get("global_step") != expected_step:
                raise RuntimeError("asynchronous checkpoint actor step mismatch")
            rank = status.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, int):
                raise RuntimeError("asynchronous checkpoint actor rank is invalid")
            ranks.add(rank)
            if expected_status is not None and status.get("status") != expected_status:
                raise RuntimeError(
                    "asynchronous checkpoint actor state mismatch: "
                    f"{status.get('status')} != {expected_status}"
                )
        if ranks != set(range(expected_count)):
            raise RuntimeError("asynchronous checkpoint actor rank set mismatch")

    def _checkpoint_pipeline_remaining(self, state: dict[str, Any]) -> float:
        remaining = float(state["deadline_monotonic"]) - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                "asynchronous checkpoint pipeline timed out: "
                f"step={state['global_step']}, stage={state['stage']}"
            )
        return remaining

    @staticmethod
    def _checkpoint_actor_failures(statuses: list[dict]) -> list[dict]:
        return [status for status in statuses if status.get("status") == "failed"]

    @staticmethod
    def _checkpoint_actor_failure_error(
        failures: list[dict], *, expected_step: int
    ) -> RuntimeError:
        details = []
        for status in sorted(failures, key=lambda item: item["rank"]):
            error_type = str(status.get("error_type", "unknown"))[:128]
            error_message = str(status.get("error_message", ""))[:512]
            details.append(
                f"rank {status['rank']} {error_type}: {error_message}"
            )
        error = RuntimeError(
            f"asynchronous checkpoint writer failed at step {expected_step}: "
            + "; ".join(details)
        )
        first_traceback = str(failures[0].get("error_traceback", ""))[:8192]
        if first_traceback and hasattr(error, "add_note"):
            error.add_note(
                "first asynchronous checkpoint actor traceback:\n"
                + first_traceback
            )
        return error

    def _wait_checkpoint_actor_work(
        self,
        work: Any,
        state: dict[str, Any],
        *,
        label: str,
        control_only: bool = False,
    ) -> Any:
        checkpoint_cfg = self.cfg.runner.async_checkpoint
        deadline = float(state["deadline_monotonic"])
        if control_only:
            deadline = min(
                deadline,
                time.monotonic()
                + float(checkpoint_cfg.get("control_rpc_timeout_seconds", 120)),
            )
        poll_seconds = float(checkpoint_cfg.get("driver_poll_seconds", 1))
        while not work.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"asynchronous checkpoint {label} timed out at "
                    f"step {state['global_step']}"
                )
            time.sleep(min(poll_seconds, remaining))
        return work.wait()

    def _launch_checkpoint_finalizer(self, state: dict[str, Any]) -> None:
        if self._checkpoint_export_ref is not None:
            raise RuntimeError("checkpoint export is already in flight")
        import ray
        from ray.util.scheduling_strategies import (
            NodeAffinitySchedulingStrategy,
        )

        checkpoint_cfg = self.cfg.runner.async_checkpoint
        if not self._checkpoint_export_node_id:
            raise RuntimeError("checkpoint exporter node ID was not initialized")
        if self._checkpoint_export_remote is None:
            self._checkpoint_export_remote = ray.remote(
                num_cpus=float(checkpoint_cfg.get("export_num_cpus", 2)),
                num_gpus=0,
                max_calls=1,
                max_retries=0,
            )(_finalize_and_export_s3_checkpoint_task)
        eval_weights_staging_root = os.environ.get(
            "RLINF_EVAL_WEIGHTS_STAGING_ROOT"
        )
        if not eval_weights_staging_root:
            raise RuntimeError("checkpoint exporter staging root is not configured")
        configured_optimizer_groups = checkpoint_cfg.get(
            "expected_optimizer_groups"
        )
        eval_upload_concurrency = checkpoint_cfg.get(
            "eval_upload_concurrency", S3_UPLOAD_CONCURRENCY
        )
        if (
            type(eval_upload_concurrency) is not int
            or eval_upload_concurrency <= 0
        ):
            raise ValueError(
                "async checkpoint eval_upload_concurrency must be a positive integer"
            )
        export_kwargs = {
            "source_dcp_uri": state["checkpoint_uri"],
            "output_uri": state.get("eval_weights_uri"),
            "global_step": state["global_step"],
            "expected_dcp_shards": state["expected_dcp_shards"],
            "expected_key_count": int(checkpoint_cfg.expected_model_key_count),
            "expected_optimizer_groups": (
                None
                if configured_optimizer_groups is None
                else [int(index) for index in configured_optimizer_groups]
            ),
            "weight_source": str(checkpoint_cfg.get("weight_source", "raw_actor")),
            "export_contract": str(checkpoint_cfg.get("export_contract", "rlinf")),
            "wait_timeout_seconds": float(
                checkpoint_cfg.get("export_wait_timeout_seconds", 3600)
            ),
            "wait_poll_seconds": float(
                checkpoint_cfg.get("export_wait_poll_seconds", 2)
            ),
            "upload_concurrency": eval_upload_concurrency,
            "expected_node_id": self._checkpoint_export_node_id,
            "export_min_tmp_free_bytes": int(
                checkpoint_cfg.get(
                    "export_min_tmp_free_bytes",
                    _DEFAULT_EXPORT_MIN_TMP_FREE_BYTES,
                )
            ),
            "eval_weights_staging_root": eval_weights_staging_root,
            "code_provenance_uri": os.environ.get(
                "COSMOS3_CODE_PROVENANCE_ROOT"
            ),
            "config_provenance": self._task2_config_provenance,
        }
        if checkpoint_cfg.get("expected_export_key_count", None) is not None:
            export_kwargs["expected_export_key_count"] = int(
                checkpoint_cfg.expected_export_key_count
            )
        actor_model_cfg = self.cfg.get("actor", {}).get("model", {})
        if export_kwargs["export_contract"] == "groot_n2":
            base_model_path = checkpoint_cfg.get(
                "base_model_path", actor_model_cfg.get("model_path", None)
            )
            if not base_model_path:
                raise RuntimeError(
                    "runner.async_checkpoint.base_model_path is required for "
                    "GrootN2 checkpoint export"
                )
            export_kwargs["base_model_path"] = str(base_model_path)
        if (
            state.get("policy_configs_uri") is not None
            or state.get("legacy_policy_checkpoint_uri") is not None
        ):
            default_config_source = actor_model_cfg.get("model_path", None)
            policy_config_source_path = checkpoint_cfg.get(
                "policy_config_source_path", default_config_source
            )
            if not policy_config_source_path:
                raise RuntimeError(
                    "runner.async_checkpoint.policy_config_source_path is required "
                    "when GrootN2 policy sidecars are configured"
                )
            if state.get("policy_configs_uri") is not None:
                export_kwargs["policy_config_output_uri"] = state[
                    "policy_configs_uri"
                ]
            if state.get("legacy_policy_checkpoint_uri") is not None:
                export_kwargs["legacy_policy_checkpoint_uri"] = state[
                    "legacy_policy_checkpoint_uri"
                ]
            export_kwargs["policy_config_source_path"] = str(policy_config_source_path)
        self._checkpoint_export_ref = self._checkpoint_export_remote.options(
            name=f"checkpoint-finalize-export-step-{state['global_step']:08d}",
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=self._checkpoint_export_node_id,
                soft=False,
            ),
        ).remote(export_kwargs)
        state["stage"] = "finalizing_exporting"
        self.logger.info(
            "DCP writers joined; isolated finalizer and eval exporter started: "
            f"{state['checkpoint_uri']}"
        )

    def _cancel_checkpoint_finalizer(
        self,
        export_ref: Any,
        primary_error: BaseException,
        *,
        graceful: bool,
    ) -> None:
        import ray

        state = self._checkpoint_pipeline
        if state is None:
            raise RuntimeError("checkpoint finalizer cancellation lost pipeline state")
        if state.get("finalizer_cancel_attempted"):
            raise RuntimeError(
                "checkpoint finalizer cancellation was already attempted; "
                "Ray job teardown owns the unresolved task"
            )
        state["finalizer_cancel_attempted"] = True
        # Keep this marker unless Ray confirms termination. A failed run's
        # _finish_run must not repeat an ambiguous cancel RPC.
        state["finalizer_cancel_deferred_to_job_teardown"] = True

        def bounded_wait_seconds(limit: float) -> float:
            remaining = max(
                0.0,
                float(state["deadline_monotonic"]) - time.monotonic(),
            )
            return min(limit, remaining)

        ready = []
        if graceful:
            try:
                ray.cancel(export_ref, force=False)
                ready, _ = ray.wait(
                    [export_ref],
                    num_returns=1,
                    timeout=bounded_wait_seconds(
                        _FINALIZER_GRACEFUL_CANCEL_WAIT_SECONDS
                    ),
                )
            except BaseException as cleanup_error:
                self._annotate_cleanup_failure(
                    primary_error,
                    cleanup_error,
                    cleanup_label="graceful checkpoint finalizer cancellation",
                )
        if ready:
            state["finalizer_cancel_deferred_to_job_teardown"] = False
            return

        ray.cancel(export_ref, force=True)
        ready, _ = ray.wait(
            [export_ref],
            num_returns=1,
            timeout=bounded_wait_seconds(_FINALIZER_FORCE_CANCEL_WAIT_SECONDS),
        )
        if ready != [export_ref]:
            raise TimeoutError(
                "forced checkpoint finalizer cancellation was not confirmed; "
                "Ray job teardown owns the unresolved task"
            )
        state["finalizer_cancel_deferred_to_job_teardown"] = False

    def _advance_checkpoint_pipeline(self, *, wait: bool) -> None:
        if not self._async_checkpoint_enabled():
            return
        state = self._checkpoint_pipeline
        if state is None:
            return
        if state.get("finalizer_cancel_deferred_to_job_teardown"):
            return

        expected_count = state["expected_dcp_shards"]
        expected_step = state["global_step"]
        if state["stage"] == "dcp":
            writer_failures_by_rank = dict(
                state.get("actor_failures_by_rank", {})
            )
            all_writers_terminal = False
            direct_join_work = state.pop("direct_writer_join_work", None)
            writers_already_joined = direct_join_work is not None
            try:
                while True:
                    polled = self._wait_checkpoint_actor_work(
                        (
                            direct_join_work
                            if writers_already_joined
                            else self.actor.poll_async_checkpoint()
                        ),
                        state,
                        label=(
                            "DCP direct join"
                            if writers_already_joined
                            else "DCP status poll"
                        ),
                        control_only=not writers_already_joined,
                    )
                    self._validate_checkpoint_actor_statuses(
                        polled,
                        expected_count=expected_count,
                        expected_step=expected_step,
                    )
                    for failure in self._checkpoint_actor_failures(polled):
                        writer_failures_by_rank.setdefault(
                            int(failure["rank"]), failure
                        )
                    all_writers_terminal = all(
                        status.get("done") is True for status in polled
                    )
                    if all_writers_terminal:
                        break
                    if writers_already_joined:
                        raise RuntimeError(
                            "direct asynchronous checkpoint join returned "
                            "non-terminal writer state"
                        )
                    if not wait and not writer_failures_by_rank:
                        return
                    remaining = self._checkpoint_pipeline_remaining(state)
                    time.sleep(
                        min(
                            float(
                                self.cfg.runner.async_checkpoint.get(
                                    "driver_poll_seconds", 1
                                )
                            ),
                            remaining,
                        )
                    )
                statuses = polled
                if not writers_already_joined:
                    statuses = self._wait_checkpoint_actor_work(
                        self.actor.wait_async_checkpoint(),
                        state,
                        label="DCP join",
                        control_only=True,
                    )
                self._validate_checkpoint_actor_statuses(
                    statuses,
                    expected_count=expected_count,
                    expected_step=expected_step,
                )
            except BaseException as primary_error:
                # Never issue a second wait/close RPC after a control timeout.
                # If any writer is still active, destroying its process group is
                # unsafe because peer ranks may still be using it. This is a
                # terminal run failure, so actor/job teardown owns that cleanup.
                self._checkpoint_pipeline = None
                teardown_note = None
                if not all_writers_terminal:
                    teardown_note = (
                        "not all asynchronous checkpoint writers reached a "
                        "terminal state; no wait/close RPC was issued and "
                        "actor/job teardown must release active writer handles"
                    )
                elif isinstance(primary_error, TimeoutError):
                    teardown_note = (
                        "the terminal-writer join RPC timed out; no duplicate "
                        "wait/close RPC was issued and actor/job teardown must "
                        "release any unclosed writer handles"
                    )

                if writer_failures_by_rank:
                    writer_error = self._checkpoint_actor_failure_error(
                        list(writer_failures_by_rank.values()),
                        expected_step=expected_step,
                    )
                    self._annotate_cleanup_failure(
                        writer_error,
                        primary_error,
                        cleanup_label="checkpoint writer terminalization",
                    )
                    if teardown_note and hasattr(writer_error, "add_note"):
                        writer_error.add_note(teardown_note)
                    raise writer_error from None
                if teardown_note and hasattr(primary_error, "add_note"):
                    primary_error.add_note(teardown_note)
                raise

            for failure in self._checkpoint_actor_failures(statuses):
                writer_failures_by_rank.setdefault(int(failure["rank"]), failure)
            failures = list(writer_failures_by_rank.values())
            if failures:
                self._checkpoint_pipeline = None
                raise self._checkpoint_actor_failure_error(
                    failures,
                    expected_step=expected_step,
                )
            try:
                self._validate_checkpoint_actor_statuses(
                    statuses,
                    expected_count=expected_count,
                    expected_step=expected_step,
                    expected_status="written",
                )
            except BaseException:
                self._checkpoint_pipeline = None
                raise
            try:
                self._launch_checkpoint_finalizer(state)
            except BaseException as primary_error:
                export_ref = self._checkpoint_export_ref
                if export_ref is None:
                    self._checkpoint_pipeline = None
                else:
                    state["stage"] = "finalizing_exporting"
                    try:
                        self._cancel_checkpoint_finalizer(
                            export_ref,
                            primary_error,
                            graceful=False,
                        )
                    except BaseException as cleanup_error:
                        state[
                            "finalizer_cancel_deferred_to_job_teardown"
                        ] = True
                        self._annotate_cleanup_failure(
                            primary_error,
                            cleanup_error,
                            cleanup_label="checkpoint finalizer cancellation",
                        )
                    else:
                        self._checkpoint_export_ref = None
                        self._checkpoint_pipeline = None
                raise
        if state["stage"] == "finalizing_exporting":
            if self._checkpoint_export_ref is None:
                self._checkpoint_pipeline = None
                raise RuntimeError("checkpoint export state lost its Ray reference")
            import ray

            def poll_finalizer(timeout: float) -> list[Any]:
                try:
                    ready, _ = ray.wait(
                        [self._checkpoint_export_ref],
                        num_returns=1,
                        timeout=timeout,
                    )
                except BaseException as primary_error:
                    export_ref = self._checkpoint_export_ref
                    try:
                        self._cancel_checkpoint_finalizer(
                            export_ref,
                            primary_error,
                            graceful=False,
                        )
                    except BaseException as cleanup_error:
                        state[
                            "finalizer_cancel_deferred_to_job_teardown"
                        ] = True
                        self._annotate_cleanup_failure(
                            primary_error,
                            cleanup_error,
                            cleanup_label="checkpoint finalizer cancellation",
                        )
                    else:
                        self._checkpoint_export_ref = None
                        self._checkpoint_pipeline = None
                    raise
                return ready

            while True:
                # A completed finalizer must be reaped even if the absolute
                # pipeline deadline elapsed while the driver was busy elsewhere.
                ready = poll_finalizer(0)
                if ready:
                    break
                try:
                    remaining = self._checkpoint_pipeline_remaining(state)
                except TimeoutError as primary_error:
                    export_ref = self._checkpoint_export_ref
                    try:
                        self._cancel_checkpoint_finalizer(
                            export_ref,
                            primary_error,
                            graceful=True,
                        )
                    except BaseException as cleanup_error:
                        state[
                            "finalizer_cancel_deferred_to_job_teardown"
                        ] = True
                        self._annotate_cleanup_failure(
                            primary_error,
                            cleanup_error,
                            cleanup_label="checkpoint finalizer cancellation",
                        )
                    else:
                        self._checkpoint_export_ref = None
                        self._checkpoint_pipeline = None
                    raise
                if not wait:
                    return
                ready = poll_finalizer(
                    min(
                        float(
                            self.cfg.runner.async_checkpoint.get(
                                "driver_poll_seconds", 1
                            )
                        ),
                        remaining,
                    )
                )
                if ready:
                    break
            try:
                receipt = ray.get(ready[0])
                if (
                    "legacy_policy_checkpoint" in receipt
                    and "eval_weights" in receipt
                ):
                    self.logger.info(
                        "Direct S3 DCP, independent eval weights, and legacy "
                        "policy checkpoint completed: "
                        f"{receipt['dcp']['complete_uri']}, "
                        f"{receipt['eval_weights']['complete_uri']}, and "
                        f"{receipt['legacy_policy_checkpoint']['complete_uri']} "
                        f"({receipt['eval_weights']['key_count']} keys)."
                    )
                elif "legacy_policy_checkpoint" in receipt:
                    self.logger.info(
                        "Direct S3 DCP and legacy policy checkpoint completed: "
                        f"{receipt['dcp']['complete_uri']} and "
                        f"{receipt['legacy_policy_checkpoint']['complete_uri']} "
                        f"({receipt['legacy_policy_checkpoint']['key_count']} keys)."
                    )
                elif "policy_configs" in receipt:
                    self.logger.info(
                        "Direct S3 DCP, independent eval weights, and policy "
                        "configs completed: "
                        f"{receipt['dcp']['complete_uri']}, "
                        f"{receipt['eval_weights']['complete_uri']}, and "
                        f"{receipt['policy_configs']['complete_uri']} "
                        f"({receipt['eval_weights']['key_count']} keys)."
                    )
                else:
                    self.logger.info(
                        "Direct S3 DCP and independent eval weights completed: "
                        f"{receipt['dcp']['complete_uri']} and "
                        f"{receipt['eval_weights']['complete_uri']} "
                        f"({receipt['eval_weights']['key_count']} keys)."
                    )
            finally:
                self._checkpoint_export_ref = None
                self._checkpoint_pipeline = None

    def _save_checkpoint(self):
        self.logger.info(f"Saving checkpoint at step {self.global_step}.")
        if self._async_checkpoint_enabled():
            self._start_async_checkpoint()
            return
        base_output_dir = self._checkpoint_output_dir()
        remote_checkpoint = is_s3_checkpoint_uri(base_output_dir)
        if remote_checkpoint:
            require_empty_s3_checkpoint_prefix(base_output_dir)
            actor_save_path = join_checkpoint_path(base_output_dir, "actor")
        else:
            actor_save_path = os.path.join(base_output_dir, "actor")
            os.makedirs(actor_save_path, exist_ok=True)
        self._save_task2_fd10000_checkpoint_contract(base_output_dir)
        self.actor.save_checkpoint(actor_save_path, self.global_step).wait()
        self._save_init_state_dataset_queue(base_output_dir)
        if remote_checkpoint:
            expected_shards = int(
                self.cfg.runner.get("checkpoint_expected_dcp_shards", 0)
            )
            receipt = finalize_s3_checkpoint(
                base_output_dir,
                global_step=self.global_step,
                expected_dcp_shards=expected_shards,
            )
            self.logger.info(
                "Direct S3 checkpoint completed: "
                f"{receipt['complete_uri']} ({receipt['dcp_shards']} DCP shards)."
            )
        else:
            self._write_save_complete_marker(base_output_dir)

    def _start_async_checkpoint(self) -> None:
        self._advance_checkpoint_pipeline(wait=True)
        if self._checkpoint_pipeline is not None:
            raise RuntimeError("previous checkpoint pipeline did not drain")

        checkpoint_uri = self._checkpoint_output_dir()
        eval_weights_uri = self._eval_weights_output_dir()
        policy_configs_uri = self._policy_configs_output_dir()
        legacy_policy_checkpoint_uri = self._legacy_policy_checkpoint_output_dir()
        require_empty_s3_checkpoint_prefix(checkpoint_uri)
        if eval_weights_uri is not None:
            require_empty_s3_checkpoint_prefix(eval_weights_uri)
        if policy_configs_uri is not None:
            require_empty_s3_checkpoint_prefix(policy_configs_uri)
        if legacy_policy_checkpoint_uri is not None:
            require_empty_s3_checkpoint_prefix(legacy_policy_checkpoint_uri)
        if eval_weights_uri is None and legacy_policy_checkpoint_uri is None:
            raise ValueError(
                "async checkpoints require eval-weight or legacy policy output"
            )
        if eval_weights_uri is None and policy_configs_uri is not None:
            raise ValueError("policy config export requires eval-weight output")
        expected_dcp_shards = int(
            self.cfg.runner.get("checkpoint_expected_dcp_shards", 0)
        )
        if expected_dcp_shards <= 0:
            raise ValueError("checkpoint_expected_dcp_shards must be positive")

        pipeline_timeout_seconds = float(
            self.cfg.runner.async_checkpoint.get(
                "pipeline_timeout_seconds", 3600
            )
        )
        if pipeline_timeout_seconds <= 0:
            raise ValueError("async checkpoint pipeline timeout must be positive")
        state = {
            "checkpoint_uri": checkpoint_uri,
            "expected_dcp_shards": expected_dcp_shards,
            "global_step": self.global_step,
            "stage": "staging",
            "deadline_monotonic": time.monotonic() + pipeline_timeout_seconds,
        }
        if eval_weights_uri is not None:
            state["eval_weights_uri"] = eval_weights_uri
        if policy_configs_uri is not None:
            state["policy_configs_uri"] = policy_configs_uri
        if legacy_policy_checkpoint_uri is not None:
            state["legacy_policy_checkpoint_uri"] = legacy_policy_checkpoint_uri
        self._checkpoint_pipeline = state
        try:
            self._save_task2_fd10000_checkpoint_contract(checkpoint_uri)
            self._save_init_state_dataset_queue(checkpoint_uri)
            actor_save_path = join_checkpoint_path(checkpoint_uri, "actor")
            statuses = self._wait_checkpoint_actor_work(
                self.actor.start_async_checkpoint(
                    actor_save_path,
                    self.global_step,
                    prevalidated_empty=True,
                ),
                state,
                label="snapshot staging",
            )
            self._validate_checkpoint_actor_statuses(
                statuses,
                expected_count=expected_dcp_shards,
                expected_step=self.global_step,
            )
        except BaseException as staging_error:
            if hasattr(staging_error, "add_note"):
                staging_error.add_note(
                    "checkpoint staging RPC did not return a complete status set; "
                    "no wait/close RPC was issued and actor/job teardown owns any "
                    "active writer handles"
                )
            self._checkpoint_pipeline = None
            raise

        actor_failures_by_rank = {}
        for status in statuses:
            actor_status = status.get("status")
            if actor_status == "staged":
                if status.get("active") is not True or status.get("done") is not False:
                    self._checkpoint_pipeline = None
                    raise RuntimeError(
                        "asynchronous checkpoint staged status is inconsistent"
                    )
            elif actor_status == "failed":
                if (
                    not isinstance(status.get("active"), bool)
                    or not isinstance(status.get("done"), bool)
                ):
                    self._checkpoint_pipeline = None
                    raise RuntimeError(
                        "asynchronous checkpoint failed status is inconsistent"
                    )
                actor_failures_by_rank[int(status["rank"])] = status
            else:
                self._checkpoint_pipeline = None
                raise RuntimeError(
                    "asynchronous checkpoint staging returned an invalid status: "
                    f"{actor_status}"
                )

        state["actor_failures_by_rank"] = actor_failures_by_rank
        state["stage"] = "dcp"
        if actor_failures_by_rank:
            self._advance_checkpoint_pipeline(wait=True)
            raise AssertionError("failed checkpoint staging unexpectedly completed")
        self.logger.info(
            "Immutable DCP snapshot staged; joining direct S3 writers before "
            f"training resumes: {checkpoint_uri}"
        )
        # Do not defer the next actor control RPC across a multi-hour Task2
        # rollout.  A writer thread that has finished publishing its S3 object
        # can otherwise starve the actor mailbox before the delayed status poll.
        # The isolated finalizer remains asynchronous after every writer has
        # been joined and its per-checkpoint process group has been released.
        state["direct_writer_join_work"] = self.actor.wait_async_checkpoint()
        self._advance_checkpoint_pipeline(wait=False)

    def _write_save_complete_marker(self, checkpoint_dir: str) -> None:
        marker = Path(checkpoint_dir) / "SAVE_COMPLETE"
        if marker.exists() or marker.is_symlink():
            raise FileExistsError(f"checkpoint completion marker exists: {marker}")
        payload = {"schema_version": 1, "step": self.global_step}
        temporary = marker.with_name(f".{marker.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, marker)
            directory = os.open(marker.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _task2_contract_sha256(value: Any) -> str:
        return hashlib.sha256(
            json.dumps(
                value,
                allow_nan=False,
                ensure_ascii=True,
                separators=(",", ":"),
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

    def _collect_task2_fd10000_frozen_reports(
        self,
        contract_cfg: dict[str, Any] | DictConfig,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if (
            self._task2_frozen_report_cache_step == self.global_step
            and self._task2_frozen_report_cache is not None
        ):
            return self._task2_frozen_report_cache
        reports = self.env.task2_imagined_frozen_report().wait()
        expected_ranks = int(contract_cfg.get("expected_env_ranks", 8))
        if not isinstance(reports, list) or len(reports) != expected_ranks:
            raise RuntimeError("Task2 frozen-runtime report count differs")
        if not all(isinstance(report, dict) for report in reports):
            raise RuntimeError("Task2 frozen-runtime reports must be JSON objects")
        reports = sorted(reports, key=lambda report: report.get("rank", -1))
        if [report.get("rank") for report in reports] != list(range(expected_ranks)):
            raise RuntimeError("Task2 frozen-runtime ranks are incomplete or duplicated")

        expected_task = {
            "language_cache_id": 2,
            "prompt": "pick up the black bowl from table center and place it on the plate",
            "task_id": 2,
            "task_name": (
                "libero_sim/"
                "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"
            ),
        }
        configured_action_contract = contract_cfg.get("action_contract")
        if OmegaConf.is_config(configured_action_contract):
            configured_action_contract = OmegaConf.to_container(
                configured_action_contract, resolve=True
            )
        if not isinstance(configured_action_contract, dict):
            raise RuntimeError("Task2 configured action contract is missing")
        fd_fingerprints = []
        rm_reference = None
        immutable_reference = None
        for report in reports:
            if (
                report.get("status") != "frozen_verified"
                or report.get("world_size") != expected_ranks
                or report.get("stage_id") != 0
                or report.get("task") != expected_task
                or report.get("action_contract") != configured_action_contract
            ):
                raise RuntimeError(
                    "Task2 frozen-runtime geometry, task, or action contract differs"
                )
            fd = report.get("fd")
            rm = report.get("reward_model")
            if (
                not isinstance(fd, dict)
                or fd.get("frozen") is not True
                or fd.get("optimizer_created") is not False
                or not isinstance(rm, dict)
                or rm.get("frozen") is not True
                or rm.get("optimizer_created") is not False
                or rm.get("experimental") is not True
                or rm.get("candidate_status") != "candidate_not_promoted"
            ):
                raise RuntimeError("Task2 FD/RM frozen or candidate identity differs")
            if (
                fd.get("artifact", {}).get("checkpoint_uri")
                != str(contract_cfg.get("fd_uri"))
                or fd.get("artifact", {}).get("sha256")
                != str(contract_cfg.get("fd_manifest_sha256"))
                or rm.get("artifact", {}).get("checkpoint_uri")
                != str(contract_cfg.get("reward_model_uri"))
                or rm.get("artifact", {}).get("sha256")
                != str(contract_cfg.get("reward_model_sha256"))
            ):
                raise RuntimeError("Task2 FD/RM loaded artifact differs from contract")
            configured_solver = contract_cfg.get("fd_solver")
            if OmegaConf.is_config(configured_solver):
                configured_solver = OmegaConf.to_container(
                    configured_solver, resolve=True
                )
            if (
                configured_solver != _TASK2_FD_EULER4_SOLVER
                or fd.get("solver") != _TASK2_FD_EULER4_SOLVER
            ):
                raise RuntimeError("Task2 FD historical Euler4 solver identity differs")
            fd_fingerprint = fd.get("fingerprint")
            rm_fingerprint = rm.get("fingerprint")
            if not isinstance(fd_fingerprint, dict) or not isinstance(
                rm_fingerprint, dict
            ):
                raise RuntimeError("Task2 FD/RM fingerprint is missing")
            fd_fingerprints.append(
                {
                    "fingerprint": fd_fingerprint,
                    "rank": report["rank"],
                    "sha256": self._task2_contract_sha256(fd_fingerprint),
                }
            )
            if rm_reference is None:
                rm_reference = rm
            elif rm != rm_reference:
                raise RuntimeError("Task2 replicated RM identity differs across ranks")
            immutable = {
                "action_contract": report.get("action_contract"),
                "fd_without_fingerprint": {
                    key: value for key, value in fd.items() if key != "fingerprint"
                },
                "frame_contract": report.get("frame_contract"),
                "reset_artifact": report.get("reset_artifact"),
                "task": report.get("task"),
            }
            if immutable_reference is None:
                immutable_reference = immutable
            elif immutable != immutable_reference:
                raise RuntimeError("Task2 frozen runtime contract differs across ranks")
            diagnostics = report.get("diagnostics")
            runtime_solver = (
                diagnostics.get("fd_solver_runtime")
                if isinstance(diagnostics, dict)
                else None
            )
            if not isinstance(runtime_solver, dict):
                raise RuntimeError("Task2 FD Euler4 runtime receipt is missing")
            chunks = runtime_solver.get("action_chunks")
            forwards = runtime_solver.get("model_forward_calls")
            static_solver = {
                key: value
                for key, value in runtime_solver.items()
                if key not in {"action_chunks", "model_forward_calls"}
            }
            if (
                static_solver != _TASK2_FD_EULER4_SOLVER
                or type(chunks) is not int
                or chunks < 0
                or forwards != chunks * 4
            ):
                raise RuntimeError("Task2 FD Euler4 runtime counter differs")
            if self.global_step > 0:
                repeat = (
                    diagnostics.get("rm_repeat_consistency")
                    if isinstance(diagnostics, dict)
                    else None
                )
                if (
                    not isinstance(diagnostics, dict)
                    or diagnostics.get("startup_canary_passed") is not True
                    or not isinstance(repeat, dict)
                    or repeat.get("consistent") is not True
                    or repeat.get("window_count") != 45
                ):
                    raise RuntimeError("Task2 Policy-FD-RM startup canary did not pass")

        fd_manifest = {
            "algorithm": "sha256",
            "coverage": "all_fd_rank_local_full_state_fingerprints",
            "rank_local_fingerprints": fd_fingerprints,
            "world_size": expected_ranks,
        }
        fd_manifest["sha256"] = self._task2_contract_sha256(fd_manifest)
        if rm_reference is None or immutable_reference is None:
            raise AssertionError("Task2 frozen-runtime reports unexpectedly empty")
        result = reports, {
            "fd": fd_manifest,
            "reward_model": rm_reference,
            **immutable_reference,
        }
        self._task2_frozen_report_cache_step = self.global_step
        self._task2_frozen_report_cache = result
        return result

    def _save_task2_fd10000_checkpoint_contract(self, checkpoint_dir: str) -> None:
        contract_cfg = self.cfg.runner.get(
            "task2_fd10000_imagined_checkpoint_contract", {}
        )
        if not bool(contract_cfg.get("enabled", False)):
            return
        configured = OmegaConf.to_container(contract_cfg, resolve=True)
        if not isinstance(configured, dict):
            raise RuntimeError("Task2 checkpoint contract must resolve to an object")
        paired = bool(self.cfg.runner.get("task2_paired", {}).get("enabled", False))
        endpoint = int(self.cfg.runner.task2_paired.get("expected_rounds", 100)) if paired else 200
        expected_checkpoints = list(range(0, endpoint + 1, 1 if paired else 10))
        expected_evaluations = list(self.cfg.runner.task2_paired.get("evaluation_steps", range(0, endpoint + 1, 10))) if paired else list(range(0, endpoint + 1, 10))
        expected_audits = [] if paired else [0, 100, 200]
        if (
            configured.get("checkpoint_steps") != expected_checkpoints
            or configured.get("simulator_evaluation_steps") != expected_evaluations
            or configured.get("closed_loop_evaluation_steps") != expected_evaluations
            or configured.get("paired_audit_steps") != expected_audits
            or configured.get("max_steps") != endpoint
            or int(self.cfg.runner.max_steps) != endpoint
            or self.global_step not in expected_checkpoints
        ):
            raise RuntimeError("Task2 checkpoint/evaluation schedule differs")
        expected_fd_uri = "s3://GearHome/release/INPUT_REQUIRED"
        expected_fd_manifest = "8fc3cf643c671c6f403f1939874c27cdb6c6fc18baf3be84d8b706b3380fe039"
        if paired:
            from dreamrl_cosmos3.task2_wm_comparison.contracts import CHECKPOINTS

            identity = CHECKPOINTS[str(self.cfg.runner.task2_paired.arm)]
            expected_fd_uri, expected_fd_manifest = identity["uri"], identity["manifest_sha256"]
        sha_keys = (
            "cosmos_tree_sha256",
            "rlinf_tree_sha256",
            "policy_initializer_manifest_sha256",
            "fd_manifest_sha256",
            "reward_model_sha256",
        )
        for key in sha_keys:
            value = configured.get(key)
            if (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value)
            ):
                raise RuntimeError(f"Task2 checkpoint contract {key} is invalid")
        if (
            configured.get("policy_initializer_uri")
            != str(self.cfg.actor.model.model_path)
            or configured.get("policy_initializer_manifest_sha256")
            != str(self.cfg.runner.fresh_initialization_gate.get("initial_state_dict_manifest_sha256", ""))
            or configured.get("fd_uri") != expected_fd_uri
            or configured.get("fd_manifest_sha256") != expected_fd_manifest
            or configured.get("reward_model_sha256")
            != "87e63ed6c5dc46c3a06f1738435ff3d64a02531193dad2d37d34bb5d9f24b439"
            or configured.get("reward_model_threshold") != 0.869612455368042
            or configured.get("reward_model_top_k") != 2
            or configured.get("terminal_success_reward") != 5.0
            or configured.get("candidate_status") != "candidate_not_promoted"
            or configured.get("policy_initializer_uri") == configured.get("fd_uri")
            or configured.get("fd_solver") != _TASK2_FD_EULER4_SOLVER
        ):
            raise RuntimeError("Task2 Policy/FD/RM identity separation differs")

        config_provenance = getattr(
            self, "_task2_config_provenance", None
        )
        if config_provenance is None:
            config_provenance = _task2_fd10000_config_provenance(self.cfg)
            self._task2_config_provenance = config_provenance
        if config_provenance is None:
            raise RuntimeError("Task2 formal config provenance is missing")

        _reports, frozen_runtime = self._collect_task2_fd10000_frozen_reports(
            contract_cfg
        )
        payload = {
            "checkpoint_schedule": {
                "closed_loop_evaluation_steps": expected_evaluations,
                "paired_audit_steps": expected_audits,
                "simulator_evaluation_steps": expected_evaluations,
                "steps": expected_checkpoints,
            },
            "format": "cosmos3_edge_task2_fd10000_imagined_grpo_checkpoint",
            "format_version": 1,
            "frozen_runtime": frozen_runtime,
            "global_step": self.global_step,
            "optimizer_scope": "policy_only",
            "optimizer_sub_step": self.global_step * 3,
            "policy_initialization": {
                "fresh_grpo": True,
                "global_step_at_initialization": 0,
                "manifest_sha256": configured["policy_initializer_manifest_sha256"],
                "model_weights_only": True,

                "uri": configured["policy_initializer_uri"],
            },
            "replay_state": {
                "action_chain": "full_64d_retained_in_on_policy_replay",
                "checkpoint_boundary": "empty_after_optimizer_update",
                "initial_state_queue": "init_state_dataset_queue.json",
                "resume_semantics": "start_next_on_policy_rollout",
            },
            "rng_state": "stored_in_actor_dcp",
            "run_id": configured["run_id"],
            "scheduler_state": "stored_in_actor_dcp",
            "source": {
                **config_provenance,
                "cosmos_tree_sha256": configured["cosmos_tree_sha256"],
                "rlinf_tree_sha256": configured["rlinf_tree_sha256"],
            },
            "status": "step_boundary_complete",
        }
        if paired:
            from rlinf.utils.task2_paired_recovery import state_digest

            ranks = self.actor.paired_checkpoint_probe().wait()
            payload["paired_resume_state"] = {
                "global_step": self.global_step,
                "rank_state_sha256": state_digest(ranks),
                "queue_state_sha256": state_digest(self._init_state_dataset_queue.state_dict()),
                # AdamW param-group betas are tuples; compare the exact JSON
                # representation written to S3 without mutating live state.
                "ranks": json.loads(json.dumps(ranks)),
            }
        if is_s3_checkpoint_uri(checkpoint_dir):
            uri = join_checkpoint_path(
                checkpoint_dir, TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME
            )
            write_s3_json_exclusive(uri, payload)
            if read_s3_json(uri) != payload:
                raise RuntimeError("Task2 checkpoint contract S3 readback differs")
            return
        path = Path(checkpoint_dir) / TASK2_FD10000_IMAGINED_GRPO_CONTRACT_NAME
        self._write_json_no_clobber(path, payload)

    def _save_init_state_dataset_queue(self, checkpoint_dir: str) -> None:
        if self._init_state_dataset_queue is None:
            return
        remote_checkpoint = is_s3_checkpoint_uri(checkpoint_dir)
        state_path = (
            join_checkpoint_path(checkpoint_dir, "init_state_dataset_queue.json")
            if remote_checkpoint
            else Path(checkpoint_dir) / "init_state_dataset_queue.json"
        )
        payload = {
            "global_step": self.global_step,
            "queue": self._init_state_dataset_queue.state_dict(),
        }
        if remote_checkpoint:
            write_s3_json_exclusive(state_path, payload)
            return
        if state_path.exists():
            raise FileExistsError(f"queue checkpoint already exists: {state_path}")
        temporary_path = state_path.with_name(
            f".{state_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            with temporary_path.open("x", encoding="utf-8") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, state_path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()

    def _save_eval_snapshot(self):
        if self._async_checkpoint_enabled():
            raise RuntimeError(
                "async checkpoint runs cannot use synchronous eval snapshots"
            )
        self.logger.info(f"Saving evaluation snapshot at step {self.global_step}.")
        base_output_dir = self._checkpoint_output_dir()
        if is_s3_checkpoint_uri(base_output_dir):
            require_empty_s3_checkpoint_prefix(base_output_dir)
            actor_save_path = join_checkpoint_path(base_output_dir, "actor")
        else:
            actor_save_path = os.path.join(base_output_dir, "actor")
            os.makedirs(actor_save_path, exist_ok=True)
        self.actor.save_model_weights(actor_save_path).wait()

    def set_max_steps(self):
        self.num_steps_per_epoch = 1
        self.max_steps = self.num_steps_per_epoch * self.cfg.runner.max_epochs

        if (max_steps := self.cfg.runner.get("max_steps", -1)) >= 0:
            self.max_steps = min(self.max_steps, max_steps)

    @property
    def epoch(self):
        return self.global_step // self.num_steps_per_epoch
