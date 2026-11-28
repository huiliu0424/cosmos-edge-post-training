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
import gc
import hashlib
import json
import os
import shutil
import tarfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.algorithms.registry import calculate_adv_and_returns
from rlinf.data.embodied_io_struct import (
    ChunkStepResult,
    EmbodiedRolloutResult,
    EnvOutput,
    RolloutResult,
    Trajectory,
    convert_trajectories_to_batch,
)
from rlinf.envs import get_env_cls
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.utils import get_env_attr
from rlinf.envs.wrappers import RecordVideo
from rlinf.scheduler import Channel, Cluster, CommMapper, Worker
from rlinf.utils.checkpoint_storage import validate_s3_eval_weights
from rlinf.utils.cosmos3_libero_results import (
    COSMOS3_LIBERO_SPATIAL_SCREEN_INIT_STATE_IDS,
    COSMOS3_LIBERO_SPATIAL_TASK4_NAME,
    COSMOS3_LIBERO_SPATIAL_TASKS,
    cosmos3_live_eval_sync_receipt_path,
    is_cosmos3_libero_spatial_exact500_eval_config,
    is_cosmos3_libero_spatial_screen_eval_config,
    is_cosmos3_libero_spatial_task4_eval_config,
    validate_cosmos3_live_eval_sync_receipt,
    validate_local_cosmos3_eval_weights,
    write_cosmos3_spatial_exact500_result_completion,
    write_cosmos3_task4_result_completion,
)
from rlinf.utils.cosmos3_task2_results import (
    COSMOS3_LIBERO_SPATIAL_TASK2_NAME,
    is_cosmos3_libero_spatial_task2_eval_config,
    write_cosmos3_task2_result_completion,
)
from rlinf.utils.distributed import masked_stats, normalize_from_stats
from rlinf.utils.dreamdojo_results import write_dreamdojo_results
from rlinf.utils.metric_utils import compute_split_num
from rlinf.utils.n2_libero_results import (
    LIBERO_SPATIAL_TASKS,
    is_n2_libero_spatial_parity_config,
    n2_libero_spatial_expected_tasks,
    write_raw_results,
)
from rlinf.utils.nested_dict_process import (
    clone_nested_to_cpu,
    copy_dict_tensor,
    split_dict_to_chunk,
    update_nested_cfg,
)
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.utils import (
    clear_memory,
    flatten_embodied_batch,
    pack_batch,
    preprocess_embodied_batch,
)
from rlinf.workers.env.history_manager import HistoryManager

_COLLECTION_PUBLISH_ROOTS = (
    Path("/data"),
    Path("/data"),
    Path("/mnt/amlfs-03/shared/datasets/dreamdojo_shared/n2_eval"),
)

_TASK2_CANONICAL_INITIAL_STATES = 50


def task2_exact50_rank_wave_ids(
    rank: int, wave: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the standalone exact50 contiguous state route for one rank/wave."""
    if type(rank) is not int or rank not in range(8):
        raise ValueError("Task2 exact50 rank must be in [0, 7]")
    if type(wave) is not int or wave not in range(2):
        raise ValueError("Task2 exact50 wave must be in [0, 1]")
    rank_pool = np.array_split(
        np.arange(_TASK2_CANONICAL_INITIAL_STATES, dtype=np.int64), 8
    )[rank]
    selected = rank_pool[wave * 4 : (wave + 1) * 4]
    valid = np.arange(4, dtype=np.int64) < len(selected)
    canonical_ids = np.full(4, 49, dtype=np.int64)
    canonical_ids[valid] = selected
    return canonical_ids, valid


def _is_approved_collection_publish_dir(publish_dir: Path) -> bool:
    return any(root in publish_dir.parents for root in _COLLECTION_PUBLISH_ROOTS)


def task2_imagined_fd_action_batch(
    forward_inputs: Mapping[str, Any],
    rollout_actions: torch.Tensor,
    *,
    model_type: str,
    num_action_chunks: int,
    action_dim: int,
    policy: str | None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Build FD raw10 and the exact LIBERO7 actions from one rollout chunk."""

    if not isinstance(forward_inputs, Mapping):
        raise TypeError("Task2 imagined forward_inputs must be a mapping")
    action_chain = forward_inputs.get("action_chain")
    if not isinstance(action_chain, torch.Tensor):
        raise TypeError("Task2 imagined rollout omitted tensor action_chain")
    if (
        action_chain.ndim != 4
        or action_chain.shape[0] <= 0
        or action_chain.shape[1] <= 0
        or tuple(action_chain.shape[2:]) != (16, 64)
    ):
        raise ValueError(
            "Task2 imagined action_chain must have shape [B,K,16,64], "
            f"got {tuple(action_chain.shape)}"
        )
    if not action_chain.is_floating_point():
        raise TypeError("Task2 imagined action_chain must be floating point")
    if not bool(torch.isfinite(action_chain).all()):
        raise ValueError("Task2 imagined action_chain must be finite")
    if not isinstance(rollout_actions, torch.Tensor):
        raise TypeError("Task2 rollout actions must be a tensor")
    if (
        rollout_actions.ndim != 3
        or rollout_actions.shape[0] != action_chain.shape[0]
        or tuple(rollout_actions.shape[1:]) != (16, 7)
    ):
        raise ValueError(
            "Task2 rollout actions must have shape [B,16,7] matching the replay "
            f"batch, got {tuple(rollout_actions.shape)}"
        )
    if not rollout_actions.is_floating_point():
        raise TypeError("Task2 rollout actions must be floating point")
    if not bool(torch.isfinite(rollout_actions).all()):
        raise ValueError("Task2 rollout actions must be finite")
    if int(num_action_chunks) != 16 or int(action_dim) != 7:
        raise ValueError("Task2 LIBERO execution requires 16 actions with 7 DOF")

    # prepare_actions_for_libero mutates its ndarray input.  Convert a private
    # copy so neither rollout_result.actions nor the 64D replay chain can change.
    raw_libero7 = (
        rollout_actions.detach()
        .to(device="cpu", dtype=torch.float32)
        .contiguous()
        .numpy()
        .copy()
    )
    executed_libero7 = prepare_actions(
        raw_chunk_actions=raw_libero7,
        env_type="libero",
        model_type=model_type,
        num_action_chunks=num_action_chunks,
        action_dim=action_dim,
        policy=policy,
    )
    executed_libero7 = np.ascontiguousarray(executed_libero7, dtype=np.float32)
    if executed_libero7.shape != (action_chain.shape[0], 16, 7):
        raise RuntimeError("Task2 executed LIBERO action shape differs")
    if not np.isfinite(executed_libero7).all():
        raise RuntimeError("Task2 executed LIBERO actions must be finite")
    if not np.all(np.isin(executed_libero7[..., 6], (-1.0, 1.0))):
        raise RuntimeError("Task2 executed LIBERO gripper must be exact -1/+1")
    from dreamrl_cosmos3.edge_imagined_task2 import fd_action_from_rollout

    fd_action_raw10 = fd_action_from_rollout(
        {"action_chain": action_chain},
        executed_libero_action=torch.from_numpy(executed_libero7),
    )
    return fd_action_raw10, executed_libero7


def task2_standalone_exact50_reset_seeds(
    simulator_seed: int, valid: np.ndarray
) -> np.ndarray:
    """Reproduce standalone exact50's four-lane reset seed identity."""
    if (
        not isinstance(simulator_seed, (int, np.integer))
        or isinstance(simulator_seed, (bool, np.bool_))
        or int(simulator_seed) < 0
    ):
        raise ValueError("Task2 paired simulator seed must be non-negative")
    valid = np.asarray(valid)
    if valid.shape != (4,) or valid.dtype != np.bool_:
        raise ValueError("Task2 paired validity mask must contain four booleans")
    valid_count = int(valid.sum())
    if valid_count not in {2, 3, 4} or not np.array_equal(
        valid, np.arange(4) < valid_count
    ):
        raise ValueError("Task2 paired validity mask must be a 2-4 lane prefix")
    base_seed = int(simulator_seed) * valid_count
    return base_seed + np.arange(4, dtype=np.int64)


def _task2_paired_view_metrics(
    real: np.ndarray, imagined: np.ndarray
) -> dict[str, float | int]:
    """Compute frame-wise RGB PSNR and standard windowed SSIM."""
    from skimage.metrics import structural_similarity

    expected = (240, 256, 256, 3)
    if (
        real.shape != expected
        or imagined.shape != expected
        or real.dtype != np.uint8
        or imagined.dtype != np.uint8
    ):
        raise ValueError("Task2 paired views must be uint8 [240,256,256,3]")
    difference = real.astype(np.float64) - imagined.astype(np.float64)
    mse = np.mean(np.square(difference), axis=(1, 2, 3))
    exact = mse == 0
    finite_psnr = 10.0 * np.log10((255.0 * 255.0) / mse[~exact])
    ssim_values = np.asarray(
        [
            structural_similarity(
                real[index],
                imagined[index],
                channel_axis=2,
                data_range=255,
            )
            for index in range(240)
        ],
        dtype=np.float64,
    )
    if not np.isfinite(ssim_values).all() or not np.isfinite(finite_psnr).all():
        raise RuntimeError("Task2 paired visual metric is non-finite")
    if finite_psnr.size == 0:
        raise RuntimeError(
            "Task2 paired FD and simulator videos unexpectedly match bitwise"
        )
    return {
        "exact_match_frames": int(exact.sum()),
        "finite_psnr_frames": int((~exact).sum()),
        "psnr_finite_mean": float(finite_psnr.mean()),
        "ssim_mean": float(ssim_values.mean()),
    }


def _task2_action_statistics(actions: np.ndarray) -> dict[str, Any]:
    values = np.asarray(actions)
    if values.ndim != 2 or values.shape[0] != 240 or values.shape[1] not in {7, 10}:
        raise ValueError("Task2 A/B actions must have shape [240,7] or [240,10]")
    if values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("Task2 A/B actions must be finite float32")
    numeric = values.astype(np.float64)
    return {
        "abs_max": float(np.abs(numeric).max()),
        "dtype": "float32",
        "max_per_dim": numeric.max(axis=0).tolist(),
        "mean_per_dim": numeric.mean(axis=0).tolist(),
        "min_per_dim": numeric.min(axis=0).tolist(),
        "sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "shape": list(values.shape),
        "std_per_dim": numeric.std(axis=0).tolist(),
    }


def _write_task2_ab_video(
    path: Path,
    front: np.ndarray,
    wrist: np.ndarray,
) -> dict[str, Any]:
    expected = (240, 256, 256, 3)
    if (
        front.shape != expected
        or wrist.shape != expected
        or front.dtype != np.uint8
        or wrist.dtype != np.uint8
    ):
        raise ValueError("Task2 A/B views must be uint8 [240,256,256,3]")
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    import av

    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = 512
        stream.height = 256
        stream.pix_fmt = "yuv420p"
        for front_frame, wrist_frame in zip(front, wrist, strict=True):
            combined = np.ascontiguousarray(
                np.concatenate((front_frame, wrist_frame), axis=1)
            )
            frame = av.VideoFrame.from_ndarray(combined, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    data = path.read_bytes()
    return {
        "camera_order": ["front_left", "wrist_right"],
        "filename": path.name,
        "fps": 20,
        "frame_count": 240,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


def _write_task2_fd_action_coordinate_ab_evidence(
    *,
    fixed_open_loop: Mapping[str, Any],
    fixed_raw10: np.ndarray,
    full_action_chain: np.ndarray,
    initial_front: np.ndarray,
    initial_wrist: np.ndarray,
    old_model10: np.ndarray,
    old_open_loop: Mapping[str, Any],
    executed_libero7: np.ndarray,
) -> Path:
    run_id = os.environ.get("RUN_ID", "")
    local_root_value = os.environ.get("TASK2_FD10000_LOCAL_ROOT", "")
    run_owner_id = os.environ.get("COSMOS3_GRPO_RUN_OWNER_ID", "")
    artifact_root_value = os.environ.get("COSMOS3_GRPO_ARTIFACT_ROOT", "")
    if not all((run_id, local_root_value, run_owner_id, artifact_root_value)):
        raise RuntimeError("Task2 A/B evidence requires sealed run identity")
    local_root = Path(local_root_value).resolve()
    artifact_root = Path(artifact_root_value).resolve()
    if run_id != run_owner_id or local_root != artifact_root:
        raise RuntimeError("Task2 A/B evidence run identity differs")
    array_contracts = {
        "executed_libero7": (executed_libero7, (8, 240, 7), np.float32),
        "fixed_raw10": (fixed_raw10, (8, 240, 10), np.float32),
        "full_action_chain": (
            full_action_chain,
            (8, 15, 5, 16, 64),
            np.float32,
        ),
        "initial_front": (initial_front, (8, 256, 256, 3), np.uint8),
        "initial_wrist": (initial_wrist, (8, 256, 256, 3), np.uint8),
        "old_model10": (old_model10, (8, 240, 10), np.float32),
    }
    for name, (value, shape, dtype) in array_contracts.items():
        observed = np.asarray(value)
        if observed.shape != shape or observed.dtype != dtype:
            raise ValueError(
                f"Task2 A/B {name} must have dtype {dtype} and shape {shape}"
            )
        if np.issubdtype(dtype, np.floating) and not np.isfinite(observed).all():
            raise ValueError(f"Task2 A/B {name} contains non-finite values")
    if not np.all(
        (executed_libero7[..., 6] == -1.0)
        | (executed_libero7[..., 6] == 1.0)
    ):
        raise ValueError("Task2 A/B executed gripper must use exact -1/+1")
    if not np.array_equal(fixed_raw10[..., 9], executed_libero7[..., 6]):
        raise RuntimeError("Task2 A/B fixed raw10 gripper differs from executed action")
    expected_old_model10 = full_action_chain[:, :, -1, :, :10].reshape(
        8, 240, 10
    )
    if not np.array_equal(old_model10, expected_old_model10):
        raise RuntimeError("Task2 A/B old path is not the model-space negative control")
    output = local_root / "preflight/fd_action_coordinate_ab"
    output.mkdir(parents=True, exist_ok=False)

    fixed_front = np.asarray(fixed_open_loop["front"])[0]
    fixed_wrist = np.asarray(fixed_open_loop["wrist"])[0]
    old_front = np.asarray(old_open_loop["front"])[0]
    old_wrist = np.asarray(old_open_loop["wrist"])[0]
    fixed_video = _write_task2_ab_video(
        output / "fixed_canonical_raw_rot6d10.mp4", fixed_front, fixed_wrist
    )
    old_video = _write_task2_ab_video(
        output / "old_normalized_model10_as_raw_rot6d10.mp4", old_front, old_wrist
    )

    arrays_path = output / "CURRENT_X0_ACTIONS_AB.npz"
    np.savez_compressed(
        arrays_path,
        executed_libero7=np.ascontiguousarray(executed_libero7[0]),
        fixed_raw_rot6d10=np.ascontiguousarray(fixed_raw10[0]),
        full_model_space_action_chain=np.ascontiguousarray(full_action_chain[0]),
        initial_front=np.ascontiguousarray(initial_front[0]),
        initial_wrist=np.ascontiguousarray(initial_wrist[0]),
        old_normalized_model10=np.ascontiguousarray(old_model10[0]),
    )
    arrays_data = arrays_path.read_bytes()

    def rm_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
        windows = torch.as_tensor(result["rm_window_scores"]).float().cpu()[0]
        top = torch.as_tensor(result["rm_top_scores"]).float().cpu()[0]
        score = float(torch.as_tensor(result["rm_episode_score"])[0].item())
        binary = bool(torch.as_tensor(result["binary_trigger"])[0].item())
        if tuple(windows.shape) != (45,) or tuple(top.shape) != (2,):
            raise RuntimeError("Task2 A/B RM windows/top2 geometry differs")
        if not torch.equal(torch.topk(windows, 2).values, top):
            raise RuntimeError("Task2 A/B RM top2 differs from its 45 windows")
        if float(top.mean().item()) != score:
            raise RuntimeError("Task2 A/B RM score differs from top2 mean")
        if binary != (score >= 0.869612455368042):
            raise RuntimeError("Task2 A/B RM binary differs from fixed threshold")
        return {
            "binary_prediction": binary,
            "episode_score": score,
            "threshold": 0.869612455368042,
            "top2": top.tolist(),
            "window_count": 45,
            "window_scores": windows.tolist(),
        }

    receipt = {
        "action_contract": {
            "fixed": "executed_libero7->_axisangle7_to_rot6d10 canonical_raw_rot6d10",
            "full_64d_chain_role": "grpo_logprob_replay_only_unchanged",
            "old_negative_control": "quantile_rot_model_space_final_chain_first10_as_raw_rot6d10",
        },
        "actions": {
            "executed_libero7": _task2_action_statistics(executed_libero7[0]),
            "fixed_raw_rot6d10": _task2_action_statistics(fixed_raw10[0]),
            "old_normalized_model10": _task2_action_statistics(old_model10[0]),
        },
        "arrays": {
            "filename": arrays_path.name,
            "sha256": hashlib.sha256(arrays_data).hexdigest(),
            "size": len(arrays_data),
        },
        "fixed_path": {
            "rm": rm_evidence(fixed_open_loop),
            "technical_status": "PASSED_ACTION_COORDINATE_CONTRACT",
            "video": fixed_video,
        },
        "format": "task2_fd_action_coordinate_ab_evidence",
        "format_version": 1,
        "historical_fixed_action_exact50": {
            "rerun": False,
            "status": "USER_WAIVED_PROTOCOL_DEVIATION",
            "technical_gate_status": "FAILED_NOT_PASSED",
        },
        "old_path": {
            "rm": rm_evidence(old_open_loop),
            "technical_status": "FAILED_ACTION_COORDINATE_CONTRACT_NEGATIVE_CONTROL",
            "video": old_video,
        },
        "run_id": run_id,
        "status": "complete_fixed_raw10_vs_known_incorrect_negative_control",
    }
    if receipt["actions"]["fixed_raw_rot6d10"]["sha256"] == receipt[
        "actions"
    ]["old_normalized_model10"]["sha256"]:
        raise RuntimeError("Task2 A/B fixed and old action representations are identical")
    receipt_data = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()
    receipt_path = output / "FD_ACTION_COORDINATE_AB_EVIDENCE.json"
    with receipt_path.open("xb") as handle:
        handle.write(receipt_data)
        handle.flush()
        os.fsync(handle.fileno())
    return receipt_path


class EnvWorker(Worker):
    def __init__(self, cfg: DictConfig):
        Worker.__init__(self)

        self.cfg = cfg
        self.train_video_cnt = 0
        self.eval_video_cnt = 0
        self.should_stop = False

        self.env_list = []
        self.eval_env_list = []

        self.last_obs_list = []
        self.last_intervened_info_list = []
        self._prefetched_train_bootstrap: list[EnvOutput] | None = None
        self._task2_imagined_startup_canary_complete = False
        self._component_placement = HybridComponentPlacement(cfg, Cluster())

        self.collect_transitions = self.cfg.rollout.get("collect_transitions", False)
        self.collect_prev_infos = self.cfg.rollout.get("collect_prev_infos", True)
        self.stage_num = self.cfg.rollout.pipeline_stage_num
        group_diagnostic_cfg = self.cfg.runner.get("group_diagnostic", {})
        queue_cfg = self.cfg.runner.get("init_state_dataset_queue", {})
        self._init_state_dataset_queue_enabled = bool(queue_cfg.get("enabled", False))
        self._group_diagnostic_enabled = bool(
            group_diagnostic_cfg.get("enabled", False)
            or (
                self._init_state_dataset_queue_enabled
                and self.cfg.algorithm.get("adv_type") == "grpo"
            )
        )
        self._group_diagnostic_rollout_attempt = 0
        self._refill_priority_task_ids: tuple[int, ...] = ()

        self.reward_mode = self.cfg.get("reward", {}).get("reward_mode", "per_step")
        self.history_reward_assign = self.cfg.get("reward", {}).get(
            "history_reward_assign", False
        )
        self.use_reward_model = self.cfg.get("reward", {}).get(
            "use_reward_model", False
        )
        self.use_realworld_reward = self.cfg.get("reward", {}).get(
            "standalone_realworld", False
        )
        self.use_external_reward_model = (
            self.use_reward_model and not self.use_realworld_reward
        )
        self.env_infos_reward_keys = ("success", "episode", "final_info")
        if self.use_external_reward_model:
            self.reward_weight = self.cfg.reward.get("reward_weight", 1.0)
            self.env_reward_weight = self.cfg.reward.get("env_reward_weight", 0.0)

        # Env configurations
        self.use_training_pipeline = self.cfg.runner.get("use_training_pipeline", False)
        self.only_eval = getattr(self.cfg.runner, "only_eval", False)
        self.model_cfg = (
            self.cfg.rollout.model if self.only_eval else self.cfg.actor.model
        )
        train_env_cfg = self.cfg.env.get("train", None)
        eval_env_cfg = self.cfg.env.get("eval", None)
        self.enable_train = not self.only_eval and train_env_cfg is not None
        self.enable_eval = (
            self.cfg.runner.get("val_check_interval", -1) > 0 or self.only_eval
        )
        self.rollout_epoch = (
            train_env_cfg.rollout_epoch if train_env_cfg is not None else 1
        )
        self.eval_rollout_epoch = eval_env_cfg.rollout_epoch if self.enable_eval else 1

        self.train_enable_offload = (
            train_env_cfg.get("enable_offload", False)
            if train_env_cfg is not None
            else False
        )
        self.eval_enable_offload = (
            eval_env_cfg.get("enable_offload", False)
            if eval_env_cfg is not None
            else False
        )
        if self.enable_train:
            self.train_num_envs_per_stage = (
                self.cfg.env.train.total_num_envs // self._world_size // self.stage_num
            )
            self.train_batch_size = self.cfg.env.train.total_num_envs // self.stage_num
        if self.enable_eval:
            self.eval_num_envs_per_stage = (
                self.cfg.env.eval.total_num_envs // self._world_size // self.stage_num
            )
            self.eval_batch_size = self.cfg.env.eval.total_num_envs // self.stage_num
        self.n_train_chunk_steps = 0
        self.policy_control_horizon = int(
            self.model_cfg.get(
                "policy_control_horizon", self.model_cfg.num_action_chunks
            )
        )
        if not 1 <= self.policy_control_horizon <= int(
            self.model_cfg.num_action_chunks
        ):
            raise ValueError(
                "actor.model.policy_control_horizon must be between one and "
                "num_action_chunks"
            )
        if self.enable_train:
            self.n_train_chunk_steps = (
                self.cfg.env.train.max_steps_per_rollout_epoch
                // self.model_cfg.num_action_chunks
            )
        self.n_eval_chunk_steps = 0
        if self.enable_eval:
            self.n_eval_chunk_steps = (
                self.cfg.env.eval.max_steps_per_rollout_epoch
                // self.model_cfg.num_action_chunks
            )
        self.actor_split_num = (
            1 if not self.enable_train else self.get_actor_split_num()
        )
        if self.use_training_pipeline and self.enable_train:
            self._init_pipeline_params()

        if self.enable_train:
            self.train_prev_done: list[torch.Tensor] = [
                torch.zeros(self.train_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]
        if self.enable_eval:
            self.eval_prev_done: list[torch.Tensor] = [
                torch.zeros(self.eval_num_envs_per_stage, dtype=torch.bool)
                for _ in range(self.stage_num)
            ]
        self.env_decoupled_mode = self.cfg.runner.get("enable_decoupled_mode", False)

        if self.env_decoupled_mode:
            # Init the batch_router for env decoupled mode
            # The batch_router is a dictionary that maps the tag to the list of batch_index.
            self.batch_router = {}
            assert self._component_placement.get_world_size(
                "env"
            ) >= self._component_placement.get_world_size("rollout"), (
                "the world size of env must be greater than the world size of rollout in env_decoupled_mode"
            )

    def init_worker(self):
        # This is a barrier to ensure all envs' initial setup upon import is done
        # Essential for RealWorld env to ensure initial ROS node setup is done
        self.broadcast(
            True,
            groups=[(self._group_name, list(range(self._world_size)))],
        )

        self.update_env_cfg()

        if self.enable_train:
            train_env_cls = get_env_cls(self.cfg.env.train.env_type, self.cfg.env.train)
            self.env_list = self._setup_env_and_wrappers(
                env_cls=train_env_cls,
                env_cfg=self.cfg.env.train,
                num_envs_per_stage=self.train_num_envs_per_stage,
            )
            if self.train_enable_offload:
                assert all(hasattr(env, "offload") for env in self.env_list), (
                    "train envs must have an offload method to enable offload!"
                )

        if self.enable_eval:
            eval_env_cls = get_env_cls(self.cfg.env.eval.env_type, self.cfg.env.eval)
            self.eval_env_list = self._setup_env_and_wrappers(
                env_cls=eval_env_cls,
                env_cfg=self.cfg.env.eval,
                num_envs_per_stage=self.eval_num_envs_per_stage,
            )
            if self.eval_enable_offload:
                assert all(hasattr(env, "offload") for env in self.eval_env_list), (
                    "eval envs must have an offload method to enable offload!"
                )

        if self.enable_train:
            if self.reward_mode == "history_buffer":
                self.train_history_managers = [
                    HistoryManager(self.cfg.reward, self.train_num_envs_per_stage)
                    for _ in range(self.stage_num)
                ]
                self.history_lengths = [{} for _ in range(self.stage_num)]

        self._init_env()

    def close_envs(self) -> int:
        """Drain data writers and close every environment owned by this worker."""
        envs = [*self.env_list, *self.eval_env_list]
        for env in envs:
            env.close()
        self.env_list = []
        self.eval_env_list = []
        return len(envs)

    def task2_imagined_frozen_report(self) -> dict[str, Any]:
        """Return fresh full-state FD/RM fingerprints for checkpoint sealing."""

        train_cfg = self.cfg.env.get("train", None)
        if (
            train_cfg is None
            or train_cfg.get("env_type") != "cosmos3_edge_imagined_task2"
        ):
            raise RuntimeError("Task2 frozen report requires the imagined environment")
        if int(self.stage_num) != 1 or len(self.env_list) != 1:
            raise RuntimeError("Task2 imagined run requires one environment stage")
        reporter = get_env_attr(self.env_list[0], "task2_imagined_frozen_report")
        if not callable(reporter):
            raise TypeError("Task2 imagined environment omitted frozen report API")
        report = reporter()
        if not isinstance(report, Mapping):
            raise TypeError("Task2 imagined environment returned a non-mapping report")
        result = {
            **dict(report),
            "rank": int(self._rank),
            "stage_id": 0,
            "world_size": int(self._world_size),
        }
        json.dumps(result, allow_nan=False, sort_keys=True)
        return result

    def _run_task2_imagined_startup_canary(self) -> list[dict[str, Any]]:
        if self.cfg.env.train.env_type != "cosmos3_edge_imagined_task2":
            return []
        if self._task2_imagined_startup_canary_complete:
            return []
        canary_cfg = self.cfg.env.train.get("startup_canary", {})
        required = {
            "enabled": True,
            "require_first_fd_chunk": True,
            "require_repeat_rm_score": True,
        }
        for name, expected in required.items():
            if canary_cfg.get(name) is not expected:
                raise RuntimeError(
                    f"Task2 imagined startup_canary.{name} must be {expected}"
                )
        reports = []
        for stage_id, env in enumerate(self.env_list):
            verifier = get_env_attr(env, "verify_task2_rm_repeat_consistency")
            if not callable(verifier):
                raise TypeError(
                    f"Task2 imagined stage {stage_id} omitted RM repeat verifier"
                )
            report = verifier()
            if not isinstance(report, Mapping) or report.get("consistent") is not True:
                raise RuntimeError(
                    f"Task2 imagined stage {stage_id} RM repeat canary failed"
                )
            reports.append(dict(report))
        if len(reports) != int(self.stage_num):
            raise RuntimeError("Task2 imagined startup canary missed an environment stage")
        self._task2_imagined_startup_canary_complete = True
        return reports

    def replay_panda_paired_captures(
        self,
        *,
        dataset_dir: str | Path,
        capture_manifest: list[Mapping[str, Any]],
        expected_policy_version: int,
        output_root: str | Path,
        protocol_canary_episode_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        """Replay this rank's exact-500 Panda captures through its DreamDojo env."""
        from scripts.n2_rl.run_panda_paired_wm_rm_audit import (
            ACTION_DIM,
            EPISODE_COUNT,
            FRAME_COUNT,
            IMAGE_SHAPE,
            INIT_STATES_PER_TASK,
            TASK_COUNT,
            VIDEO_FPS,
            load_capture_manifest_record,
            replay_captured_actions,
            validate_capture_reset_identity,
            validate_paired_replica_identity,
        )

        if self._world_size != 32:
            raise ValueError(
                f"paired DreamDojo replay requires world_size=32, got {self._world_size}"
            )
        if not 0 <= self._rank < self._world_size:
            raise ValueError(f"invalid EnvWorker rank {self._rank}")
        if len(self.env_list) != 1:
            raise ValueError("paired DreamDojo replay requires exactly one env")
        env = self.env_list[0]
        if get_env_attr(env, "num_envs") != 1:
            raise ValueError("paired DreamDojo replay requires env num_envs=1")
        for method_name in ("set_rollout_reset_state_id", "reset", "chunk_step"):
            if not callable(get_env_attr(env, method_name)):
                raise TypeError(
                    f"paired DreamDojo replay env is missing {method_name}()"
                )
        if (
            isinstance(expected_policy_version, bool)
            or not isinstance(expected_policy_version, (int, np.integer))
            or int(expected_policy_version) < 0
        ):
            raise ValueError("expected_policy_version must be a nonnegative integer")
        expected_policy_version = int(expected_policy_version)
        if (
            not isinstance(capture_manifest, list)
            or len(capture_manifest) != EPISODE_COUNT
        ):
            raise ValueError(
                f"paired capture manifest must contain exactly {EPISODE_COUNT} records"
            )

        required_fields = {
            "actions",
            "episode_index",
            "fifo_entry",
            "first_success_step",
            "front_video",
            "init_state_id",
            "policy_rng_replica_id",
            "policy_version",
            "real_success",
            "replica",
            "reset_state_id",
            "task_id",
            "task_name",
            "wrist_video",
            "x0_front",
            "x0_wrist",
        }
        records_by_episode: dict[int, dict[str, Any]] = {}
        identities: set[tuple[int, int]] = set()
        video_paths: set[str] = set()
        for record in capture_manifest:
            if not isinstance(record, Mapping):
                raise TypeError("paired capture manifest rows must be mappings")
            missing = required_fields.difference(record)
            if missing:
                raise ValueError(
                    f"paired capture manifest row is missing {sorted(missing)}"
                )
            integer_fields = (
                "episode_index",
                "task_id",
                "init_state_id",
                "reset_state_id",
                "fifo_entry",
                "replica",
                "policy_version",
            )
            if any(
                isinstance(record[name], bool)
                or not isinstance(record[name], (int, np.integer))
                for name in integer_fields
            ):
                raise TypeError("paired capture identity fields must be integers")
            episode_index = int(record["episode_index"])
            task_id = int(record["task_id"])
            init_state_id = int(record["init_state_id"])
            reset_state_id = int(record["reset_state_id"])
            identity = (task_id, init_state_id)
            if not 0 <= episode_index < EPISODE_COUNT:
                raise ValueError(
                    f"invalid paired capture episode_index {episode_index}"
                )
            if (
                not 0 <= task_id < TASK_COUNT
                or not 0 <= init_state_id < INIT_STATES_PER_TASK
            ):
                raise ValueError(
                    f"invalid paired capture task/init identity {identity}"
                )
            expected_reset_state_id = task_id * INIT_STATES_PER_TASK + init_state_id
            if (
                reset_state_id != expected_reset_state_id
                or int(record["fifo_entry"]) != expected_reset_state_id
            ):
                raise ValueError(
                    f"paired capture identity is inconsistent for {identity}"
                )
            validate_paired_replica_identity(record, identity=identity)
            if int(record["policy_version"]) != expected_policy_version:
                raise ValueError(
                    f"paired capture {identity} has the wrong policy_version"
                )
            task_name = record["task_name"]
            if not isinstance(task_name, str) or not task_name.strip():
                raise ValueError(f"paired capture {identity} has an empty task_name")
            if not isinstance(record["real_success"], bool):
                raise TypeError(
                    f"paired capture {identity} real_success must be boolean"
                )
            first_success_step = record["first_success_step"]
            if first_success_step is not None and (
                isinstance(first_success_step, bool)
                or not isinstance(first_success_step, (int, np.integer))
                or not 1 <= int(first_success_step) <= FRAME_COUNT
            ):
                raise ValueError(
                    f"paired capture {identity} has invalid first_success_step"
                )
            if bool(record["real_success"]) != (first_success_step is not None):
                raise ValueError(
                    f"paired capture {identity} real_success does not match first_success_step"
                )
            for reference_name in ("x0_front", "x0_wrist", "actions"):
                reference = record[reference_name]
                suffix = f"::{reference_name}"
                if not isinstance(reference, str) or not reference.endswith(suffix):
                    raise ValueError(
                        f"paired capture {identity} has invalid {reference_name} reference"
                    )
                relative = Path(reference[: -len(suffix)])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"paired capture {identity} {reference_name} escapes the dataset"
                    )
            for video_name in ("front_video", "wrist_video"):
                video_path = record[video_name]
                if not isinstance(video_path, str) or not video_path:
                    raise ValueError(
                        f"paired capture {identity} has an empty {video_name}"
                    )
                relative = Path(video_path)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"paired capture {identity} {video_name} escapes the dataset"
                    )
                normalized = relative.as_posix()
                if normalized in video_paths:
                    raise ValueError(
                        f"duplicate paired capture video path {normalized}"
                    )
                video_paths.add(normalized)
            if episode_index in records_by_episode:
                raise ValueError(
                    f"duplicate paired capture episode_index {episode_index}"
                )
            if identity in identities:
                raise ValueError(
                    f"duplicate paired capture task/init identity {identity}"
                )
            records_by_episode[episode_index] = dict(record)
            identities.add(identity)

        expected_episodes = set(range(EPISODE_COUNT))
        if set(records_by_episode) != expected_episodes:
            raise ValueError("paired capture episode indices must be exactly 0..499")
        expected_identities = {
            (task_id, init_state_id)
            for task_id in range(TASK_COUNT)
            for init_state_id in range(INIT_STATES_PER_TASK)
        }
        if identities != expected_identities:
            raise ValueError("paired capture task/init panel is not exact500")

        if protocol_canary_episode_indices is None:
            selected_episode_indices = list(
                range(self._rank, EPISODE_COUNT, self._world_size)
            )
            expected_rank_count = (
                16 if self._rank < EPISODE_COUNT % self._world_size else 15
            )
        else:
            if protocol_canary_episode_indices != [0, 32]:
                raise ValueError(
                    "paired protocol canary episode indices must be exactly [0, 32]"
                )
            selected_episode_indices = [
                episode_index
                for episode_index in protocol_canary_episode_indices
                if episode_index % self._world_size == self._rank
            ]
            expected_rank_count = 2 if self._rank == 0 else 0
        if len(selected_episode_indices) != expected_rank_count:
            raise AssertionError("paired capture rank shard has the wrong cardinality")

        dataset_root = Path(dataset_dir).resolve(strict=True)
        if not dataset_root.is_dir():
            raise NotADirectoryError(dataset_root)
        requested_output_root = Path(output_root)
        if not requested_output_root.is_absolute():
            raise ValueError(
                "paired WM output_root must be an absolute node-local path"
            )
        resolved_output_root = requested_output_root.resolve(strict=False)
        local_tmp = Path("/tmp").resolve(strict=True)
        if (
            resolved_output_root == local_tmp
            or local_tmp not in resolved_output_root.parents
        ):
            raise ValueError("paired WM output_root must be below node-local /tmp")

        cluster_node_rank = int(self._cluster_node_rank)
        if cluster_node_rank < 0:
            raise ValueError("EnvWorker cluster_node_rank must be nonnegative")
        import ray

        node_id = str(ray.get_runtime_context().get_node_id())
        if len(node_id) != 56 or any(
            character not in "0123456789abcdef" for character in node_id
        ):
            raise RuntimeError(f"EnvWorker has an invalid Ray node_id: {node_id!r}")

        resolved_output_root.mkdir(parents=True, exist_ok=True)
        rank_dir = resolved_output_root / f"rank_{self._rank:05d}"
        rank_dir.mkdir(exist_ok=False)
        output_records: list[dict[str, Any]] = []
        for replay_sequence_index, episode_index in enumerate(selected_episode_indices):
            record = records_by_episode[episode_index]
            capture = load_capture_manifest_record(
                dataset_root,
                record,
                expected_policy_version=expected_policy_version,
            )
            reset_mapping_episode_index = validate_capture_reset_identity(env, capture)
            replay = replay_captured_actions(env, capture)
            replay_identity = (
                int(replay.episode_index),
                int(replay.task_id),
                int(replay.init_state_id),
                int(replay.reset_state_id),
            )
            expected_identity = (
                episode_index,
                int(record["task_id"]),
                int(record["init_state_id"]),
                int(record["reset_state_id"]),
            )
            if replay_identity != expected_identity:
                raise ValueError(
                    f"DreamDojo replay returned the wrong identity: {replay_identity}"
                )
            front = np.asarray(replay.front)
            wrist = np.asarray(replay.wrist)
            actions = np.asarray(replay.actions)
            expected_video_shape = (FRAME_COUNT, *IMAGE_SHAPE)
            if (
                front.shape != expected_video_shape
                or wrist.shape != expected_video_shape
                or front.dtype != np.uint8
                or wrist.dtype != np.uint8
            ):
                raise ValueError(
                    "DreamDojo replay must return uint8 front/wrist x1..x240"
                )
            if (
                actions.shape != (FRAME_COUNT, ACTION_DIM)
                or actions.dtype != np.float32
                or not np.isfinite(actions).all()
            ):
                raise ValueError(
                    "DreamDojo replay actions must be finite float32 240x7"
                )
            real_x0_front = np.ascontiguousarray(capture.x0_front)
            real_x0_wrist = np.ascontiguousarray(capture.x0_wrist)
            wm_x0_front = np.ascontiguousarray(replay.initial_front)
            wm_x0_wrist = np.ascontiguousarray(replay.initial_wrist)
            if not np.array_equal(real_x0_front, wm_x0_front) or not np.array_equal(
                real_x0_wrist, wm_x0_wrist
            ):
                raise ValueError(
                    "paired replay DreamDojo x0 differs from lossless capture x0"
                )
            real_front_sha256 = hashlib.sha256(real_x0_front.tobytes()).hexdigest()
            real_wrist_sha256 = hashlib.sha256(real_x0_wrist.tobytes()).hexdigest()
            wm_front_sha256 = hashlib.sha256(wm_x0_front.tobytes()).hexdigest()
            wm_wrist_sha256 = hashlib.sha256(wm_x0_wrist.tobytes()).hexdigest()
            actions_sha256 = hashlib.sha256(
                np.ascontiguousarray(actions).tobytes()
            ).hexdigest()

            episode_dir = rank_dir / f"episode_{episode_index:06d}"
            episode_dir.mkdir(exist_ok=False)
            sidecar_path = episode_dir / "wm_trajectory.npz"
            relative_sidecar = sidecar_path.relative_to(resolved_output_root).as_posix()
            with sidecar_path.open("xb") as handle:
                np.savez(
                    handle,
                    front=front,
                    wrist=wrist,
                    actions=actions,
                    wm_x0_front=wm_x0_front,
                    wm_x0_wrist=wm_x0_wrist,
                )
                handle.flush()
                os.fsync(handle.fileno())
            metadata_path = episode_dir / "metadata.json"
            relative_metadata = metadata_path.relative_to(
                resolved_output_root
            ).as_posix()
            metadata = {
                "format": "panda_paired_wm_trajectory",
                "format_version": 1,
                "episode_index": episode_index,
                "task_id": int(record["task_id"]),
                "init_state_id": int(record["init_state_id"]),
                "reset_state_id": int(record["reset_state_id"]),
                "fifo_entry": int(record["fifo_entry"]),
                "replica": int(record["replica"]),
                "policy_version": expected_policy_version,
                "task_prompt": capture.task_prompt,
                "real_success": capture.real_success,
                "first_success_step": capture.first_success_step,
                "reset_mapping_episode_index": int(reset_mapping_episode_index),
                "worker_rank": int(self._rank),
                "cluster_node_rank": cluster_node_rank,
                "node_id": node_id,
                "video_fps": VIDEO_FPS,
                "front": {"shape": list(front.shape), "dtype": str(front.dtype)},
                "wrist": {"shape": list(wrist.shape), "dtype": str(wrist.dtype)},
                "actions": {
                    "shape": list(actions.shape),
                    "dtype": str(actions.dtype),
                    "sha256": actions_sha256,
                },
                "x0_front": {
                    "reference": record["x0_front"],
                    "shape": list(real_x0_front.shape),
                    "dtype": str(real_x0_front.dtype),
                    "sha256": real_front_sha256,
                },
                "x0_wrist": {
                    "reference": record["x0_wrist"],
                    "shape": list(real_x0_wrist.shape),
                    "dtype": str(real_x0_wrist.dtype),
                    "sha256": real_wrist_sha256,
                },
                "wm_x0_front": {
                    "shape": list(wm_x0_front.shape),
                    "dtype": str(wm_x0_front.dtype),
                    "sha256": wm_front_sha256,
                },
                "wm_x0_wrist": {
                    "shape": list(wm_x0_wrist.shape),
                    "dtype": str(wm_x0_wrist.dtype),
                    "sha256": wm_wrist_sha256,
                },
                "paired_x0_pixel_identical": True,
                "wm_sidecar": relative_sidecar,
            }
            with metadata_path.open("x", encoding="utf-8") as handle:
                json.dump(metadata, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            output_records.append(
                {
                    **record,
                    "task_prompt": capture.task_prompt,
                    "worker_rank": int(self._rank),
                    "cluster_node_rank": cluster_node_rank,
                    "node_id": node_id,
                    "reset_mapping_episode_index": int(reset_mapping_episode_index),
                    "real_x0_front_sha256": real_front_sha256,
                    "real_x0_wrist_sha256": real_wrist_sha256,
                    "wm_x0_front_sha256": wm_front_sha256,
                    "wm_x0_wrist_sha256": wm_wrist_sha256,
                    "actions_sha256": actions_sha256,
                    "wm_sidecar": relative_sidecar,
                    "wm_metadata": relative_metadata,
                    "paired_replay_protocol": {
                        "action_chunk_count": 15,
                        "action_chunk_shape": [16, 7],
                        "actions_dtype": "float32",
                        "actions_shape": [240, 7],
                        "front_shape": [240, 256, 256, 3],
                        "masked_policy_state_zero_after_reset": True,
                        "real_frame_alignment": "post_action",
                        "replay_sequence_index": replay_sequence_index,
                        "reset_before_replay": True,
                        "terminal_actions_identical": True,
                        "trajectory_frame_range": "x1..x240",
                        "wrist_shape": [240, 256, 256, 3],
                        "x0_pixel_identical": True,
                    },
                }
            )

        manifest_path = rank_dir / "rank_manifest.json"
        manifest = {
            "format": "panda_paired_wm_rank",
            "format_version": 1,
            "worker_rank": int(self._rank),
            "cluster_node_rank": cluster_node_rank,
            "node_id": node_id,
            "world_size": int(self._world_size),
            "protocol_canary_episode_indices": protocol_canary_episode_indices,
            "wm_root": str(resolved_output_root),
            "record_count": len(output_records),
            "records": output_records,
            "manifest_path": str(manifest_path),
        }
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        return manifest

    def publish_data_collection_shard(self) -> dict[str, Any] | None:
        """Publish this rank's closed node-local collection as one AMLFS archive."""
        env_cfg = self.cfg.env.get("eval")
        collection = env_cfg.get("data_collection") if env_cfg is not None else None
        if collection is None or not collection.get("enabled", False):
            return None
        publish_dir_value = collection.get("publish_dir")
        if publish_dir_value is None:
            return None

        local_root = Path(collection.save_dir).resolve(strict=True)
        if local_root != Path("/tmp") and Path("/tmp") not in local_root.parents:
            raise RuntimeError(f"collection source is not node-local: {local_root}")
        source = (local_root / f"rank_{self._rank}").resolve(strict=True)
        if source.parent != local_root or not source.is_dir():
            raise RuntimeError(f"missing collection shard for rank {self._rank}")

        publish_dir = Path(publish_dir_value).resolve(strict=True)
        if not _is_approved_collection_publish_dir(publish_dir):
            raise RuntimeError(
                f"collection publish path is not approved: {publish_dir}"
            )

        local_archive = local_root / f"rank_{self._rank:05d}.tar"
        if local_archive.exists():
            raise FileExistsError(local_archive)
        with tarfile.open(local_archive, mode="x") as archive:
            archive.add(source, arcname=source.name, recursive=True)

        destination = publish_dir / local_archive.name
        partial = publish_dir / f".{local_archive.name}.partial-{os.getpid()}"
        if destination.exists() or partial.exists():
            raise FileExistsError(destination if destination.exists() else partial)
        try:
            with (
                local_archive.open("rb") as source_stream,
                partial.open("xb") as output,
            ):
                shutil.copyfileobj(source_stream, output, length=16 * 1024 * 1024)
                output.flush()
                os.fsync(output.fileno())
            if destination.exists():
                raise FileExistsError(destination)
            partial.rename(destination)
        finally:
            partial.unlink(missing_ok=True)
            local_archive.unlink(missing_ok=True)
        return {
            "archive": str(destination),
            "bytes": destination.stat().st_size,
            "rank": self._rank,
        }

    def update_env_cfg(self):
        if self.enable_train:
            # train env
            train_override_cfgs = self.cfg.env.train.get("override_cfgs", None)
            if train_override_cfgs is not None:
                assert len(train_override_cfgs) > self._rank, (
                    f"{len(train_override_cfgs)=} > {self._rank=}"
                )

                general_train_override_cfg = OmegaConf.to_container(
                    self.cfg.env.train.get("override_cfg", {}), resolve=True
                )
                override_cfg = OmegaConf.to_container(
                    train_override_cfgs[self._rank], resolve=True
                ).copy()

                base_cfg = {}
                base_cfg = update_nested_cfg(base_cfg, general_train_override_cfg)
                base_cfg = update_nested_cfg(base_cfg, override_cfg)
                setattr(self.cfg.env.train, "override_cfg", OmegaConf.create(base_cfg))
            self._inject_realworld_reward_cfg(self.cfg.env.train)
        if self.enable_eval:
            eval_override_cfgs = self.cfg.env.eval.get("override_cfgs", None)
            if eval_override_cfgs is not None:
                assert len(eval_override_cfgs) > self._rank, (
                    f"{len(eval_override_cfgs)=} > {self._rank=}"
                )

                general_eval_override_cfg = OmegaConf.to_container(
                    self.cfg.env.eval.get("override_cfg", {}), resolve=True
                )
                eval_override_cfg = OmegaConf.to_container(
                    eval_override_cfgs[self._rank], resolve=True
                ).copy()
                base_eval_cfg = {}
                base_eval_cfg = update_nested_cfg(
                    base_eval_cfg, general_eval_override_cfg
                )
                base_eval_cfg = update_nested_cfg(base_eval_cfg, eval_override_cfg)
                setattr(
                    self.cfg.env.eval, "override_cfg", OmegaConf.create(base_eval_cfg)
                )
            self._inject_realworld_reward_cfg(self.cfg.env.eval)

    def _init_pipeline_params(self):
        actor_ws = self._component_placement.get_world_size("actor")
        logical_env_ws = self._world_size * self.stage_num
        self.shuffle_rollout = self.cfg.algorithm.get("shuffle_rollout", True)
        self.pipeline_stage_actor_splits = [
            CommMapper.get_dst_ranks(
                batch_size=self.cfg.env.train.total_num_envs,
                src_world_size=logical_env_ws,
                dst_world_size=actor_ws,
                src_rank=self._rank * self.stage_num + stage_id,
            )
            for stage_id in range(self.stage_num)
        ]
        local_actor_ranks = {
            actor_rank
            for actor_splits in self.pipeline_stage_actor_splits
            for actor_rank, _ in actor_splits
        }
        self.pipeline_actor_env_ranks = {
            actor_rank: sorted(
                {
                    logical_src_rank // self.stage_num
                    for logical_src_rank, _ in CommMapper.get_src_ranks(
                        batch_size=self.cfg.env.train.total_num_envs,
                        src_world_size=logical_env_ws,
                        dst_world_size=actor_ws,
                        dst_rank=actor_rank,
                    )
                }
            )
            for actor_rank in range(actor_ws)
        }
        self.pipeline_actor_keys = {
            actor_rank: CommMapper.build_channel_key(
                actor_rank, actor_rank, "pipeline_actor"
            )
            for actor_rank in local_actor_ranks
        }
        if self.shuffle_rollout:
            self.shuffle_generators = {
                actor_rank: torch.Generator().manual_seed(
                    self.cfg.actor.seed + actor_rank + self._rank * actor_ws
                )
                for actor_rank in local_actor_ranks
            }

    def _inject_realworld_reward_cfg(self, env_cfg: DictConfig):
        if not (self.use_reward_model and self.use_realworld_reward):
            return
        if env_cfg.env_type != "realworld":
            return

        reward_placements = self._component_placement.get_strategy(
            "reward"
        ).get_placement(Cluster())
        assert len(reward_placements) > 0, (
            "Reward placement must contain at least one worker."
        )
        reward_placement = reward_placements[0]
        reward_hardware_ranks = self._component_placement.get_hardware_ranks("reward")
        assert len(reward_hardware_ranks) > 0, (
            "Reward placement must contain at least one hardware rank."
        )

        override_cfg = OmegaConf.to_container(
            env_cfg.get("override_cfg", {}), resolve=True
        )
        override_cfg["use_reward_model"] = True
        override_cfg["reward_worker_cfg"] = OmegaConf.to_container(
            self.cfg.reward, resolve=True
        )
        override_cfg["reward_worker_hardware_rank"] = reward_hardware_ranks[0]
        override_cfg["reward_worker_node_rank"] = reward_placement.cluster_node_rank
        override_cfg["reward_worker_node_group"] = reward_placement.node_group_label
        override_cfg["reward_image_key"] = env_cfg.main_image_key
        setattr(env_cfg, "override_cfg", OmegaConf.create(override_cfg))

    def _setup_env_and_wrappers(self, env_cls, env_cfg, num_envs_per_stage: int):
        env_list = []

        for stage_id in range(self.stage_num):
            env = env_cls(
                cfg=env_cfg,
                num_envs=num_envs_per_stage,
                seed_offset=self._rank * self.stage_num + stage_id,
                total_num_processes=self._world_size * self.stage_num,
                worker_info=self.worker_info,
            )
            if env_cfg.video_cfg.save_video:
                env = RecordVideo(env, env_cfg.video_cfg)
            if env_cfg.get("data_collection", None) and getattr(
                env_cfg.data_collection, "enabled", False
            ):
                from rlinf.envs.wrappers import CollectEpisode

                env = CollectEpisode(
                    env,
                    save_dir=env_cfg.data_collection.save_dir,
                    rank=self._rank,
                    num_envs=num_envs_per_stage,
                    export_format=getattr(
                        env_cfg.data_collection, "export_format", "pickle"
                    ),
                    robot_type=getattr(env_cfg.data_collection, "robot_type", "panda"),
                    fps=getattr(env_cfg.data_collection, "fps", 10),
                    only_success=getattr(
                        env_cfg.data_collection, "only_success", False
                    ),
                    finalize_interval=getattr(
                        env_cfg.data_collection, "finalize_interval", 100
                    ),
                    resume=getattr(env_cfg.data_collection, "resume", False),
                    lerobot_use_videos=getattr(
                        env_cfg.data_collection, "lerobot_use_videos", False
                    ),
                    lerobot_standard_keys=getattr(
                        env_cfg.data_collection, "lerobot_standard_keys", False
                    ),
                    include_transition_metadata=getattr(
                        env_cfg.data_collection,
                        "include_transition_metadata",
                        False,
                    ),
                    require_complete_frames=getattr(
                        env_cfg.data_collection, "require_complete_frames", False
                    ),
                    expected_episode_steps=getattr(
                        env_cfg.data_collection, "expected_episode_steps", None
                    ),
                    lerobot_frame_alignment=getattr(
                        env_cfg.data_collection,
                        "lerobot_frame_alignment",
                        "pre_action",
                    ),
                    save_paired_capture=getattr(
                        env_cfg.data_collection, "save_paired_capture", False
                    ),
                    policy_version=getattr(
                        env_cfg.data_collection, "policy_version", None
                    ),
                )
            env_list.append(env)
        return env_list

    def _init_env(self):
        for i in range(self.stage_num):
            if self.enable_train:
                if self.cfg.env.train.auto_reset:
                    extracted_obs, _ = self.env_list[i].reset()
                    self.last_obs_list.append(extracted_obs)
                    self.last_intervened_info_list.append((None, None))
                if self.train_enable_offload and self.cfg.env.train.get(
                    "enable_init_offload", True
                ):
                    self.env_list[i].offload()
            if self.enable_eval:
                if self.eval_enable_offload:
                    self.eval_env_list[i].offload()

    @Worker.timer("env_interact_step")
    def env_interact_step(
        self, chunk_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to interact with the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=chunk_actions,
            env_type=self.cfg.env.train.env_type,
            model_type=self.model_cfg.model_type,
            num_action_chunks=self.model_cfg.num_action_chunks,
            action_dim=self.model_cfg.action_dim,
            policy=self.model_cfg.get("policy_setup", None),
            wm_env_type=self.cfg.env.train.get("wm_env_type", None),
        )
        env_info = {}

        obs_list, chunk_rewards, chunk_terminations, chunk_truncations, infos_list = (
            self.env_list[stage_id].chunk_step(chunk_actions)
        )
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else (
                infos["final_observation"]
                if isinstance(infos, dict) and "final_observation" in infos
                else None
            )
        )
        if not self.cfg.env.train.auto_reset:
            if self.cfg.env.train.ignore_terminations:
                if chunk_truncations[:, -1].any():
                    assert chunk_truncations[:, -1].all()
                    if "episode" in infos:
                        for key in infos["episode"]:
                            env_info[key] = infos["episode"][key].cpu()
            else:
                if "episode" in infos:
                    for key in infos["episode"]:
                        env_info[key] = infos["episode"][key].cpu()
        elif chunk_dones.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][chunk_dones[:, -1]].cpu()

        intervene_actions = (
            infos["intervene_action"] if "intervene_action" in infos else None
        )
        intervene_flags = infos["intervene_flag"] if "intervene_flag" in infos else None
        if self.cfg.env.train.auto_reset and chunk_dones.any():
            if "intervene_action" in infos["final_info"]:
                intervene_actions = infos["final_info"]["intervene_action"]
                intervene_flags = infos["final_info"]["intervene_flag"]

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
            rewards=chunk_rewards,
            env_infos=infos if isinstance(infos, dict) else None,
            dones=chunk_dones,
            terminations=chunk_terminations,
            truncations=chunk_truncations,
            intervene_actions=intervene_actions,
            intervene_flags=intervene_flags,
        )
        return env_output, env_info

    def env_evaluate_step(
        self, raw_actions: torch.Tensor, stage_id: int
    ) -> tuple[EnvOutput, dict[str, Any]]:
        """
        This function is used to evaluate the environment.
        """
        chunk_actions = prepare_actions(
            raw_chunk_actions=raw_actions,
            env_type=self.cfg.env.eval.env_type,
            model_type=self.model_cfg.model_type,
            num_action_chunks=self.model_cfg.num_action_chunks,
            action_dim=self.model_cfg.action_dim,
            policy=self.model_cfg.get("policy_setup", None),
            wm_env_type=self.cfg.env.eval.get("wm_env_type", None),
        )
        env_info = {}

        obs_list, _, chunk_terminations, chunk_truncations, infos_list = (
            self.eval_env_list[stage_id].chunk_step(chunk_actions)
        )
        if isinstance(obs_list, (list, tuple)):
            extracted_obs = obs_list[-1] if obs_list else None
        if isinstance(infos_list, (list, tuple)):
            infos = infos_list[-1] if infos_list else None
        chunk_dones = torch.logical_or(chunk_terminations, chunk_truncations)
        final_obs = (
            self._build_chunk_final_obs(obs_list, infos_list)
            if self.use_external_reward_model
            else (
                infos["final_observation"]
                if isinstance(infos, dict) and "final_observation" in infos
                else None
            )
        )

        # A partial final chunk can terminate before its padding slots (Panda's
        # 239th transition is slot 14 of the last 16-action allocation).
        current_dones = chunk_dones.any(dim=-1)  # [num_envs] bool
        if self.cfg.env.eval.auto_reset:
            newly_done = current_dones
        else:
            prev = self.eval_prev_done[stage_id].to(current_dones.device)
            newly_done = current_dones & ~prev
            self.eval_prev_done[stage_id] = prev | current_dones

        if newly_done.any():
            if "final_info" in infos:
                final_info = infos["final_info"]
                for key in final_info["episode"]:
                    env_info[key] = final_info["episode"][key][newly_done].cpu()
            elif "episode" in infos:
                for key in infos["episode"]:
                    env_info[key] = infos["episode"][key][newly_done].cpu()

        env_output = EnvOutput(
            obs=extracted_obs,
            final_obs=final_obs,
        )
        return env_output, env_info

    def _build_chunk_final_obs(self, obs_list, infos_list):
        """Build per-env terminal observations for a whole chunk.

        Matches the old wrapper semantics:
        - default to the last rollout observation for each env
        - if an env terminated earlier in the chunk, replace that env's observation
          with the true `final_observation` captured at that substep
        """
        if not isinstance(obs_list, (list, tuple)) or len(obs_list) == 0:
            return None

        last_obs = obs_list[-1]
        if not isinstance(last_obs, dict):
            return None

        merged_final_obs = copy_dict_tensor(last_obs)

        if not isinstance(infos_list, (list, tuple)):
            return merged_final_obs

        for step_infos in infos_list:
            if not isinstance(step_infos, dict):
                continue
            if (
                "final_observation" not in step_infos
                or "_final_observation" not in step_infos
            ):
                continue

            final_obs = step_infos["final_observation"]
            reset_mask = step_infos["_final_observation"]
            if final_obs is None or reset_mask is None:
                continue
            reset_mask = (
                reset_mask.detach().cpu().numpy()
                if isinstance(reset_mask, torch.Tensor)
                else np.asarray(reset_mask)
            )
            done_mask = (
                reset_mask.any(axis=-1)
                if reset_mask.ndim > 1
                else reset_mask.astype(bool)
            )
            if not done_mask.any():
                continue

            for key, value in merged_final_obs.items():
                if key not in final_obs:
                    continue

                final_value = final_obs[key]
                if isinstance(value, torch.Tensor) and isinstance(
                    final_value, torch.Tensor
                ):
                    dst_mask = torch.as_tensor(done_mask, device=value.device)
                    src_mask = dst_mask.to(device=final_value.device)
                    merged_final_obs[key][dst_mask] = final_value[src_mask]
                elif isinstance(value, np.ndarray) and isinstance(
                    final_value, np.ndarray
                ):
                    merged_final_obs[key][done_mask] = final_value[done_mask]

        return merged_final_obs

    @staticmethod
    def _infer_rollout_batch_size(data: Any) -> int:
        """Infer batch dim for routed shards; supports RolloutResult and plain tensor payloads.

        When the channel carries a non-``RolloutResult`` shard (e.g. reward tensor or eval
        actions) into a rollout recv, avoid assuming dataclass fields and delegate or use
        the leading dimension of dense arrays.
        """

        if isinstance(data, torch.Tensor) or isinstance(data, np.ndarray):
            return int(data.shape[0])
        if isinstance(data, RolloutResult):
            for field_name in (
                "actions",
                "prev_logprobs",
                "prev_values",
                "bootstrap_values",
                "versions",
            ):
                value = getattr(data, field_name, None)
                if isinstance(value, torch.Tensor):
                    return int(value.shape[0])
            forward_inputs = getattr(data, "forward_inputs", None)
            if forward_inputs:
                first_tensor = next(iter(forward_inputs.values()))
                if isinstance(first_tensor, torch.Tensor):
                    return int(first_tensor.shape[0])
            raise ValueError("Cannot infer batch size from rollout result.")
        from rlinf.scheduler import infer_batch_size

        return infer_batch_size(data)

    @Worker.timer("compute_bootstrap_rewards")
    def compute_bootstrap_rewards(
        self,
        env_output: EnvOutput,
        bootstrap_values: torch.Tensor | None,
        reward_model_output: torch.Tensor | None,
    ) -> torch.Tensor | None:
        rewards = env_output.rewards
        if rewards is None:
            return None

        if reward_model_output is not None:
            reward_model_output = reward_model_output.to(rewards.dtype)
            rewards = (
                self.env_reward_weight * rewards
                + self.reward_weight * reward_model_output
            )

        adjusted_rewards = rewards.clone()
        if (
            bootstrap_values is None
            or not self.cfg.env.train.auto_reset
            or env_output.dones is None
        ):
            return adjusted_rewards

        bootstrap_type = self.cfg.algorithm.get("bootstrap_type", "standard")
        if bootstrap_type == "standard":
            last_step_truncations = env_output.truncations[:, -1]
        else:
            last_step_truncations = env_output.dones[:, -1]

        if not last_step_truncations.any():
            return adjusted_rewards

        final_values = torch.zeros_like(adjusted_rewards[:, -1], dtype=torch.float32)
        final_values[last_step_truncations] = (
            bootstrap_values[last_step_truncations].reshape(-1).to(torch.float32)
        )
        adjusted_rewards[:, -1] += self.cfg.algorithm.gamma * final_values
        return adjusted_rewards

    def finish_rollout(self, mode="train"):
        # reset
        if mode == "train":
            for i in range(self.stage_num):
                if self.cfg.env.train.video_cfg.save_video:
                    flush_video = get_env_attr(self.env_list[i], "flush_video")
                    if callable(flush_video):
                        flush_video()
                self.env_list[i].update_reset_state_ids()
        elif mode == "eval":
            for i in range(self.stage_num):
                if self.cfg.env.eval.video_cfg.save_video:
                    flush_video = get_env_attr(self.eval_env_list[i], "flush_video")
                    if callable(flush_video):
                        flush_video()
                if not self.cfg.env.eval.auto_reset:
                    self.eval_env_list[i].update_reset_state_ids()

    @Worker.timer("get_reward_model_output")
    def get_reward_model_output(
        self,
        env_output: EnvOutput,
        send_channel: Channel,
        recv_channel: Channel,
        stage_id: int | None = None,
        last_run: bool = False,
    ):
        if self.reward_mode in {"per_step", "history_buffer"}:
            observations = (
                env_output.final_obs
                if env_output.final_obs is not None
                else env_output.obs
            )
        elif self.reward_mode == "terminal" and env_output.final_obs is not None:
            observations = env_output.final_obs
        else:
            return None
        reward_input = dict(observations)
        queue_entry = getattr(self, "_active_rollout_queue_entry", None)
        if queue_entry is not None:
            batch_size = self.train_num_envs_per_stage
            reward_input.update(
                {
                    "rm_fifo_task_id": torch.full(
                        (batch_size,), queue_entry["task_id"], dtype=torch.int64
                    ),
                    "rm_fifo_init_state_id": torch.full(
                        (batch_size,),
                        queue_entry["init_state_id"],
                        dtype=torch.int64,
                    ),
                    "rm_fifo_shuffle_round": torch.full(
                        (batch_size,),
                        queue_entry["shuffle_round"],
                        dtype=torch.int64,
                    ),
                    "rm_rollout_epoch": torch.full(
                        (batch_size,),
                        int(self._active_rollout_epoch),
                        dtype=torch.int64,
                    ),
                    "rm_env_worker_rank": torch.full(
                        (batch_size,), self._rank, dtype=torch.int64
                    ),
                    "rm_fifo_ordinal": torch.full(
                        (batch_size,),
                        self._rank * self.rollout_epoch
                        + int(self._active_rollout_epoch),
                        dtype=torch.int64,
                    ),
                }
            )
        if stage_id is not None:
            policy_versions = getattr(self, "_active_policy_versions_by_stage", {}).get(
                stage_id
            )
            if isinstance(policy_versions, torch.Tensor):
                versions = policy_versions.reshape(policy_versions.shape[0], -1)
                if versions.shape[0] != self.train_num_envs_per_stage:
                    raise RuntimeError(
                        "policy-version batch does not match reward batch"
                    )
                if not torch.all(versions == versions[:, :1]):
                    raise RuntimeError(
                        "one trajectory contains multiple policy versions"
                    )
                reward_input["rm_policy_version"] = versions[:, 0].long()
        if env_output.env_infos is not None:
            reward_input["env_infos"] = self._select_reward_env_infos(
                env_output.env_infos
            )

        dones = env_output.dones
        if dones is not None and getattr(dones, "ndim", 0) > 1:
            dones = dones[:, -1]
            reward_input.update({"dones": dones})

        if self.reward_mode == "history_buffer":
            if stage_id is None:
                raise ValueError("stage_id is required for history-buffer reward.")
            history_manager = self.train_history_managers[stage_id]
            history_manager.append_to_history_entries(observations)
            history_input, history_lengths = history_manager.build_history_input(
                dones=dones
            )
            reward_input["history_input"] = history_input
            self.history_lengths[stage_id] = dict(history_lengths)

        if last_run:
            reward_input.update(
                {
                    "last_run": torch.ones(
                        (self.train_num_envs_per_stage, 1), dtype=torch.bool
                    )
                }
            )
        self.send_to(
            group_name=self.cfg.reward.group_name,
            channel=send_channel,
            data=reward_input,
            tag="train_reward_obs",
            async_op=True,
            decoupled_mode=self.env_decoupled_mode,
        )
        reward_output = self.recv_from(
            group_name=self.cfg.reward.group_name,
            channel=recv_channel,
            tag="train_reward_obs",
            batch_size=self.train_batch_size,
            decoupled_mode=self.env_decoupled_mode,
        )
        if self.reward_mode != "terminal" or reward_output is None:
            return reward_output
        return self._scatter_terminal_reward_output(
            env_output=env_output, reward_output=reward_output
        )

    def _select_reward_env_infos(self, env_infos: dict[str, Any]) -> dict[str, Any]:
        reward_env_infos = {}
        for key in self.env_infos_reward_keys:
            if key not in env_infos:
                continue
            reward_env_infos[key] = clone_nested_to_cpu(env_infos[key])
        return reward_env_infos

    def _scatter_terminal_reward_output(
        self,
        env_output: EnvOutput,
        reward_output: torch.Tensor,
    ) -> torch.Tensor:
        if env_output.rewards is None or env_output.dones is None:
            return reward_output

        done_envs = env_output.dones.any(dim=1)
        sparse_rewards = torch.zeros_like(env_output.rewards, dtype=reward_output.dtype)
        if not done_envs.any():
            return sparse_rewards

        done_steps = env_output.dones.to(torch.int64).argmax(dim=1)
        sparse_rewards[done_envs, done_steps[done_envs]] = (
            reward_output[done_envs].reshape(-1).to(sparse_rewards.dtype)
        )
        return sparse_rewards

    def assign_history_reward(self, stage_id: int, reward_model_output: torch.Tensor):
        reward_assign_lengths = [
            min(
                history_buffer_length[env_id]
                for history_buffer_length in self.history_lengths[stage_id].values()
            )
            for env_id in range(self.train_num_envs_per_stage)
        ]
        rollout_rewards = self.rollout_results[stage_id].rewards
        rollout_rewards_length = len(rollout_rewards)
        reward_assign_lengths = [
            min(reward_assign_length, rollout_rewards_length)
            for reward_assign_length in reward_assign_lengths
        ]
        if not any(reward_assign_lengths):
            return
        reward = (self.reward_weight * reward_model_output).to(
            rollout_rewards[-1].dtype
        )
        for env_id, reward_assign_length in enumerate(reward_assign_lengths):
            for reward_assign_step in range(2, reward_assign_length + 1):
                rollout_rewards[-reward_assign_step][env_id] += reward[env_id]

    @Worker.timer("env/bootstrap_step")
    def bootstrap_step(self) -> list[EnvOutput]:
        def get_zero_dones() -> torch.Tensor:
            return (
                torch.zeros((self.train_num_envs_per_stage,), dtype=bool)
                .unsqueeze(1)
                .repeat(1, self.policy_control_horizon)
            )

        env_outputs: list[EnvOutput] = []
        if not self.cfg.env.train.auto_reset:
            for stage_id in range(self.stage_num):
                self.env_list[stage_id].is_start = True
                extracted_obs, infos = self.env_list[stage_id].reset()
                dones = get_zero_dones()
                terminations = dones.clone()
                truncations = dones.clone()

                env_output = EnvOutput(
                    obs=extracted_obs,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    final_obs=(
                        infos["final_observation"]
                        if "final_observation" in infos
                        else None
                    ),
                    intervene_actions=None,
                    intervene_flags=None,
                )
                env_outputs.append(env_output)
        else:
            dones = get_zero_dones()
            terminations = dones.clone()
            truncations = dones.clone()

            for stage_id in range(self.stage_num):
                env_output = EnvOutput(
                    obs=self.last_obs_list[stage_id],
                    rewards=None,
                    dones=dones,
                    terminations=terminations,
                    truncations=truncations,
                    intervene_actions=self.last_intervened_info_list[stage_id][0],
                    intervene_flags=self.last_intervened_info_list[stage_id][1],
                )
                env_outputs.append(env_output)

        return env_outputs

    def _send_train_bootstrap(
        self, rollout_channel: Channel, env_outputs: list[EnvOutput]
    ) -> None:
        for stage_id in range(self.stage_num):
            env_output: EnvOutput = env_outputs[stage_id]
            env_batch = env_output.to_dict()
            self.send_to(
                group_name=self.cfg.rollout.group_name,
                channel=rollout_channel,
                data={
                    "obs": env_batch["obs"],
                    "final_obs": env_batch["final_obs"],
                },
                mode="train",
                tag="rollout_results",
                decoupled_mode=self.env_decoupled_mode,
            )

    def _bootstrap_and_send_train(self, rollout_channel: Channel) -> list[EnvOutput]:
        env_outputs = self.bootstrap_step()
        self._send_train_bootstrap(rollout_channel, env_outputs)
        return env_outputs

    def prefetch_train_bootstrap(self, rollout_channel: Channel) -> None:
        """Prepare and send the first env batch for the next training rollout."""
        if self._prefetched_train_bootstrap is not None:
            raise RuntimeError(
                "A prefetched train bootstrap already exists. "
                "Call interact() to consume it before prefetching again."
            )
        self._prefetched_train_bootstrap = self._bootstrap_and_send_train(
            rollout_channel
        )

    def record_env_metrics(
        self,
        env_metrics: dict[str, list],
        env_info: dict[str, Any],
    ):
        for key, value in env_info.items():
            env_metrics.setdefault(key, []).append(value)

    def record_external_reward_env_metrics(
        self,
        env_metrics: dict[str, list],
        env_output: EnvOutput,
        reward_model_output: torch.Tensor | None,
    ) -> None:
        env_infos = env_output.env_infos
        if not isinstance(env_infos, dict):
            return
        if env_infos.get("reward_source") != "yam_pickpen_max_window_probability_v3":
            return
        if reward_model_output is None or env_output.rewards is None:
            return

        episode_info = None
        selected_lanes = None
        if self.cfg.env.train.auto_reset:
            final_info = env_infos.get("final_info")
            if isinstance(final_info, dict):
                episode_info = final_info.get("episode")
            if episode_info is None:
                episode_info = env_infos.get("episode")
            if env_output.dones is not None:
                selected_lanes = env_output.dones[:, -1].cpu()
        elif self.cfg.env.train.ignore_terminations:
            if env_output.truncations is None or not env_output.truncations[:, -1].any():
                return
            episode_info = env_infos.get("episode")
        else:
            episode_info = env_infos.get("episode")
        if not isinstance(episode_info, dict):
            return

        rewards = env_output.rewards
        reward_model_output = reward_model_output.to(rewards.dtype)
        combined_rewards = (
            self.env_reward_weight * rewards
            + self.reward_weight * reward_model_output
        )
        returns = combined_rewards.sum(dim=1).detach().cpu()
        success_once = (
            reward_model_output.reshape(reward_model_output.shape[0], -1) > 0
        ).any(dim=1).detach().cpu()

        for key, value in episode_info.items():
            metric = value.detach().cpu() if isinstance(value, torch.Tensor) else value
            if key == "return":
                metric = returns
            elif key == "success_once":
                metric = success_once
            if selected_lanes is not None and isinstance(metric, torch.Tensor):
                metric = metric[selected_lanes]
            env_metrics.setdefault(key, []).append(metric)

    def store_last_obs_and_intervened_info(self, env_output_list: list[EnvOutput]):
        self.last_obs_list = [env_output.obs for env_output in env_output_list]
        self.last_intervened_info_list = [
            (env_output.intervene_actions, env_output.intervene_flags)
            for env_output in env_output_list
        ]

    def _training_group_diagnostic_metadata(
        self, *, stage_id: int, rollout_epoch: int
    ) -> dict[str, torch.Tensor]:
        env = self.env_list[stage_id]
        task_ids = get_env_attr(env, "task_ids")
        reset_state_ids = get_env_attr(env, "reset_state_ids")
        if task_ids is None or reset_state_ids is None:
            raise RuntimeError("group diagnostics require task_ids and reset_state_ids")
        task_ids = torch.as_tensor(task_ids, dtype=torch.long).reshape(-1).clone()
        reset_state_ids = (
            torch.as_tensor(reset_state_ids, dtype=torch.long).reshape(-1).clone()
        )
        if task_ids.shape != reset_state_ids.shape or task_ids.numel() == 0:
            raise RuntimeError("group diagnostic environment metadata is malformed")
        batch_size = task_ids.numel()

        def constant(value: int) -> torch.Tensor:
            return torch.full((batch_size, 1), int(value), dtype=torch.long)

        return {
            "__grpo_task_id": task_ids[:, None],
            "__grpo_reset_state_id": reset_state_ids[:, None],
            "__grpo_rollout_attempt": constant(self._group_diagnostic_rollout_attempt),
            "__grpo_env_worker_rank": constant(self._rank),
            "__grpo_pipeline_stage": constant(stage_id),
            "__grpo_rollout_epoch": constant(rollout_epoch),
            "__grpo_env_lane": torch.arange(batch_size, dtype=torch.long)[:, None],
        }

    def _queued_reset_identity_metadata(
        self, *, stage_id: int
    ) -> dict[str, torch.Tensor]:
        env = self.env_list[stage_id]
        verified = get_env_attr(env, "routed_reset_identity_verified")
        verified_reset_state_ids = get_env_attr(
            env, "routed_reset_identity_reset_state_ids"
        )
        reset_state_ids = get_env_attr(env, "reset_state_ids")
        task_ids = get_env_attr(env, "task_ids")
        if any(
            value is None
            for value in (
                verified,
                verified_reset_state_ids,
                reset_state_ids,
                task_ids,
            )
        ):
            raise RuntimeError(
                "queued rollout requires routed reset identity verification"
            )
        verified = torch.as_tensor(verified, dtype=torch.bool).reshape(-1).clone()
        verified_reset_state_ids = (
            torch.as_tensor(verified_reset_state_ids, dtype=torch.long)
            .reshape(-1)
            .clone()
        )
        reset_state_ids = (
            torch.as_tensor(reset_state_ids, dtype=torch.long).reshape(-1).clone()
        )
        task_ids = torch.as_tensor(task_ids, dtype=torch.long).reshape(-1).clone()
        if (
            verified.numel() == 0
            or verified.shape != reset_state_ids.shape
            or verified_reset_state_ids.shape != reset_state_ids.shape
            or task_ids.shape != reset_state_ids.shape
            or not bool(verified.all().item())
            or not torch.equal(verified_reset_state_ids, reset_state_ids)
        ):
            raise RuntimeError("queued reset identity verification failed")
        return {
            "queue_identity_verified": verified,
            "queue_identity_reset_state_id": reset_state_ids,
            "queue_identity_task_id": task_ids,
        }

    def set_refill_priority_task_ids(
        self, priority_task_ids: tuple[int, ...]
    ) -> dict[str, object]:
        normalized = tuple(priority_task_ids)
        if any(type(task_id) is not int or task_id < 0 for task_id in normalized):
            raise ValueError("refill priority task IDs must be non-negative integers")
        if len(set(normalized)) != len(normalized):
            raise ValueError("refill priority task IDs must be unique")
        if not self._group_diagnostic_enabled and normalized:
            raise RuntimeError("refill task routing requires group diagnostics")
        if self._prefetched_train_bootstrap is not None:
            raise RuntimeError(
                "refill task routing cannot replace a prefetched bootstrap"
            )

        changed = normalized != self._refill_priority_task_ids
        stages = []
        if changed:
            for env in self.env_list:
                setter = getattr(env, "set_refill_priority_task_ids", None)
                if not callable(setter):
                    raise RuntimeError(
                        "training environment does not support refill task routing"
                    )
                stages.append(setter(normalized))
            self._refill_priority_task_ids = normalized
        return {
            "rank": int(self._rank),
            "priority_task_ids": list(normalized),
            "changed": changed,
            "stage_count": len(self.env_list),
            "stages": stages,
        }

    @Worker.timer("env/send_rollout_trajectories")
    async def send_rollout_trajectories(
        self,
        rollout_result: EmbodiedRolloutResult,
        channel: Channel,
        stage_id: int,
    ):
        trajectories: list[Trajectory] = rollout_result.to_splited_trajectories(
            self.actor_split_num
        )
        rollout_result.clear()
        ray_put_works = []
        use_ray_put = bool(self.cfg.runner.get("actor_channel_ray_put", False))
        route_keys = [None] * len(trajectories)
        if self.cfg.runner.get("deterministic_actor_trajectory_routing", False):
            actor_world_size = self._component_placement.get_world_size("actor")
            logical_env_world_size = self._world_size * self.stage_num
            logical_env_rank = self._rank * self.stage_num + stage_id
            destinations = CommMapper.get_dst_channel_keys(
                batch_size=int(self.cfg.env.train.total_num_envs),
                src_world_size=logical_env_world_size,
                dst_world_size=actor_world_size,
                src_rank=logical_env_rank,
                extra="actor_trajectory",
            )
            if len(destinations) != len(trajectories):
                raise RuntimeError(
                    "deterministic actor trajectory route count does not match splits"
                )
            route_keys = [route_key for _, route_key in destinations]
        for trajectory, route_key in zip(trajectories, route_keys):
            if use_ray_put:
                ray_put_works.append(
                    channel.put_via_ray(trajectory, async_op=True)
                    if route_key is None
                    else channel.put_via_ray(trajectory, key=route_key, async_op=True)
                )
            else:
                if route_key is None:
                    channel.put(trajectory, async_op=True)
                else:
                    channel.put(trajectory, key=route_key, async_op=True)
        if ray_put_works:
            await asyncio.gather(*(work.async_wait() for work in ray_put_works))
        del trajectories
        gc.collect()

    def _set_group_diagnostic_rollout_attempt(
        self, rollout_attempt_id: int | None
    ) -> None:
        if self._group_diagnostic_enabled:
            if rollout_attempt_id is None:
                self._group_diagnostic_rollout_attempt += 1
            elif (
                type(rollout_attempt_id) is not int
                or rollout_attempt_id <= self._group_diagnostic_rollout_attempt
            ):
                raise ValueError(
                    "group diagnostic rollout attempt ID must increase monotonically"
                )
            else:
                self._group_diagnostic_rollout_attempt = rollout_attempt_id
        elif rollout_attempt_id is not None:
            raise ValueError("explicit rollout attempt IDs require group diagnostics")

    def _scheduled_rollout_task_ids(
        self,
        rollout_task_ids_by_rank: dict[int, tuple[int, ...]] | None,
        *,
        rollout_epoch: int,
    ) -> tuple[int, ...] | None:
        if rollout_task_ids_by_rank is None:
            return None
        if not self._group_diagnostic_enabled:
            raise ValueError("rollout task schedules require group diagnostics")
        if self._prefetched_train_bootstrap is not None:
            raise RuntimeError(
                "rollout task schedules cannot replace a prefetched bootstrap"
            )
        if not isinstance(rollout_task_ids_by_rank, dict) or any(
            type(rank) is not int or rank < 0 for rank in rollout_task_ids_by_rank
        ):
            raise ValueError("rollout task schedule rank map is invalid")
        rank_task_ids = rollout_task_ids_by_rank.get(self._rank)
        if not isinstance(rank_task_ids, (tuple, list)) or len(rank_task_ids) != (
            rollout_epoch
        ):
            raise ValueError("rollout task schedule has the wrong epoch count")
        normalized = tuple(rank_task_ids)
        if any(type(task_id) is not int or task_id < 0 for task_id in normalized):
            raise ValueError("rollout task schedule IDs must be non-negative integers")
        return normalized

    def _apply_scheduled_rollout_task(self, task_id: int) -> None:
        route = (task_id,)
        for env in self.env_list:
            setter = getattr(env, "set_refill_priority_task_ids", None)
            if not callable(setter):
                raise RuntimeError(
                    "training environment does not support rollout task schedules"
                )
            result = setter(route)
            if not isinstance(result, dict) or result.get("priority_task_ids") != [
                task_id
            ]:
                raise RuntimeError(
                    "training environment applied the wrong task schedule"
                )
        self._refill_priority_task_ids = route

    def _scheduled_rollout_reset_state_ids(
        self,
        rollout_reset_state_ids_by_rank: dict[int, tuple[int, ...]] | None,
        *,
        rollout_epoch: int,
    ) -> tuple[int, ...] | None:
        if rollout_reset_state_ids_by_rank is None:
            return None
        if not self._init_state_dataset_queue_enabled:
            raise ValueError("reset-state schedules require the init-state queue")
        if self._prefetched_train_bootstrap is not None:
            raise RuntimeError(
                "reset-state schedules cannot replace a prefetched bootstrap"
            )
        if not isinstance(rollout_reset_state_ids_by_rank, dict) or any(
            type(rank) is not int or rank < 0
            for rank in rollout_reset_state_ids_by_rank
        ):
            raise ValueError("rollout reset-state schedule rank map is invalid")
        rank_reset_state_ids = rollout_reset_state_ids_by_rank.get(self._rank)
        if (
            not isinstance(rank_reset_state_ids, (tuple, list))
            or len(rank_reset_state_ids) != rollout_epoch
        ):
            raise ValueError("rollout reset-state schedule has the wrong epoch count")
        normalized = tuple(rank_reset_state_ids)
        if any(
            type(reset_state_id) is not int or reset_state_id < 0
            for reset_state_id in normalized
        ):
            raise ValueError(
                "rollout reset-state schedule IDs must be non-negative integers"
            )
        return normalized

    def _apply_scheduled_rollout_reset_state(self, reset_state_id: int) -> None:
        for env in self.env_list:
            setter = getattr(env, "set_rollout_reset_state_id", None)
            if not callable(setter):
                raise RuntimeError(
                    "training environment does not support reset-state schedules"
                )
            result = setter(reset_state_id)
            if (
                not isinstance(result, dict)
                or result.get("reset_state_id") != reset_state_id
            ):
                raise RuntimeError(
                    "training environment applied the wrong reset-state schedule"
                )

    def _apply_scheduled_rollout_policy_rng_identity(
        self, queue_entry: dict[str, int]
    ) -> None:
        trajectory_slot_base = queue_entry.get("policy_rng_trajectory_slot_base", None)
        episode_index = queue_entry.get("policy_rng_episode_index", None)
        if trajectory_slot_base is None and episode_index is None:
            return
        if (
            type(trajectory_slot_base) is not int
            or trajectory_slot_base < 0
            or type(episode_index) is not int
            or episode_index < 0
        ):
            raise ValueError("scheduled policy RNG identity is malformed")
        for env in self.env_list:
            setter = getattr(env, "set_rollout_policy_rng_identity", None)
            if not callable(setter):
                raise RuntimeError(
                    "training environment does not support scheduled policy RNG "
                    "identities"
                )
            result = setter(
                trajectory_slot_base=trajectory_slot_base,
                episode_index=episode_index,
            )
            if (
                not isinstance(result, dict)
                or result.get("trajectory_slot_base") != trajectory_slot_base
                or result.get("episode_index") != episode_index
            ):
                raise RuntimeError(
                    "training environment applied the wrong policy RNG identity"
                )

    def _scheduled_rollout_queue_entries(
        self,
        rollout_queue_entries_by_rank: dict[int, tuple[dict[str, int], ...]] | None,
        *,
        rollout_epoch: int,
    ) -> tuple[dict[str, int], ...] | None:
        if rollout_queue_entries_by_rank is None:
            return None
        if not self._init_state_dataset_queue_enabled:
            raise ValueError("FIFO entry schedules require the init-state queue")
        rank_entries = rollout_queue_entries_by_rank.get(self._rank)
        if not isinstance(rank_entries, (tuple, list)) or len(rank_entries) != (
            rollout_epoch
        ):
            raise ValueError("FIFO entry schedule has the wrong epoch count")
        normalized = []
        required = {"task_id", "init_state_id", "shuffle_round"}
        policy_rng_fields = {
            "policy_rng_trajectory_slot_base",
            "policy_rng_episode_index",
        }
        scheduled_policy_rng_modes = set()
        for entry in rank_entries:
            entry_fields = frozenset(entry) if isinstance(entry, dict) else None
            if entry_fields not in {
                frozenset(required),
                frozenset(required | policy_rng_fields),
            }:
                raise ValueError("FIFO entry schedule contains a malformed entry")
            if any(type(value) is not int for value in entry.values()):
                raise ValueError("FIFO entry fields must be integers")
            if (
                entry["task_id"] < 0
                or entry["init_state_id"] < 0
                or entry["shuffle_round"] < 1
            ):
                raise ValueError("FIFO entry fields are out of range")
            uses_scheduled_policy_rng = policy_rng_fields.issubset(entry)
            scheduled_policy_rng_modes.add(uses_scheduled_policy_rng)
            if uses_scheduled_policy_rng and (
                entry["policy_rng_trajectory_slot_base"] < 0
                or entry["policy_rng_episode_index"] < 0
            ):
                raise ValueError("FIFO policy RNG identity is out of range")
            normalized.append(dict(entry))
        if len(scheduled_policy_rng_modes) != 1:
            raise ValueError(
                "FIFO entry schedule cannot mix canonical and worker-local RNG "
                "identities"
            )
        return tuple(normalized)

    @Worker.timer("run_interact_once")
    async def _run_interact_once(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        actor_channel: Channel | None,
        *,
        cooperative_yield: bool,
        rollout_attempt_id: int | None = None,
        rollout_epoch: int | None = None,
        rollout_task_ids_by_rank: dict[int, tuple[int, ...]] | None = None,
        rollout_reset_state_ids_by_rank: dict[int, tuple[int, ...]] | None = None,
        rollout_queue_entries_by_rank: dict[int, tuple[dict[str, int], ...]]
        | None = None,
    ) -> dict[str, torch.Tensor]:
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
        scheduled_task_ids = self._scheduled_rollout_task_ids(
            rollout_task_ids_by_rank,
            rollout_epoch=effective_rollout_epoch,
        )
        scheduled_reset_state_ids = self._scheduled_rollout_reset_state_ids(
            rollout_reset_state_ids_by_rank,
            rollout_epoch=effective_rollout_epoch,
        )
        scheduled_queue_entries = self._scheduled_rollout_queue_entries(
            rollout_queue_entries_by_rank,
            rollout_epoch=effective_rollout_epoch,
        )
        if (scheduled_reset_state_ids is None) != (scheduled_queue_entries is None):
            raise ValueError("reset-state and FIFO entry schedules must be paired")
        if scheduled_task_ids is not None and scheduled_reset_state_ids is not None:
            raise ValueError("task and reset-state rollout schedules are exclusive")
        self._set_group_diagnostic_rollout_attempt(rollout_attempt_id)
        self.rollout_results: list[EmbodiedRolloutResult] = [
            EmbodiedRolloutResult(
                max_episode_length=self.cfg.env.train.max_episode_steps,
            )
            for _ in range(self.stage_num)
        ]
        env_metrics = defaultdict(list)
        self._active_policy_versions_by_stage: dict[int, torch.Tensor] = {}
        delay_external_episode_metrics = (
            reward_channel is not None
            and getattr(self, "use_external_reward_model", False)
            and self.reward_mode == "terminal"
        )

        for epoch in range(effective_rollout_epoch):
            deferred_terminal_rollout_batches: dict[int, dict[str, Any]] = {}
            if scheduled_task_ids is not None:
                self._apply_scheduled_rollout_task(scheduled_task_ids[epoch])
            if scheduled_reset_state_ids is not None:
                assert scheduled_queue_entries is not None
                queue_entry = scheduled_queue_entries[epoch]
                expected_reset_state_id = (
                    queue_entry["task_id"] * 50 + queue_entry["init_state_id"]
                )
                if expected_reset_state_id != scheduled_reset_state_ids[epoch]:
                    raise RuntimeError("FIFO entry does not match reset-state schedule")
                self._active_rollout_queue_entry = queue_entry
                self._active_rollout_epoch = epoch
                self._apply_scheduled_rollout_policy_rng_identity(queue_entry)
                self._apply_scheduled_rollout_reset_state(
                    scheduled_reset_state_ids[epoch]
                )
            if epoch == 0 and self._prefetched_train_bootstrap is not None:
                env_outputs = self._prefetched_train_bootstrap
                self._prefetched_train_bootstrap = None
            else:
                env_outputs = self._bootstrap_and_send_train(rollout_channel)

            if scheduled_reset_state_ids is not None:
                for stage_id in range(self.stage_num):
                    identity_metadata = self._queued_reset_identity_metadata(
                        stage_id=stage_id
                    )
                    for key, value in identity_metadata.items():
                        env_metrics[key].append(value)

            diagnostic_metadata = (
                [
                    self._training_group_diagnostic_metadata(
                        stage_id=stage_id,
                        rollout_epoch=epoch,
                    )
                    for stage_id in range(self.stage_num)
                ]
                if self._group_diagnostic_enabled
                else None
            )

            for chunk_step_idx in range(self.n_train_chunk_steps):
                for stage_id in range(self.stage_num):
                    if cooperative_yield:
                        await asyncio.sleep(0)

                    env_output = env_outputs[stage_id]
                    curr_obs = env_output.obs
                    if env_output.intervene_actions is not None:
                        self.rollout_results[stage_id].update_last_actions(
                            env_output.intervene_actions,
                            env_output.intervene_flags,
                        )

                    reward_model_output = None
                    if reward_channel is not None and chunk_step_idx != 0:
                        reward_model_output = self.get_reward_model_output(
                            env_output,
                            send_channel=reward_channel,
                            recv_channel=input_channel,
                            stage_id=stage_id,
                        )
                        if reward_model_output is not None:
                            env_metrics["reward_model_output"].append(
                                reward_model_output.detach().float().reshape(-1).cpu()
                            )

                    rollout_result = self.recv_from(
                        group_name=self.cfg.rollout.group_name,
                        channel=input_channel,
                        tag="train_rollout_results",
                        batch_size=self.train_batch_size,
                        merge_fn=RolloutResult.merge_rollout_results,
                        infer_batch_size_fn=self._infer_rollout_batch_size,
                        decoupled_mode=self.env_decoupled_mode,
                    )
                    if isinstance(rollout_result.versions, torch.Tensor):
                        self._active_policy_versions_by_stage[stage_id] = (
                            rollout_result.versions.detach().cpu().clone()
                        )
                    if diagnostic_metadata is not None:
                        overlap = set(rollout_result.forward_inputs).intersection(
                            diagnostic_metadata[stage_id]
                        )
                        if overlap:
                            raise RuntimeError(
                                "rollout result already contains group diagnostic "
                                f"metadata: {sorted(overlap)}"
                            )
                        rollout_result.forward_inputs.update(
                            diagnostic_metadata[stage_id]
                        )
                    rewards = self.compute_bootstrap_rewards(
                        env_output, rollout_result.bootstrap_values, reward_model_output
                    )
                    if delay_external_episode_metrics:
                        self.record_external_reward_env_metrics(
                            env_metrics,
                            env_output,
                            reward_model_output,
                        )
                    chunk_step_result = ChunkStepResult(
                        actions=rollout_result.forward_inputs.get("action", None),
                        prev_logprobs=(
                            rollout_result.prev_logprobs
                            if self.collect_prev_infos
                            else None
                        ),
                        prev_values=(
                            rollout_result.prev_values
                            if self.collect_prev_infos
                            else None
                        ),
                        forward_inputs=rollout_result.forward_inputs,
                        versions=rollout_result.versions,
                        dones=env_output.dones,
                        truncations=env_output.truncations,
                        terminations=env_output.terminations,
                        rewards=rewards,
                    )
                    self.rollout_results[stage_id].append_step_result(chunk_step_result)
                    if (
                        self.reward_mode == "history_buffer"
                        and self.history_reward_assign
                        and reward_model_output is not None
                    ):
                        self.assign_history_reward(stage_id, reward_model_output)
                    if rollout_result.save_flags is not None:
                        self.rollout_results[stage_id].mark_last_step_with_flags(
                            rollout_result.save_flags
                        )

                    env_actions = rollout_result.actions
                    if self.cfg.env.train.env_type == "cosmos3_edge_imagined_task2":
                        env_actions, _executed_libero7 = task2_imagined_fd_action_batch(
                            rollout_result.forward_inputs,
                            rollout_result.actions,
                            model_type=self.model_cfg.model_type,
                            num_action_chunks=self.model_cfg.num_action_chunks,
                            action_dim=self.model_cfg.action_dim,
                            policy=self.model_cfg.get("policy_setup", None),
                        )
                    env_output, env_info = self.env_interact_step(env_actions, stage_id)
                    env_batch = env_output.to_dict()
                    rollout_batch = {
                        "obs": env_batch["obs"],
                        "final_obs": env_batch["final_obs"],
                    }
                    defer_terminal_rollout = (
                        reward_channel is not None
                        and self.reward_mode == "terminal"
                        and chunk_step_idx == self.n_train_chunk_steps - 1
                        and env_output.final_obs is not None
                    )
                    if defer_terminal_rollout:
                        if stage_id in deferred_terminal_rollout_batches:
                            raise RuntimeError(
                                "terminal rollout observation was deferred twice"
                            )
                        deferred_terminal_rollout_batches[stage_id] = rollout_batch
                    else:
                        self.send_to(
                            group_name=self.cfg.rollout.group_name,
                            channel=rollout_channel,
                            data=rollout_batch,
                            mode="train",
                            tag="rollout_results",
                            decoupled_mode=self.env_decoupled_mode,
                        )
                    if self.collect_transitions:
                        next_obs = (
                            env_output.final_obs
                            if env_output.dones.any() and self.cfg.env.train.auto_reset
                            else env_output.obs
                        )
                        self.rollout_results[stage_id].append_transitions(
                            curr_obs, next_obs
                        )

                    env_outputs[stage_id] = env_output
                    should_record = (
                        self.cfg.env.train.auto_reset
                        or self.cfg.env.train.ignore_terminations
                        or chunk_step_idx == self.n_train_chunk_steps - 1
                    )
                    if should_record:
                        if not delay_external_episode_metrics:
                            self.record_env_metrics(env_metrics, env_info)
            for stage_id in range(self.stage_num):
                env_output = env_outputs[stage_id]
                if env_output.intervene_actions is not None:
                    self.rollout_results[stage_id].update_last_actions(
                        env_output.intervene_actions,
                        env_output.intervene_flags,
                    )

                reward_model_output = None
                if reward_channel is not None:
                    last_run = epoch == effective_rollout_epoch - 1
                    reward_model_output = self.get_reward_model_output(
                        env_output,
                        send_channel=reward_channel,
                        recv_channel=input_channel,
                        stage_id=stage_id,
                        last_run=last_run,
                    )
                    if reward_model_output is not None:
                        env_metrics["reward_model_output"].append(
                            reward_model_output.detach().float().reshape(-1).cpu()
                        )
                terminal_rollout_batch = deferred_terminal_rollout_batches.pop(
                    stage_id, None
                )
                if terminal_rollout_batch is not None:
                    if self._rank == 0:
                        self.log_info(
                            "TERMINAL_REWARD_BARRIER "
                            f"epoch={epoch} stage={stage_id} reward_complete=true"
                        )
                    self.send_to(
                        group_name=self.cfg.rollout.group_name,
                        channel=rollout_channel,
                        data=terminal_rollout_batch,
                        mode="train",
                        tag="rollout_results",
                        decoupled_mode=self.env_decoupled_mode,
                    )
                rollout_result = self.recv_from(
                    group_name=self.cfg.rollout.group_name,
                    channel=input_channel,
                    tag="train_rollout_results",
                    batch_size=self.train_batch_size,
                    merge_fn=RolloutResult.merge_rollout_results,
                    infer_batch_size_fn=self._infer_rollout_batch_size,
                    decoupled_mode=self.env_decoupled_mode,
                )
                rewards = self.compute_bootstrap_rewards(
                    env_output, rollout_result.bootstrap_values, reward_model_output
                )
                if delay_external_episode_metrics:
                    self.record_external_reward_env_metrics(
                        env_metrics,
                        env_output,
                        reward_model_output,
                    )
                chunk_step_result = ChunkStepResult(
                    prev_values=(
                        rollout_result.prev_values if self.collect_prev_infos else None
                    ),
                    dones=env_output.dones,
                    truncations=env_output.truncations,
                    terminations=env_output.terminations,
                    rewards=rewards,
                )
                self.rollout_results[stage_id].append_step_result(chunk_step_result)
                if (
                    self.reward_mode == "history_buffer"
                    and self.history_reward_assign
                    and reward_model_output is not None
                ):
                    self.assign_history_reward(stage_id, reward_model_output)

            if deferred_terminal_rollout_batches:
                raise RuntimeError(
                    "not all deferred terminal rollout observations were sent"
                )

            self._run_task2_imagined_startup_canary()

            if self.use_training_pipeline and actor_channel is not None:
                await self.send_rollout_trajectories_pipeline(
                    self.rollout_results, actor_channel
                )
                self.rollout_results: list[EmbodiedRolloutResult] = [
                    EmbodiedRolloutResult(
                        max_episode_length=self.cfg.env.train.max_episode_steps,
                    )
                    for _ in range(self.stage_num)
                ]

            self.store_last_obs_and_intervened_info(env_outputs)
            self.finish_rollout()

        if not self.use_training_pipeline and actor_channel is not None:
            for stage_id in range(self.stage_num):
                await self.send_rollout_trajectories(
                    self.rollout_results[stage_id], actor_channel, stage_id
                )
            # reduce memory peak
            self.rollout_results = []
            gc.collect()

        for key, value in env_metrics.items():
            env_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        return env_metrics

    @Worker.timer("interact")
    async def interact(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        reward_channel: Channel | None,
        actor_channel: Channel | None = None,
        rollout_attempt_id: int | None = None,
        rollout_epoch: int | None = None,
        rollout_task_ids_by_rank: dict[int, tuple[int, ...]] | None = None,
        rollout_reset_state_ids_by_rank: dict[int, tuple[int, ...]] | None = None,
        rollout_queue_entries_by_rank: dict[int, tuple[dict[str, int], ...]]
        | None = None,
        defer_offload: bool = False,
    ):
        env_metrics = await self._run_interact_once(
            input_channel,
            rollout_channel,
            reward_channel,
            actor_channel,
            cooperative_yield=False,
            rollout_attempt_id=rollout_attempt_id,
            rollout_epoch=rollout_epoch,
            rollout_task_ids_by_rank=rollout_task_ids_by_rank,
            rollout_reset_state_ids_by_rank=rollout_reset_state_ids_by_rank,
            rollout_queue_entries_by_rank=rollout_queue_entries_by_rank,
        )

        for env in self.env_list:
            if self.train_enable_offload and not defer_offload:
                env.offload()

        return env_metrics

    @Worker.timer("env/offload_after_batch")
    def offload_after_rollout_batch(self) -> dict[str, int]:
        """Offload the WM once all trajectories have received terminal RM scores."""
        if not self.train_enable_offload:
            raise RuntimeError("WM batch offload requires env.train.enable_offload")
        for env in self.env_list:
            env.offload()
        clear_memory()
        return {
            "rank": int(self._rank),
            "allocated_bytes": int(self.torch_platform.memory_allocated()),
            "reserved_bytes": int(self.torch_platform.memory_reserved()),
        }

    def evaluate(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        evaluation_step: int | None = None,
    ):
        eval_metrics = defaultdict(list)
        capture_task2_identity = is_cosmos3_libero_spatial_task2_eval_config(
            self.cfg.env.eval
        )
        for env in self.eval_env_list:
            env.capture_exact_eval_diagnostics = capture_task2_identity

        for eval_rollout_epoch in range(self.eval_rollout_epoch):
            if not self.cfg.env.eval.auto_reset or eval_rollout_epoch == 0:
                for stage_id in range(self.stage_num):
                    self.eval_env_list[stage_id].is_start = True
                    self.eval_prev_done[stage_id] = torch.zeros(
                        self.eval_num_envs_per_stage, dtype=torch.bool
                    )
                    extracted_obs, infos = self.eval_env_list[stage_id].reset()
                    env_output = EnvOutput(
                        obs=extracted_obs,
                        final_obs=(
                            infos["final_observation"]
                            if "final_observation" in infos
                            else None
                        ),
                    )
                    env_batch = env_output.to_dict()
                    self.send_to(
                        group_name=self.cfg.rollout.group_name,
                        channel=rollout_channel,
                        data={
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                        mode="eval",
                        tag="rollout_results",
                        decoupled_mode=self.env_decoupled_mode,
                    )

            for eval_step in range(self.n_eval_chunk_steps):
                for stage_id in range(self.stage_num):
                    rollout_results = self.recv_from(
                        group_name=self.cfg.rollout.group_name,
                        channel=input_channel,
                        tag="eval_rollout_results",
                        batch_size=self.eval_batch_size,
                        infer_batch_size_fn=self._infer_rollout_batch_size
                        if self.env_decoupled_mode
                        else None,
                        decoupled_mode=self.env_decoupled_mode,
                    )
                    raw_chunk_actions = (
                        rollout_results.actions
                        if hasattr(rollout_results, "actions")
                        else rollout_results
                    )
                    if isinstance(raw_chunk_actions, torch.Tensor):
                        raw_chunk_actions = raw_chunk_actions.detach().cpu().numpy()
                    else:
                        raw_chunk_actions = np.asarray(raw_chunk_actions)
                    env_output, env_info = self.env_evaluate_step(
                        raw_chunk_actions, stage_id
                    )

                    for key, value in env_info.items():
                        eval_metrics[key].append(value)

                    if self.cfg.env.eval.auto_reset:
                        if (
                            eval_rollout_epoch == self.eval_rollout_epoch - 1
                            and eval_step == self.n_eval_chunk_steps - 1
                        ):
                            continue
                    else:
                        if eval_step == self.n_eval_chunk_steps - 1:
                            continue
                    env_batch = env_output.to_dict()
                    self.send_to(
                        group_name=self.cfg.rollout.group_name,
                        channel=rollout_channel,
                        data={
                            "obs": env_batch["obs"],
                            "final_obs": env_batch["final_obs"],
                        },
                        mode="eval",
                        tag="rollout_results",
                        decoupled_mode=self.env_decoupled_mode,
                    )

            self.finish_rollout(mode="eval")
        diagnostic_records = self._maybe_write_n2_libero_eval_results(
            evaluation_step=evaluation_step
        )
        self._maybe_write_panda_dreamdojo_eval_results(evaluation_step=evaluation_step)
        for stage_id in range(self.stage_num):
            if capture_task2_identity:
                self.eval_env_list[stage_id].capture_exact_eval_diagnostics = False
            if self.eval_enable_offload:
                self.eval_env_list[stage_id].offload()

        for key, value in eval_metrics.items():
            eval_metrics[key] = torch.cat(value, dim=0).contiguous().cpu()

        if capture_task2_identity:
            return {
                "metrics": dict(eval_metrics),
                "rank": int(self._rank),
                "task2_exact_diagnostic_records": diagnostic_records,
            }
        return eval_metrics

    def evaluate_task2_imagined(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        evaluation_step: int,
    ) -> dict[str, Any]:
        """Run deterministic Policy->FD exact-50 scoring on the sealed x0 pool."""
        if self.cfg.env.train.env_type != "cosmos3_edge_imagined_task2":
            raise RuntimeError("Task2 imagined evaluation requires its training env")
        if (
            type(evaluation_step) is not int
            or evaluation_step not in range(0, 201, 10)
            or len(self.env_list) != 1
            or self.stage_num != 1
            or self.train_num_envs_per_stage != 8
            or self._world_size != 8
        ):
            raise RuntimeError("Task2 imagined exact-50 evaluation geometry differs")
        env = self.env_list[0]
        positions = int(self._rank) * 8 + np.arange(8, dtype=np.int64)
        valid = positions < 50
        valid_tensor = torch.from_numpy(valid.copy())
        canonical_ids = np.where(valid, positions, 49).astype(np.int64)
        set_rng_identity = get_env_attr(env, "set_rollout_policy_rng_identity")
        reset_for_evaluation = get_env_attr(
            env, "reset_for_deterministic_evaluation"
        )
        if not callable(set_rng_identity) or not callable(reset_for_evaluation):
            raise TypeError("Task2 imagined evaluation APIs are missing")
        set_rng_identity(
            trajectory_slot_base=int(self._rank) * 8,
            episode_index=0,
        )
        extracted_obs, _infos = reset_for_evaluation(canonical_ids)
        env_output = EnvOutput(obs=extracted_obs, final_obs=None)
        env_batch = env_output.to_dict()
        self.send_to(
            group_name=self.cfg.rollout.group_name,
            channel=rollout_channel,
            data={"obs": env_batch["obs"], "final_obs": env_batch["final_obs"]},
            tag="task2_imagined_eval_rollout_results",
            decoupled_mode=self.env_decoupled_mode,
        )

        terminal_info = None
        for chunk_index in range(15):
            rollout_result = self.recv_from(
                group_name=self.cfg.rollout.group_name,
                channel=input_channel,
                tag="task2_imagined_eval_rollout_results",
                batch_size=self.train_batch_size,
                infer_batch_size_fn=self._infer_rollout_batch_size,
                decoupled_mode=self.env_decoupled_mode,
            )
            if not isinstance(rollout_result, RolloutResult):
                raise TypeError("Task2 imagined evaluator requires RolloutResult")
            fd_actions, _executed_libero7 = task2_imagined_fd_action_batch(
                rollout_result.forward_inputs,
                rollout_result.actions,
                model_type=self.model_cfg.model_type,
                num_action_chunks=self.model_cfg.num_action_chunks,
                action_dim=self.model_cfg.action_dim,
                policy=self.model_cfg.get("policy_setup", None),
            )
            env_output, env_info = self.env_interact_step(fd_actions, 0)
            if chunk_index == 14:
                terminal_info = env_info
                continue
            env_batch = env_output.to_dict()
            self.send_to(
                group_name=self.cfg.rollout.group_name,
                channel=rollout_channel,
                data={
                    "obs": env_batch["obs"],
                    "final_obs": env_batch["final_obs"],
                },
                tag="task2_imagined_eval_rollout_results",
                decoupled_mode=self.env_decoupled_mode,
            )
        if terminal_info is None:
            raise AssertionError("Task2 imagined evaluator omitted terminal info")
        repeat_verifier = get_env_attr(env, "verify_task2_rm_repeat_consistency")
        if not callable(repeat_verifier):
            raise TypeError("Task2 imagined evaluator omitted RM repeat verifier")
        repeat_report = repeat_verifier()
        if repeat_report.get("consistent") is not True:
            raise RuntimeError("Task2 imagined evaluator RM repeat differed")

        result = {
            "evaluation_step": evaluation_step,
            "rank": int(self._rank),
            "reset_state_id": torch.from_numpy(positions[valid].copy()),
            "rm_episode_score": terminal_info["rm_episode_score"][valid_tensor].clone(),
            "binary_trigger": terminal_info["binary_trigger"][valid_tensor].clone(),
            "imagined_reward": terminal_info["imagined_reward"][valid_tensor].clone(),
            "action_abs_max": terminal_info["action_abs_max"][valid_tensor].clone(),
            "action_abs_ge_0_999_rate": terminal_info[
                "action_abs_ge_0_999_rate"
            ][valid_tensor].clone(),
            "action_abs_gt_1_rate": terminal_info["action_abs_gt_1_rate"][
                valid_tensor
            ].clone(),
            "action_abs_gt_3_rate": terminal_info["action_abs_gt_3_rate"][
                valid_tensor
            ].clone(),
            "action_nonfinite_count": terminal_info["action_nonfinite_count"][
                valid_tensor
            ].clone(),
            "fd_seconds": float(terminal_info["fd_seconds"][0].item()),
            "rm_seconds": float(terminal_info["rm_seconds"][0].item()),
            "rm_repeat_consistency": dict(repeat_report),
        }
        if self.train_enable_offload:
            env.offload()
        return result

    def evaluate_task2_paired_audit(
        self,
        input_channel: Channel,
        rollout_channel: Channel,
        evaluation_step: int,
    ) -> dict[str, Any]:
        """Pair real Task2 actions with FD replay and frozen-RM scoring."""
        if (
            self.cfg.env.train.env_type != "cosmos3_edge_imagined_task2"
            or evaluation_step not in {0, 100, 200}
            or self._world_size != 8
            or self.stage_num != 1
            or self.eval_num_envs_per_stage != 4
            or self.eval_rollout_epoch != 2
            or len(self.env_list) != 1
            or len(self.eval_env_list) != 1
        ):
            raise RuntimeError("Task2 paired-audit environment geometry differs")
        imagined_env = self.env_list[0]
        simulator_env = self.eval_env_list[0]
        for name in (
            "run_open_loop_paired_audit",
            "score_real_paired_audit",
        ):
            if not callable(get_env_attr(imagined_env, name)):
                raise TypeError(f"Task2 paired audit imagined env omitted {name}")

        original = {
            "auto_reset": simulator_env.auto_reset,
            "continue_after_success": simulator_env.continue_after_success,
            "ignore_terminations": simulator_env.ignore_terminations,
            "render_chunk_boundary_only": simulator_env.render_chunk_boundary_only,
        }
        records = []
        ab_evidence_path: str | None = None
        try:
            simulator_env.auto_reset = False
            simulator_env.continue_after_success = True
            simulator_env.ignore_terminations = True
            simulator_env.render_chunk_boundary_only = False
            simulator_env.is_start = False
            for wave in range(2):
                canonical_ids, valid = task2_exact50_rank_wave_ids(
                    int(self._rank), wave
                )
                trajectory_slots = (
                    int(self._rank) * 4 + np.arange(4, dtype=np.int64)
                )
                transport_ids = canonical_ids + 100
                set_rng_identity = get_env_attr(
                    simulator_env, "set_evaluation_policy_rng_identity"
                )
                if not callable(set_rng_identity):
                    raise TypeError(
                        "Task2 paired simulator omitted evaluation RNG identity API"
                    )
                set_rng_identity(
                    trajectory_slot_base=int(self._rank) * 4,
                    episode_index=wave,
                )
                expected_reset_seeds = task2_standalone_exact50_reset_seeds(
                    simulator_env.seed, valid
                )
                reset_env_idx = np.flatnonzero(valid).astype(np.int64)
                initial_obs, _ = simulator_env.reset(
                    env_idx=reset_env_idx,
                    reset_state_ids=transport_ids[valid],
                )
                observed_reset_seeds = np.asarray(
                    get_env_attr(simulator_env, "_last_simulator_reset_seeds"),
                    dtype=np.int64,
                ).copy()
                if (
                    observed_reset_seeds.shape != (4,)
                    or not np.array_equal(
                        observed_reset_seeds[valid], expected_reset_seeds[valid]
                    )
                ):
                    raise RuntimeError(
                        "Task2 paired simulator reset seed identity differs"
                    )
                rng_field_names = (
                    "task_id",
                    "init_state_id",
                    "chunk_index",
                    "trajectory_slot",
                    "episode_index",
                )
                observed_rng_fields = {}
                for field_name in rng_field_names:
                    tensor = initial_obs.get(f"__n2_action_rng_{field_name}")
                    if not isinstance(tensor, torch.Tensor) or tensor.shape != (4,):
                        raise RuntimeError(
                            "Task2 paired simulator RNG observation differs"
                        )
                    observed_rng_fields[field_name] = (
                        tensor.detach().cpu().numpy().astype(np.int64, copy=True)
                    )
                observed_rng_identities = [
                    {
                        field_name: int(values[lane])
                        for field_name, values in observed_rng_fields.items()
                    }
                    for lane in range(4)
                ]
                for lane in np.flatnonzero(valid):
                    expected_rng_identity = {
                        "chunk_index": 0,
                        "episode_index": wave,
                        "init_state_id": int(canonical_ids[lane]),
                        "task_id": 2,
                        "trajectory_slot": int(trajectory_slots[lane]),
                    }
                    if observed_rng_identities[lane] != expected_rng_identity:
                        raise RuntimeError(
                            "Task2 paired simulator Policy RNG identity differs"
                        )
                real_initial_front = (
                    initial_obs["main_images"].detach().cpu().numpy().copy()
                )
                real_initial_wrist = (
                    initial_obs["wrist_images"].detach().cpu().numpy().copy()
                )
                env_output = EnvOutput(obs=initial_obs, final_obs=None)
                env_batch = env_output.to_dict()
                self.send_to(
                    group_name=self.cfg.rollout.group_name,
                    channel=rollout_channel,
                    data={
                        "obs": env_batch["obs"],
                        "final_obs": env_batch["final_obs"],
                    },
                    tag="task2_paired_audit_rollout_results",
                    decoupled_mode=self.env_decoupled_mode,
                )

                raw_fd_chunks = []
                full_action_chain_chunks = []
                simulator_action_chunks = []
                real_front_chunks = []
                real_wrist_chunks = []
                reward_chunks = []
                for chunk_index in range(15):
                    rollout_result = self.recv_from(
                        group_name=self.cfg.rollout.group_name,
                        channel=input_channel,
                        tag="task2_paired_audit_rollout_results",
                        batch_size=self.eval_batch_size,
                        infer_batch_size_fn=self._infer_rollout_batch_size,
                        decoupled_mode=self.env_decoupled_mode,
                    )
                    if not isinstance(rollout_result, RolloutResult):
                        raise TypeError("Task2 paired audit requires RolloutResult")
                    full_action_chain = rollout_result.forward_inputs[
                        "action_chain"
                    ]
                    replay_chain_before = full_action_chain.clone()
                    raw_fd_actions, simulator_actions = task2_imagined_fd_action_batch(
                        rollout_result.forward_inputs,
                        rollout_result.actions,
                        model_type=self.model_cfg.model_type,
                        num_action_chunks=self.model_cfg.num_action_chunks,
                        action_dim=self.model_cfg.action_dim,
                        policy=self.model_cfg.get("policy_setup", None),
                    )
                    raw_fd_actions = raw_fd_actions.cpu()
                    if not torch.equal(full_action_chain, replay_chain_before):
                        raise RuntimeError(
                            "Task2 FD adapter mutated the 64D replay action chain"
                        )
                    full_action_chain_chunks.append(
                        full_action_chain.detach().cpu().numpy().copy()
                    )
                    if simulator_actions.shape != (4, 16, 7):
                        raise RuntimeError("Task2 paired simulator actions differ")
                    (
                        obs_list,
                        chunk_rewards,
                        _terminations,
                        _truncations,
                        _infos,
                    ) = simulator_env.chunk_step(simulator_actions)
                    if len(obs_list) != 16 or any(obs is None for obs in obs_list):
                        raise RuntimeError(
                            "Task2 paired simulator did not render all 16 frames"
                        )
                    real_front_chunks.append(
                        np.stack(
                            [
                                obs["main_images"].detach().cpu().numpy()
                                for obs in obs_list
                            ],
                            axis=1,
                        )
                    )
                    real_wrist_chunks.append(
                        np.stack(
                            [
                                obs["wrist_images"].detach().cpu().numpy()
                                for obs in obs_list
                            ],
                            axis=1,
                        )
                    )
                    raw_fd_chunks.append(raw_fd_actions.numpy())
                    simulator_action_chunks.append(simulator_actions.copy())
                    reward_chunks.append(chunk_rewards.detach().cpu().numpy())
                    if chunk_index != 14:
                        next_obs = obs_list[-1]
                        self.send_to(
                            group_name=self.cfg.rollout.group_name,
                            channel=rollout_channel,
                            data={"obs": next_obs, "final_obs": None},
                            tag="task2_paired_audit_rollout_results",
                            decoupled_mode=self.env_decoupled_mode,
                        )

                real_front = np.concatenate(real_front_chunks, axis=1)
                real_wrist = np.concatenate(real_wrist_chunks, axis=1)
                raw_fd_actions = np.concatenate(raw_fd_chunks, axis=1).astype(
                    np.float32, copy=False
                )
                full_action_chains = np.stack(
                    full_action_chain_chunks, axis=1
                )
                simulator_actions = np.concatenate(
                    simulator_action_chunks, axis=1
                ).astype(np.float32, copy=False)
                rewards = np.concatenate(reward_chunks, axis=1)
                if (
                    real_front.shape != (4, 240, 256, 256, 3)
                    or real_wrist.shape != (4, 240, 256, 256, 3)
                    or raw_fd_actions.shape != (4, 240, 10)
                    or full_action_chains.shape[0] != 4
                    or full_action_chains.shape[1] != 15
                    or tuple(full_action_chains.shape[3:]) != (16, 64)
                    or simulator_actions.shape != (4, 240, 7)
                    or rewards.shape != (4, 240)
                ):
                    raise RuntimeError("Task2 paired real trajectory geometry differs")

                padding = np.arange(8, dtype=np.int64) % 4
                padded_ids = canonical_ids[padding]
                padded_actions = np.ascontiguousarray(raw_fd_actions[padding])
                padded_initial_front = np.ascontiguousarray(
                    real_initial_front[padding]
                )
                padded_initial_wrist = np.ascontiguousarray(
                    real_initial_wrist[padding]
                )
                open_loop = imagined_env.run_open_loop_paired_audit(
                    padded_ids,
                    padded_actions,
                    initial_front=padded_initial_front,
                    initial_wrist=padded_initial_wrist,
                )
                if not np.array_equal(
                    real_initial_front,
                    np.asarray(open_loop["initial_front"])[:4],
                ) or not np.array_equal(
                    real_initial_wrist,
                    np.asarray(open_loop["initial_wrist"])[:4],
                ):
                    raise RuntimeError(
                        "Task2 paired simulator and FD open-loop x0 pixels differ"
                    )

                from dreamrl_cosmos3.joint_policy_fd.dataset import (
                    _axisangle7_to_rot6d10,
                )

                authoritative_raw10 = np.empty_like(raw_fd_actions)
                for lane in range(4):
                    for chunk_index in range(15):
                        start = chunk_index * 16
                        stop = start + 16
                        authoritative_raw10[lane, start:stop] = (
                            _axisangle7_to_rot6d10(
                                np.ascontiguousarray(
                                    simulator_actions[lane, start:stop]
                                )
                            )
                            .cpu()
                            .numpy()
                        )
                if not np.array_equal(raw_fd_actions, authoritative_raw10):
                    raise RuntimeError(
                        "Task2 FD raw10 differs from authoritative executed LIBERO7 "
                        "conversion"
                    )

                if evaluation_step == 0 and int(self._rank) == 0 and wave == 0:
                    old_model10 = np.ascontiguousarray(
                        full_action_chains[:, :, -1, :, :10].reshape(4, 240, 10),
                        dtype=np.float32,
                    )
                    if np.array_equal(old_model10, raw_fd_actions):
                        raise RuntimeError(
                            "Task2 old model-space and fixed raw10 paths are identical"
                        )
                    padded_old_model10 = np.ascontiguousarray(
                        old_model10[padding]
                    )
                    old_open_loop = imagined_env.run_open_loop_paired_audit(
                        padded_ids,
                        padded_old_model10,
                        initial_front=padded_initial_front,
                        initial_wrist=padded_initial_wrist,
                    )
                    if not np.array_equal(
                        padded_initial_front,
                        np.asarray(old_open_loop["initial_front"]),
                    ) or not np.array_equal(
                        padded_initial_wrist,
                        np.asarray(old_open_loop["initial_wrist"]),
                    ):
                        raise RuntimeError("Task2 A/B old path x0 pixels differ")
                    ab_evidence_path = str(
                        _write_task2_fd_action_coordinate_ab_evidence(
                            fixed_open_loop=open_loop,
                            fixed_raw10=padded_actions,
                            full_action_chain=np.ascontiguousarray(
                                full_action_chains[padding]
                            ),
                            initial_front=padded_initial_front,
                            initial_wrist=padded_initial_wrist,
                            old_model10=padded_old_model10,
                            old_open_loop=old_open_loop,
                            executed_libero7=np.ascontiguousarray(
                                simulator_actions[padding]
                            ),
                        )
                    )
                real_scores = imagined_env.score_real_paired_audit(
                    np.ascontiguousarray(real_front[padding]),
                    np.ascontiguousarray(real_wrist[padding]),
                )
                fd_front = np.asarray(open_loop["front"])[:4]
                fd_wrist = np.asarray(open_loop["wrist"])[:4]
                fd_score_values = torch.as_tensor(
                    open_loop["rm_episode_score"]
                ).float()[:4]
                fd_binary_values = torch.as_tensor(
                    open_loop["binary_trigger"]
                ).bool()[:4]
                real_score_values = torch.as_tensor(
                    real_scores["rm_episode_score"]
                ).float()[:4]
                real_binary_values = torch.as_tensor(
                    real_scores["binary_trigger"]
                ).bool()[:4]
                for lane in np.flatnonzero(valid).tolist():
                    front_metrics = _task2_paired_view_metrics(
                        real_front[lane], fd_front[lane]
                    )
                    wrist_metrics = _task2_paired_view_metrics(
                        real_wrist[lane], fd_wrist[lane]
                    )
                    positive_steps = np.flatnonzero(rewards[lane] > 0)
                    first_success_step = (
                        None
                        if positive_steps.size == 0
                        else int(positive_steps[0]) + 1
                    )
                    action_steps = 240 if first_success_step is None else first_success_step
                    action_chunks = (action_steps + 15) // 16
                    records.append(
                        {
                            "action_steps_hashed": action_steps,
                            "actions_full64_chain_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    full_action_chains[lane, :action_chunks]
                                ).tobytes()
                            ).hexdigest(),
                            "actions_raw10_sha256": hashlib.sha256(
                                raw_fd_actions[lane].tobytes()
                            ).hexdigest(),
                            "actions_raw10_executed_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    raw_fd_actions[lane, :action_steps]
                                ).tobytes()
                            ).hexdigest(),
                            "actions_simulator7_sha256": hashlib.sha256(
                                simulator_actions[lane].tobytes()
                            ).hexdigest(),
                            "actions_simulator7_executed_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    simulator_actions[lane, :action_steps]
                                ).tobytes()
                            ).hexdigest(),
                            "chunk_count": action_chunks,
                            "env_lane": lane,
                            "env_rank": int(self._rank),
                            "fd_prediction": bool(fd_binary_values[lane].item()),
                            "fd_rm_score": float(fd_score_values[lane].item()),
                            "first_success_step": first_success_step,
                            "front": front_metrics,
                            "front_x0_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    real_initial_front[lane]
                                ).tobytes()
                            ).hexdigest(),
                            "init_state_id": int(canonical_ids[lane]),
                            "initial_observation_source": open_loop[
                                "initial_observation_source"
                            ],
                            "policy_rng_identity": observed_rng_identities[lane],
                            "policy_version": evaluation_step,
                            "real_prediction": bool(
                                real_binary_values[lane].item()
                            ),
                            "real_rm_score": float(
                                real_score_values[lane].item()
                            ),
                            "real_success": bool(positive_steps.size > 0),
                            "reset_state_id": int(canonical_ids[lane]),
                            "simulator_reset_seed": int(
                                observed_reset_seeds[lane]
                            ),
                            "task_id": 2,
                            "transport_reset_state_id": int(
                                transport_ids[lane]
                            ),
                            "wave": wave,
                            "wrist": wrist_metrics,
                            "wrist_x0_sha256": hashlib.sha256(
                                np.ascontiguousarray(
                                    real_initial_wrist[lane]
                                ).tobytes()
                            ).hexdigest(),
                        }
                    )
        finally:
            for name, value in original.items():
                setattr(simulator_env, name, value)
            if self.train_enable_offload:
                imagined_env.offload()
            if self.eval_enable_offload:
                simulator_env.offload()
        return {
            "fd_action_coordinate_ab_evidence": ab_evidence_path,
            "evaluation_step": evaluation_step,
            "rank": int(self._rank),
            "records": records,
        }

    def _is_formal_n2_libero_eval(self) -> bool:
        env_cfg = self.cfg.env.eval
        model_type = self.model_cfg.model_type
        if model_type == "gr00t_n2":
            exact_protocol = is_n2_libero_spatial_parity_config(env_cfg)
            expected_logprob_action_dim = 7
        elif model_type == "cosmos3":
            fresh_screen = is_cosmos3_libero_spatial_screen_eval_config(env_cfg)
            exact_protocol = (
                fresh_screen
                or is_cosmos3_libero_spatial_task4_eval_config(env_cfg)
                or is_cosmos3_libero_spatial_task2_eval_config(env_cfg)
                or is_cosmos3_libero_spatial_exact500_eval_config(env_cfg)
            )
            expected_logprob_action_dim = 10
        else:
            return False
        return (
            exact_protocol
            and self.model_cfg.num_action_chunks == 16
            and self.model_cfg.action_dim == 7
            and self.model_cfg.logprob_action_dim == expected_logprob_action_dim
        )

    def _maybe_write_n2_libero_eval_results(
        self, evaluation_step: int | None = None
    ) -> list[dict]:
        if self._is_formal_n2_libero_eval():
            return self._write_n2_libero_eval_results(
                evaluation_step=evaluation_step
            )
        return []

    def _write_n2_libero_eval_results(
        self, evaluation_step: int | None = None
    ) -> list[dict]:
        local_diagnostic_records = []
        try:
            local_records = []
            for env in self.eval_env_list:
                local_records.extend(env.get_completed_episode_records())
                if env.capture_exact_eval_diagnostics:
                    local_diagnostic_records.extend(
                        {**record, "env_rank": int(self._rank)}
                        for record in env.get_exact_eval_diagnostic_records()
                    )
            local_envelope = {"ok": True, "records": local_records, "diagnostics": local_diagnostic_records}
        except BaseException as error:
            local_envelope = {
                "ok": False,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }

        ranks = list(range(self._world_size))
        outcome = None
        if self._rank == 0:
            try:
                envelopes = [local_envelope]
                for source_rank in ranks[1:]:
                    envelopes.append(
                        self.recv(
                            src_group_name=self._group_name,
                            src_rank=source_rank,
                        )
                    )
                failed_rank = next(
                    (
                        rank
                        for rank, envelope in enumerate(envelopes)
                        if not envelope["ok"]
                    ),
                    None,
                )
                if failed_rank is not None:
                    envelope = envelopes[failed_rank]
                    outcome = {
                        "ok": False,
                        "error": (
                            f"rank {failed_rank} {envelope['error_type']}: "
                            f"{envelope['error_message']}"
                        ),
                    }
                else:
                    records = [
                        record
                        for envelope in envelopes
                        for record in envelope["records"]
                    ]
                    output_root = (
                        Path(self.cfg.runner.logger.log_path) / "canonical_results"
                    )
                    if not getattr(self, "only_eval", True):
                        if evaluation_step is None or evaluation_step < 0:
                            raise ValueError(
                                "training LIBERO evaluation requires a non-negative "
                                "evaluation_step"
                            )
                        output_root /= f"step-{evaluation_step:08d}"
                    env_cfg = getattr(getattr(self.cfg, "env", None), "eval", None)
                    model_type = getattr(
                        getattr(self, "model_cfg", None),
                        "model_type",
                        "gr00t_n2",
                    )
                    task4_eval = False
                    task2_eval = False
                    exact500_eval = False
                    if model_type == "cosmos3":
                        task4_eval = is_cosmos3_libero_spatial_task4_eval_config(
                            env_cfg
                        )
                        task2_eval = is_cosmos3_libero_spatial_task2_eval_config(
                            env_cfg
                        )
                        exact500_eval = (
                            is_cosmos3_libero_spatial_exact500_eval_config(env_cfg)
                        )
                        if task4_eval:
                            expected_tasks = [COSMOS3_LIBERO_SPATIAL_TASK4_NAME]
                            expected_init_state_ids = range(50)
                        elif task2_eval:
                            expected_tasks = [COSMOS3_LIBERO_SPATIAL_TASK2_NAME]
                            expected_init_state_ids = range(50)
                        elif exact500_eval:
                            expected_tasks = COSMOS3_LIBERO_SPATIAL_TASKS
                            expected_init_state_ids = range(50)
                        elif is_cosmos3_libero_spatial_screen_eval_config(env_cfg):
                            expected_tasks = COSMOS3_LIBERO_SPATIAL_TASKS
                            expected_init_state_ids = (
                                COSMOS3_LIBERO_SPATIAL_SCREEN_INIT_STATE_IDS
                            )
                        else:
                            raise ValueError(
                                "unsupported formal Cosmos3 LIBERO evaluation config"
                            )
                    else:
                        expected_tasks = (
                            LIBERO_SPATIAL_TASKS
                            if env_cfg is None
                            else n2_libero_spatial_expected_tasks(env_cfg)
                        )
                        expected_init_state_ids = range(50)
                    publication = write_raw_results(
                        records=records,
                        output_root=output_root,
                        expected_tasks=expected_tasks,
                        expected_init_state_ids=expected_init_state_ids,
                    )
                    paired_snapshot = self.model_cfg.get("cosmos3", {}).get(
                        "paired_eval_snapshot"
                    )
                    if paired_snapshot:
                        from rlinf.utils.task2_paired_io import publish_eval_result

                        publish_eval_result(
                            output_root, str(paired_snapshot),
                            [row for envelope in envelopes for row in envelope["diagnostics"]],
                        )
                    elif model_type == "cosmos3":
                        provenance_path = (
                            Path(self.cfg.runner.logger.log_path)
                            / "code_provenance_receipt.json"
                        )
                        code_provenance = json.loads(
                            provenance_path.read_text(encoding="utf-8")
                        )
                        if os.environ.get("COSMOS3_CODE_PROVENANCE_ROOT") != (
                            code_provenance.get("provenance_uri")
                        ):
                            raise RuntimeError(
                                "Cosmos3 result provenance does not match the "
                                "launch contract"
                            )
                        cosmos_cfg = self.model_cfg.cosmos3
                        eval_weights_uri = cosmos_cfg.get("eval_weights_uri")
                        eval_weights_path = cosmos_cfg.get("eval_weights_path")
                        if eval_weights_uri and eval_weights_path:
                            raise RuntimeError(
                                "Cosmos3 eval weight URI and path are mutually exclusive"
                            )
                        eval_weights = None
                        live_eval_sync = None
                        global_step = 0
                        if eval_weights_uri:
                            global_step = cosmos_cfg.get("eval_weights_global_step")
                            eval_weights = validate_s3_eval_weights(
                                str(eval_weights_uri),
                                expected_global_step=global_step,
                                expected_key_count=int(
                                    cosmos_cfg.eval_weights_key_count
                                ),
                                expected_weight_source="raw_actor",
                            )
                        elif eval_weights_path:
                            global_step = cosmos_cfg.get("eval_weights_global_step")
                            eval_weights = validate_local_cosmos3_eval_weights(
                                str(eval_weights_path),
                                expected_global_step=global_step,
                                expected_key_count=int(
                                    cosmos_cfg.eval_weights_key_count
                                ),
                                expected_sha256=str(
                                    cosmos_cfg.eval_weights_sha256
                                ),
                                expected_size_bytes=int(
                                    cosmos_cfg.eval_weights_size_bytes
                                ),
                                verify_sha256=False,
                            )
                        elif not getattr(self, "only_eval", True):
                            global_step = evaluation_step
                            if global_step > 0:
                                live_sync_cfg = self.cfg.runner.get(
                                    "eval_sync_fingerprint_gate", {}
                                )
                                if not bool(live_sync_cfg.get("enabled", False)):
                                    raise RuntimeError(
                                        "training Cosmos3 evaluation requires the "
                                        "live-sync fingerprint gate"
                                    )
                                live_eval_sync = (
                                    validate_cosmos3_live_eval_sync_receipt(
                                        cosmos3_live_eval_sync_receipt_path(
                                            self.cfg.runner.logger.log_path,
                                            global_step,
                                        ),
                                        expected_global_step=global_step,
                                        expected_actor_ranks=int(
                                            live_sync_cfg.expected_actor_ranks
                                        ),
                                        expected_rollout_ranks=int(
                                            live_sync_cfg.expected_rollout_ranks
                                        ),
                                    )
                                )
                        if exact500_eval:
                            result_writer = (
                                write_cosmos3_spatial_exact500_result_completion
                            )
                        elif task2_eval:
                            result_writer = write_cosmos3_task2_result_completion
                        else:
                            result_writer = write_cosmos3_task4_result_completion
                        if task4_eval or task2_eval or exact500_eval:
                            result_writer(
                                output_root,
                                raw_result_hashes=publication.hashes,
                                protocol=str(env_cfg.protocol),
                                global_step=global_step,
                                model_path=str(self.model_cfg.model_path),
                                eval_weights=eval_weights,
                                code_provenance=code_provenance,
                                submission_id=os.environ["SUBMISSION_ID"],
                                workflow_id=os.environ["WORKFLOW_ID"],
                                live_eval_sync=live_eval_sync,
                            )
                    outcome = {"ok": True, "error": None}
            except BaseException as error:
                outcome = {"ok": False, "error": str(error)}
        else:
            self.send(
                local_envelope,
                dst_group_name=self._group_name,
                dst_rank=0,
            )

        if self._world_size > 1:
            outcome = self.broadcast(
                outcome,
                groups=[(self._group_name, ranks)],
                src=(self._group_name, 0),
            )
        if not outcome["ok"]:
            raise RuntimeError(outcome["error"])
        for env in self.eval_env_list:
            env.clear_completed_episode_records()
        return local_diagnostic_records

    def _is_formal_panda_dreamdojo_eval(self) -> bool:
        env_cfg = self.cfg.env.eval
        if env_cfg.get("protocol") != "panda-dreamdojo-rm-v1":
            return False
        required = {
            "env_type": "dreamdojo_actor",
            "is_eval": True,
            "use_ordered_reset_state_ids": True,
            "group_size": 1,
        }
        mismatches = {
            key: env_cfg.get(key)
            for key, expected in required.items()
            if env_cfg.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"formal Panda DreamDojo config mismatch: {mismatches}")
        episode_count = int(env_cfg.reset_episode_end) - int(
            env_cfg.reset_episode_start
        )
        total_records = int(env_cfg.total_num_envs) * int(env_cfg.rollout_epoch)
        if episode_count != 500 or total_records != 512:
            raise ValueError(
                "formal Panda DreamDojo evaluation requires exact val500 coverage"
            )
        return True

    def _maybe_write_panda_dreamdojo_eval_results(
        self, evaluation_step: int | None = None
    ) -> None:
        if not self._is_formal_panda_dreamdojo_eval():
            return
        try:
            local_records = []
            for env in self.eval_env_list:
                local_records.extend(env.get_completed_episode_records())
            local_envelope = {"ok": True, "records": local_records}
        except BaseException as error:
            local_envelope = {
                "ok": False,
                "error_type": type(error).__name__,
                "error_message": str(error),
            }

        ranks = list(range(self._world_size))
        outcome = None
        if self._rank == 0:
            try:
                envelopes = [local_envelope]
                for source_rank in ranks[1:]:
                    envelopes.append(
                        self.recv(
                            src_group_name=self._group_name,
                            src_rank=source_rank,
                        )
                    )
                failed_rank = next(
                    (
                        rank
                        for rank, envelope in enumerate(envelopes)
                        if not envelope["ok"]
                    ),
                    None,
                )
                if failed_rank is not None:
                    envelope = envelopes[failed_rank]
                    raise RuntimeError(
                        f"rank {failed_rank} {envelope['error_type']}: "
                        f"{envelope['error_message']}"
                    )
                records = [
                    record for envelope in envelopes for record in envelope["records"]
                ]
                output_root = (
                    Path(self.cfg.runner.logger.log_path) / "dreamdojo_results"
                )
                if not getattr(self, "only_eval", True):
                    if evaluation_step is None or evaluation_step < 0:
                        raise ValueError(
                            "training DreamDojo evaluation requires a non-negative step"
                        )
                    output_root /= f"step-{evaluation_step:08d}"
                env_cfg = self.cfg.env.eval
                write_dreamdojo_results(
                    records,
                    output_root,
                    episode_start=int(env_cfg.reset_episode_start),
                    episode_end=int(env_cfg.reset_episode_end),
                    expected_total_records=(
                        int(env_cfg.total_num_envs) * int(env_cfg.rollout_epoch)
                    ),
                )
                outcome = {"ok": True, "error": None}
            except BaseException as error:
                outcome = {"ok": False, "error": str(error)}
        else:
            self.send(
                local_envelope,
                dst_group_name=self._group_name,
                dst_rank=0,
            )

        if self._world_size > 1:
            outcome = self.broadcast(
                outcome,
                groups=[(self._group_name, ranks)],
                src=(self._group_name, 0),
            )
        if not outcome["ok"]:
            raise RuntimeError(outcome["error"])
        for env in self.eval_env_list:
            env.clear_completed_episode_records()

    def get_actor_split_num(self):
        send_num = self._component_placement.get_world_size("env") * self.stage_num
        recv_num = self._component_placement.get_world_size("actor")
        split_num = compute_split_num(recv_num, send_num)
        return split_num

    def compute_advantages_and_returns(
        self, rollout_batch: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        # Advantages/returns are rollout-level quantities, so compute them before
        # splitting. After this point each channel item is an actor micro-batch that can
        # be trained directly without reconstructing the full rollout batch on actor.
        kwargs = {
            "task_type": self.cfg.runner.task_type,
            "adv_type": self.cfg.algorithm.adv_type,
            "rewards": rollout_batch["rewards"],
            "dones": rollout_batch["dones"],
            "values": rollout_batch.get("prev_values", None),
            "gamma": self.cfg.algorithm.get("gamma", 1),
            "gae_lambda": self.cfg.algorithm.get("gae_lambda", 1),
            "group_size": self.cfg.algorithm.get("group_size", 8),
            "reward_type": self.cfg.algorithm.reward_type,
            "loss_mask": rollout_batch.get("loss_mask", None),
            "loss_mask_sum": rollout_batch.get("loss_mask_sum", None),
            "normalize_advantages": self.cfg.algorithm.get("normalize_advantages", True)
            and not self.use_training_pipeline,
            "grpo_normalize_by_std": self.cfg.algorithm.get(
                "grpo_normalize_by_std", True
            ),
        }
        advantages_and_returns = calculate_adv_and_returns(**kwargs)
        rollout_batch.update(advantages_and_returns)
        if kwargs["loss_mask"] is not None:
            rollout_batch["loss_mask"] = kwargs["loss_mask"]
        if kwargs["loss_mask_sum"] is not None:
            rollout_batch["loss_mask_sum"] = kwargs["loss_mask_sum"]
        return rollout_batch

    def prepare_pipeline_batch(self, trajectory: Trajectory) -> dict[str, torch.Tensor]:
        batch = convert_trajectories_to_batch([trajectory])
        batch = preprocess_embodied_batch(
            batch,
            rollout_epoch=1,
            auto_reset=self.cfg.env.train.auto_reset,
            ignore_terminations=self.cfg.env.train.ignore_terminations,
            reward_type=self.cfg.algorithm.reward_type,
            filter_rewards=self.cfg.algorithm.get("filter_rewards", False),
            group_size=self.cfg.algorithm.group_size,
            rewards_lower_bound=self.cfg.algorithm.get("rewards_lower_bound", None),
            rewards_upper_bound=self.cfg.algorithm.get("rewards_upper_bound", None),
        )
        return self.compute_advantages_and_returns(batch)

    def pack_pipeline_micro_batches(
        self, batch: dict[str, torch.Tensor], actor_rank: int
    ) -> list[dict]:
        batch_size = batch["prev_logprobs"].shape[0] * batch["prev_logprobs"].shape[1]
        if self.shuffle_rollout:
            shuffle_id = torch.randperm(
                batch_size, generator=self.shuffle_generators[actor_rank]
            )
        else:
            shuffle_id = torch.arange(batch_size)

        flatten_batch = flatten_embodied_batch(batch, shuffle_id)
        micro_batch_size = self.cfg.actor.micro_batch_size
        assert batch_size % micro_batch_size == 0, (
            f"Batch size {batch_size} is not divisible by micro_batch_size {micro_batch_size}."
        )
        num_micro_batches = batch_size // micro_batch_size
        micro_batches = split_dict_to_chunk(flatten_batch, num_micro_batches, dim=0)
        return [pack_batch(micro_batch) for micro_batch in micro_batches]

    async def send_rollout_trajectories_pipeline(
        self,
        rollout_results: list[EmbodiedRolloutResult],
        channel: Channel,
    ) -> None:
        pending_batches: list[tuple[int, dict[str, torch.Tensor]]] = []
        batches_by_actor_rank: dict[int, list[dict[str, torch.Tensor]]] = defaultdict(
            list
        )

        with self.worker_timer("prepare_micro_batches"):
            for stage_id, rollout_result in enumerate(rollout_results):
                actor_splits = self.pipeline_stage_actor_splits[stage_id]
                trajectories = rollout_result.to_splited_trajectories_by_sizes(
                    [split_size for _, split_size in actor_splits]
                )

                for (actor_rank, _), trajectory in zip(actor_splits, trajectories):
                    batch = self.prepare_pipeline_batch(trajectory)
                    pending_batches.append((actor_rank, batch))
                    batches_by_actor_rank[actor_rank].append(batch)

            if self.cfg.algorithm.get("normalize_advantages", True):
                for actor_rank, batches in sorted(batches_by_actor_rank.items()):
                    local_adv_stats = sum(
                        masked_stats(batch["advantages"], batch.get("loss_mask"))
                        for batch in batches
                    )
                    env_ranks = self.pipeline_actor_env_ranks[actor_rank]
                    global_adv_stats = sum(
                        self.broadcast(
                            local_adv_stats if self._rank == src_rank else None,
                            groups=[(self._group_name, env_ranks)],
                            src=(self._group_name, src_rank),
                        )
                        for src_rank in env_ranks
                    )
                    for batch in batches:
                        batch["advantages"] = normalize_from_stats(
                            batch["advantages"], global_adv_stats
                        )

            for actor_rank, batch in pending_batches:
                for micro_batch in self.pack_pipeline_micro_batches(batch, actor_rank):
                    channel.put(
                        micro_batch,
                        key=self.pipeline_actor_keys[actor_rank],
                        async_op=True,
                    )
