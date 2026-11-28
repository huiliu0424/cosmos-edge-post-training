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

import copy
import fcntl
import glob
import hashlib
import importlib
import os
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Optional, Union

import gym
import numpy as np
import torch
from omegaconf.omegaconf import OmegaConf

from rlinf.envs import _set_mujoco_egl_device_from_cuda_visible_devices
from rlinf.envs.libero.renderer_route import (
    LIBERO_RENDERER_ROUTE_ENV,
    RENDERER_ENV_KEYS,
    load_renderer_route,
    routed_renderer_environment,
)
from rlinf.envs.libero.utils import (
    build_interleaved_eval_reset_state_ids,
    distribute_reset_state_ids_contiguous,
    distribute_reset_state_ids_round_robin,
    get_benchmark_overridden,
    get_libero_image,
    get_libero_type,
    get_libero_wrist_image,
    quat2axisangle,
    record_completed_episode_task_stats,
)
from rlinf.envs.libero.venv import ReconfigureSubprocEnv
from rlinf.envs.utils import list_of_dict_to_dict_of_list, to_tensor
from rlinf.utils.cosmos3_libero_results import (
    is_cosmos3_libero_spatial_exact500_eval_config,
    is_cosmos3_libero_spatial_screen_eval_config,
    is_cosmos3_libero_spatial_task4_eval_config,
)
from rlinf.utils.cosmos3_task2_results import (
    is_cosmos3_libero_spatial_task2_eval_config,
)
from rlinf.utils.n2_libero_results import (
    LiberoEpisodeRecord,
    canonical_libero_task_name,
    is_n2_libero_spatial_parity_config,
    n2_libero_spatial_expected_tasks,
)

libero_type = get_libero_type()


@contextmanager
def _renderer_file_lock(*, exclusive: bool):
    configured_lock = os.environ.get("RLINF_LIBERO_RENDERER_RESET_LOCK")
    lock_path = (
        Path(configured_lock)
        if configured_lock
        else Path(tempfile.gettempdir()) / ".rlinf_libero_renderer_reset.lock"
    )
    if not lock_path.is_absolute() or not lock_path.is_relative_to("/tmp"):
        raise RuntimeError("renderer reset lock must be node-local under /tmp")
    lock_path.parent.resolve(strict=True)
    with lock_path.open("a", encoding="utf-8") as lock_file:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(lock_file.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _renderer_subprocess_route():
    route_path = os.environ.get(LIBERO_RENDERER_ROUTE_ENV)
    if not route_path:
        yield
        return

    routed = routed_renderer_environment(os.environ, load_renderer_route(route_path))
    previous = {key: os.environ[key] for key in RENDERER_ENV_KEYS if key in os.environ}
    try:
        for key in RENDERER_ENV_KEYS:
            os.environ.pop(key, None)
        os.environ.update(
            {key: routed[key] for key in RENDERER_ENV_KEYS if key in routed}
        )
        yield
    finally:
        for key in RENDERER_ENV_KEYS:
            os.environ.pop(key, None)
        os.environ.update(previous)


if libero_type in ["pro", "plus"]:
    sys.path[:] = [p for p in sys.path if "opt/libero" not in p]
    LIBERO_PKG_NAME = f"libero{libero_type}"
    LIBERO_MAIN_MODULE_PATH = f"{LIBERO_PKG_NAME}.{LIBERO_PKG_NAME}"
    try:
        real_libero_pkg = importlib.import_module(LIBERO_PKG_NAME)
        real_libero_core = importlib.import_module(LIBERO_MAIN_MODULE_PATH)

        try:
            real_libero_benchmark = importlib.import_module(
                f"{LIBERO_MAIN_MODULE_PATH}.benchmark"
            )
        except ImportError:
            real_libero_benchmark = importlib.import_module(
                f"{LIBERO_PKG_NAME}.benchmark"
            )

        try:
            real_libero_envs = importlib.import_module(
                f"{LIBERO_MAIN_MODULE_PATH}.envs"
            )
        except ImportError:
            real_libero_envs = importlib.import_module(f"{LIBERO_PKG_NAME}.envs")

        sys.modules["libero"] = real_libero_pkg
        sys.modules["libero.libero"] = real_libero_core
        sys.modules["libero.libero.benchmark"] = real_libero_benchmark
        sys.modules["libero.libero.envs"] = real_libero_envs
    except ImportError as e:
        print(
            f"[Main Process Routing Error] Failed to import '{LIBERO_MAIN_MODULE_PATH}'. Error: {e}"
        )

if libero_type == "pro":
    from liberopro.liberopro.benchmark import Benchmark
elif libero_type == "plus":
    from liberoplus.liberoplus.benchmark import Benchmark
else:
    from libero.libero.benchmark import Benchmark


def _repeat_eval_reset_pool(
    pool: np.ndarray, repeats: int, *, lanes_per_wave: int
) -> np.ndarray:
    """Repeat each full wave so every state replica stays on one env lane.

    Padding is confined to the final wave group.  Once a lane becomes inactive,
    it therefore cannot be reactivated later in the same eval run.
    """
    if type(repeats) is not int or repeats < 1:
        raise ValueError("eval_reset_pool_repeats must be a positive int")
    if type(lanes_per_wave) is not int or lanes_per_wave < 1:
        raise ValueError("lanes_per_wave must be a positive int")
    valid = pool[pool >= 0]
    aligned_size = (
        (len(valid) + lanes_per_wave - 1) // lanes_per_wave
    ) * lanes_per_wave
    aligned = np.full(aligned_size, -1, dtype=np.int64)
    aligned[: len(valid)] = valid
    waves = aligned.reshape(-1, lanes_per_wave)
    return np.repeat(waves, repeats, axis=0).reshape(-1)


class LiberoEnv(gym.Env):
    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.seed_offset = seed_offset
        self.cfg = cfg
        self.total_num_processes = total_num_processes
        self.worker_info = worker_info
        self.seed = (
            self.cfg.seed
            if self.cfg.get("fixed_seed_across_workers", False)
            else self.cfg.seed + seed_offset
        )
        self._is_start = True
        self.num_envs = num_envs
        self.group_size = self.cfg.group_size
        self.num_group = self.num_envs // self.group_size
        self.use_fixed_reset_state_ids = cfg.use_fixed_reset_state_ids
        self.balanced_reset_state_ids = bool(cfg.get("balanced_reset_state_ids", False))
        configured_task_weights = cfg.get("task_sampling_weights", None)
        self.task_sampling_weights = (
            None
            if configured_task_weights is None
            else np.asarray(configured_task_weights, dtype=np.float64)
        )
        self._balanced_reset_round = 0
        self.specific_reset_id = cfg.get("specific_reset_id", None)
        self.task_id_filter = cfg.get("task_id_filter", None)
        if self.task_id_filter is not None:
            self.task_id_filter = list(self.task_id_filter)

        self.ignore_terminations = cfg.ignore_terminations
        self.continue_after_success = bool(cfg.get("continue_after_success", False))
        self.auto_reset = cfg.auto_reset
        self.is_eval = cfg.get("is_eval", False)
        self.mask_duplicate_eval_completions = bool(
            cfg.get("mask_duplicate_eval_completions", True)
        )
        if self.balanced_reset_state_ids and (
            self.is_eval
            or self.group_size != 1
            or cfg.use_ordered_reset_state_ids
            or self.specific_reset_id is not None
        ):
            raise ValueError(
                "balanced reset states require non-eval group_size=1, unordered "
                "resets, and no specific reset ID"
            )
        is_n2_exact_eval_config = is_n2_libero_spatial_parity_config(cfg)
        is_cosmos3_exact_eval_config = (
            is_cosmos3_libero_spatial_task4_eval_config(cfg)
            or is_cosmos3_libero_spatial_task2_eval_config(cfg)
            or is_cosmos3_libero_spatial_exact500_eval_config(cfg)
            or is_cosmos3_libero_spatial_screen_eval_config(cfg)
        )
        self._record_exact_eval_cells = (
            is_n2_exact_eval_config or is_cosmos3_exact_eval_config
        )
        emit_policy_rng_replica_identity = bool(
            cfg.get("emit_policy_rng_replica_identity", False)
        )
        if emit_policy_rng_replica_identity and not bool(
            cfg.get("emit_policy_rng_identity", False)
        ):
            raise ValueError(
                "policy RNG replica identity requires emit_policy_rng_identity=true"
            )
        policy_rng_replica_id = cfg.get("policy_rng_replica_id", None)
        if policy_rng_replica_id is not None:
            if (
                type(policy_rng_replica_id) is not int
                or policy_rng_replica_id < 0
            ):
                raise ValueError(
                    "policy_rng_replica_id must be a non-negative integer"
                )
            if not emit_policy_rng_replica_identity:
                raise ValueError(
                    "policy_rng_replica_id requires "
                    "emit_policy_rng_replica_identity=true"
                )
        self._policy_rng_replica_id = policy_rng_replica_id
        self._advance_eval_pool_on_wave_boundary = bool(
            cfg.get("advance_eval_pool_on_wave_boundary", False)
        )
        self.render_chunk_boundary_only = bool(
            cfg.get("render_chunk_boundary_only", False)
        )
        self.child_side_chunk_step = bool(cfg.get("child_side_chunk_step", False))
        if self.child_side_chunk_step and not self.render_chunk_boundary_only:
            raise ValueError(
                "LIBERO child-side chunk execution requires boundary-only rendering"
            )
        exact_eval_horizon_matches_protocol = (
            cfg.max_steps_per_rollout_epoch == cfg.max_episode_steps
            or is_cosmos3_exact_eval_config
        )
        formal_exact_eval_boundary_render = (
            self.render_chunk_boundary_only
            and self._record_exact_eval_cells
            and self.is_eval
            and self.auto_reset
            and not self.ignore_terminations
            and not self.child_side_chunk_step
            and exact_eval_horizon_matches_protocol
        )
        if (
            self.render_chunk_boundary_only
            and (self.is_eval or self.auto_reset)
            and not formal_exact_eval_boundary_render
        ):
            raise ValueError(
                "LIBERO chunk-boundary rendering requires non-resetting training envs "
                "or the formal exact-eval protocol"
            )

        self._generator = np.random.default_rng(seed=self.seed)
        self._generator_ordered = np.random.default_rng(seed=0)
        self.start_idx = 0

        self.task_suite: Benchmark = get_benchmark_overridden(cfg.task_suite_name)()
        if self._record_exact_eval_cells:
            task_count = self.task_suite.get_num_tasks()
            init_counts = [
                len(self.task_suite.get_task_init_states(task_id))
                for task_id in range(task_count)
            ]
            if task_count != 10 or init_counts != [50] * 10:
                raise ValueError(
                    "formal N2 LIBERO protocol requires exactly 10 tasks x 50 states"
                )
            selected_task_ids = cfg.get("canonical_eval_task_ids")
            self._canonical_eval_task_ids = (
                None if selected_task_ids is None else frozenset(selected_task_ids)
            )
            if self._canonical_eval_task_ids is not None:
                actual_tasks = tuple(
                    canonical_libero_task_name(
                        self.task_suite.get_task(task_id).language
                    )
                    for task_id in selected_task_ids
                )
                expected_tasks = n2_libero_spatial_expected_tasks(cfg)
                if actual_tasks != expected_tasks:
                    raise ValueError(
                        "canonical eval task IDs do not match canonical eval task names: "
                        f"{actual_tasks} != {expected_tasks}"
                    )
        else:
            self._canonical_eval_task_ids = None

        self._compute_total_num_group_envs()
        self.reset_state_ids_all = self.get_reset_state_ids_all()
        if self.is_eval:
            pool = self.reset_state_ids_all[self.seed_offset]
            self._eval_reset_pool = pool[pool >= 0].copy()
        else:
            self._eval_reset_pool = np.array([], dtype=np.int64)
        self._pending_reset_state_ids: Optional[np.ndarray] = None
        self._rollout_policy_rng_identity: Optional[tuple[int, int]] = None
        self.routed_reset_identity_verified = np.zeros(self.num_envs, dtype=bool)
        self.routed_reset_identity_reset_state_ids = np.full(
            self.num_envs, -1, dtype=np.int64
        )
        self._last_routed_reset_identity_evidence: list[dict[str, object]] = []
        self.update_reset_state_ids()
        self._init_task_and_trial_ids()
        self._init_env()

        self.prev_step_reward = np.zeros(self.num_envs)
        self.use_rel_reward = cfg.use_rel_reward
        self.use_step_penalty = getattr(cfg, "use_step_penalty", False)

        self._init_metrics()
        self._elapsed_steps = np.zeros(self.num_envs, dtype=np.int32)
        self._action_rng_episode_indices = np.full(self.num_envs, -1, dtype=np.int64)
        self._action_rng_replica_ids = np.full(self.num_envs, -1, dtype=np.int64)
        self._action_rng_identity_occurrences: dict[tuple[int, int], int] = {}
        self._policy_action_chunk_size: Optional[int] = None

        self.video_cfg = cfg.video_cfg
        self.current_raw_obs = None
        self.current_info_list = [{} for _ in range(self.num_envs)]
        self._current_infos = {}
        self._needs_reset = np.zeros(self.num_envs, dtype=bool)
        self._completed_episode_records: list[LiberoEpisodeRecord] = []
        self.capture_exact_eval_diagnostics = False
        self._exact_eval_action_chunks: dict[tuple[int, int], list[np.ndarray]] = {}
        self._exact_eval_initial_identities: dict[tuple[int, int], dict] = {}
        self._last_simulator_reset_seeds = np.full(
            self.num_envs, -1, dtype=np.int64
        )
        self._exact_eval_wave_elapsed_steps = 0

    def _init_env(self):
        env_fns = self.get_env_fns()
        with _renderer_subprocess_route():
            self.env = ReconfigureSubprocEnv(
                env_fns,
                serial_execution=bool(self.cfg.get("serialize_subproc_env", False)),
            )

    def get_env_fns(self):
        env_fn_params = self.get_env_fn_params()
        self._simulator_bddl_paths = [
            os.path.realpath(param["bddl_file_name"]) for param in env_fn_params
        ]
        env_fns = []

        current_type_val = get_libero_type()

        for env_fn_param in env_fn_params:

            def env_fn(param=env_fn_param, _type_val=current_type_val):
                _set_mujoco_egl_device_from_cuda_visible_devices()
                os.environ["LIBERO_TYPE"] = _type_val
                seed = param.pop("seed")

                if _type_val in ["pro", "plus"]:
                    sys.path[:] = [p for p in sys.path if "opt/libero" not in p]

                    pkg_name = f"libero{_type_val}"
                    core_name = f"{pkg_name}.{pkg_name}"

                    try:
                        real_pkg = importlib.import_module(pkg_name)
                        real_core = importlib.import_module(core_name)
                        real_bench = importlib.import_module(f"{core_name}.benchmark")
                        real_envs = importlib.import_module(f"{core_name}.envs")

                        sys.modules["libero"] = real_pkg
                        sys.modules["libero.libero"] = real_core
                        sys.modules["libero.libero.benchmark"] = real_bench
                        sys.modules["libero.libero.envs"] = real_envs

                        loaded_path = os.path.dirname(real_core.__file__)
                        os.environ["LIBERO_ASSET_ROOT"] = os.path.join(
                            loaded_path, "assets"
                        )
                        os.environ["LIBERO_BDDL_PATH"] = os.path.join(
                            loaded_path, "bddl_files"
                        )
                        os.environ["LIBERO_INIT_STATES_PATH"] = os.path.join(
                            loaded_path, "init_files"
                        )

                        WorkerEnv = real_envs.OffScreenRenderEnv

                    except ImportError as e:
                        print(f"[Worker Env Error] {e}")
                        raise e
                else:
                    from libero.libero.envs import OffScreenRenderEnv as WorkerEnv

                env = WorkerEnv(**param)
                env.seed(seed)
                return env

            env_fns.append(env_fn)
        return env_fns

    def get_env_fn_params(self, env_idx=None):
        env_fn_params = []
        base_env_args = OmegaConf.to_container(self.cfg.init_params, resolve=True)

        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard")
            if hasattr(self.cfg, "get")
            else "standard",
        )
        raw_suffix = os.environ.get(
            "LIBERO_SUFFIX",
            os.environ.get(
                "LIBERO_PERTURBATION",
                self.cfg.get("perturbation_suffix", None)
                if hasattr(self.cfg, "get")
                else None,
            ),
        )
        if variant == "pro":
            import liberopro.liberopro as l_pro

            bddl_root = l_pro.get_libero_path("bddl_files")
        elif variant == "plus":
            import liberoplus.liberoplus as l_plus

            bddl_root = l_plus.get_libero_path("bddl_files")
        else:
            from libero.libero import get_libero_path

            bddl_root = get_libero_path("bddl_files")

        suite_name = self.cfg.task_suite_name.lower()
        suite_keyword = suite_name.replace("libero_", "").strip()

        task_descriptions = []
        if env_idx is None:
            env_idx = np.arange(self.num_envs)

        for env_id in range(self.num_envs):
            if env_id not in env_idx:
                task_descriptions.append(
                    self.task_descriptions[env_id]
                    if hasattr(self, "task_descriptions")
                    else ""
                )
                continue

            task = self.task_suite.get_task(self.task_ids[env_id])
            folder_name = task.problem_folder
            file_name = task.bddl_file
            original_path = os.path.join(bddl_root, folder_name, file_name)

            final_path = original_path

            if variant == "pro":
                pro_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None

                valid_perts = ["_lan", "_object", "_swap", "_task"]
                if pro_suffix == "all":
                    filter_perts = valid_perts
                elif pro_suffix is not None:
                    # Map bare name (e.g. "task") to directory suffix (e.g. "_task")
                    normalized = (
                        f"_{pro_suffix}"
                        if not pro_suffix.startswith("_")
                        else pro_suffix
                    )
                    filter_perts = [normalized] if normalized in valid_perts else []
                else:
                    filter_perts = []

                if filter_perts:
                    all_sub_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                        and suite_keyword in d
                        and any(d.endswith(pert) for pert in filter_perts)
                    ]

                    core_task_name = file_name.replace(".bddl", "")
                    all_candidates = []

                    for sub_dir in all_sub_dirs:
                        target_dir_path = os.path.join(bddl_root, sub_dir)
                        matches = [
                            os.path.join(target_dir_path, f)
                            for f in os.listdir(target_dir_path)
                            if core_task_name in f and f.endswith(".bddl")
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if self.is_eval:
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            elif variant == "plus":
                plus_suffix = raw_suffix.replace(".bddl", "") if raw_suffix else None
                if plus_suffix == "all":
                    clean_name = file_name.replace(".bddl", "")
                    for marker in [
                        "_view",
                        "_initstate",
                        "_noise",
                        "_sample",
                        "_light",
                        "_table",
                        "_add_1",
                        "_lan",
                        "_language",
                        "_copy",
                        "_level",
                        "_tb",
                    ]:
                        if marker in clean_name:
                            clean_name = clean_name.split(marker)[0]
                            break

                    suite_pattern = folder_name.replace("_", "").lower()
                    all_dirs = [
                        d
                        for d in os.listdir(bddl_root)
                        if os.path.isdir(os.path.join(bddl_root, d))
                    ]
                    search_dirs = [
                        os.path.join(bddl_root, d)
                        for d in all_dirs
                        if suite_pattern in d.lower().replace("_", "")
                    ]

                    if not search_dirs:
                        search_dirs = [os.path.join(bddl_root, folder_name)]

                    all_candidates = []
                    for target_dir in search_dirs:
                        matches = [
                            f
                            for f in glob.glob(os.path.join(target_dir, "*.bddl"))
                            if clean_name in os.path.basename(f)
                        ]
                        all_candidates.extend(matches)

                    if all_candidates:
                        all_candidates.sort()
                        if self.is_eval:
                            idx_offset = (
                                list(env_idx).index(env_id) if env_id in env_idx else 0
                            )
                            final_path = all_candidates[
                                (self.seed + idx_offset) % len(all_candidates)
                            ]
                        else:
                            final_path = self._generator.choice(all_candidates)

            env_fn_params.append(
                {
                    **base_env_args,
                    "bddl_file_name": final_path,
                    "seed": self.seed,
                }
            )
            task_descriptions.append(task.language)

        self.task_descriptions = task_descriptions
        return env_fn_params

    def _compute_total_num_group_envs(self):
        self.total_num_group_envs = 0
        self.trial_id_bins = []
        for task_id in range(self.task_suite.get_num_tasks()):
            task_num_trials = len(self.task_suite.get_task_init_states(task_id))
            self.trial_id_bins.append(task_num_trials)
            self.total_num_group_envs += task_num_trials
        self.cumsum_trial_id_bins = np.cumsum(self.trial_id_bins)

        task_sampling_weights = getattr(self, "task_sampling_weights", None)
        if task_sampling_weights is not None:
            if (
                self.is_eval
                or self.balanced_reset_state_ids
                or self.cfg.use_ordered_reset_state_ids
                or self.specific_reset_id is not None
                or self.task_id_filter is not None
                or self.cfg.get("reset_state_id_filter", None) is not None
            ):
                raise ValueError(
                    "task sampling weights require non-eval random resets without "
                    "balanced, ordered, specific, task-filtered, or state-filtered "
                    "sampling"
                )
            task_count = len(self.trial_id_bins)
            if task_sampling_weights.shape != (task_count,):
                raise ValueError(
                    "task_sampling_weights must contain one value per task: "
                    f"expected {task_count}, got {task_sampling_weights.shape}"
                )
            if (
                not np.isfinite(task_sampling_weights).all()
                or (task_sampling_weights < 0).any()
                or task_sampling_weights.sum() <= 0
            ):
                raise ValueError(
                    "task_sampling_weights must be finite, nonnegative, and have "
                    "positive total weight"
                )
            self.task_sampling_weights = (
                task_sampling_weights / task_sampling_weights.sum()
            )

        if self.task_id_filter is not None:
            self._valid_reset_state_ids = self._reset_state_ids_for_task_ids(
                self.task_id_filter
            )
        else:
            self._valid_reset_state_ids = None

        if hasattr(self.cfg, "get"):
            reset_state_id_filter = self.cfg.get("reset_state_id_filter", None)
        else:
            reset_state_id_filter = getattr(self.cfg, "reset_state_id_filter", None)
        if reset_state_id_filter is not None:
            if isinstance(reset_state_id_filter, (int, np.integer)):
                reset_state_id_filter = [int(reset_state_id_filter)]
            validated_reset_ids = []
            for reset_id in reset_state_id_filter:
                if not isinstance(reset_id, (int, np.integer)):
                    raise ValueError(
                        f"reset_state_id_filter must contain ints, got "
                        f"{type(reset_id).__name__}: {reset_id}"
                    )
                reset_id_int = int(reset_id)
                if reset_id_int < 0 or reset_id_int >= self.total_num_group_envs:
                    raise ValueError(
                        f"reset_state_id {reset_id_int} in reset_state_id_filter "
                        f"is out of range [0, {self.total_num_group_envs - 1}]"
                    )
                validated_reset_ids.append(reset_id_int)
            reset_state_ids = np.array(sorted(set(validated_reset_ids)))
            if self._valid_reset_state_ids is not None:
                reset_state_ids = np.intersect1d(
                    self._valid_reset_state_ids, reset_state_ids
                )
            if len(reset_state_ids) == 0:
                raise ValueError(
                    "reset_state_id_filter has no overlap with task_id_filter"
                )
            self._valid_reset_state_ids = reset_state_ids

        self._configured_valid_reset_state_ids = (
            None
            if self._valid_reset_state_ids is None
            else self._valid_reset_state_ids.copy()
        )

    def _reset_state_ids_for_task_ids(self, task_ids) -> np.ndarray:
        num_tasks = len(self.trial_id_bins)
        validated_task_ids = []
        for task_id in task_ids:
            if not isinstance(task_id, (int, np.integer)):
                raise ValueError(
                    "task_id_filter must contain ints, got "
                    f"{type(task_id).__name__}: {task_id}"
                )
            task_id = int(task_id)
            if task_id < 0 or task_id >= num_tasks:
                raise ValueError(
                    f"task_id {task_id} in task_id_filter is out of range "
                    f"[0, {num_tasks - 1}]"
                )
            validated_task_ids.append(task_id)
        validated_task_ids = sorted(set(validated_task_ids))
        if not validated_task_ids:
            raise ValueError("task_id_filter must not be empty")

        reset_state_ids = []
        for task_id in validated_task_ids:
            start = self.cumsum_trial_id_bins[task_id - 1] if task_id > 0 else 0
            end = self.cumsum_trial_id_bins[task_id]
            reset_state_ids.extend(range(start, end))
        return np.asarray(reset_state_ids, dtype=np.int64)

    def set_refill_priority_task_ids(self, task_ids) -> dict[str, object]:
        if self.is_eval:
            raise RuntimeError("refill task routing cannot modify an eval environment")
        normalized = tuple(task_ids)
        if any(type(task_id) is not int for task_id in normalized):
            raise ValueError("refill priority task IDs must be integers")
        if len(set(normalized)) != len(normalized):
            raise ValueError("refill priority task IDs must be unique")

        configured_pool = self._configured_valid_reset_state_ids
        if normalized:
            priority_pool = self._reset_state_ids_for_task_ids(normalized)
            reset_state_pool = (
                priority_pool
                if configured_pool is None
                else np.intersect1d(configured_pool, priority_pool)
            )
            if len(reset_state_pool) == 0:
                raise ValueError(
                    "refill priority tasks do not overlap the configured reset pool"
                )
            self._valid_reset_state_ids = reset_state_pool
        else:
            self._valid_reset_state_ids = (
                None if configured_pool is None else configured_pool.copy()
            )
        self.update_reset_state_ids()
        return {
            "priority_task_ids": list(normalized),
            "reset_state_pool_size": (
                self.total_num_group_envs
                if self._valid_reset_state_ids is None
                else len(self._valid_reset_state_ids)
            ),
        }

    def set_rollout_reset_state_id(self, reset_state_id: int) -> dict[str, int]:
        if self.is_eval:
            raise RuntimeError("training reset-state routing cannot modify eval")
        if type(reset_state_id) is not int:
            raise ValueError("rollout reset-state ID must be an integer")
        if not 0 <= reset_state_id < self.total_num_group_envs:
            raise ValueError(
                "rollout reset-state ID is out of range: "
                f"{reset_state_id} not in [0, {self.total_num_group_envs})"
            )
        configured_pool = getattr(self, "_configured_valid_reset_state_ids", None)
        if configured_pool is not None and not np.any(
            configured_pool == reset_state_id
        ):
            raise ValueError(
                "rollout reset-state ID is outside the configured reset-state pool: "
                f"{reset_state_id}"
            )
        if not self.use_fixed_reset_state_ids:
            raise RuntimeError("rollout reset-state routing requires fixed reset IDs")

        pending_reset_state_ids = np.full(
            self.num_group * self.group_size,
            reset_state_id,
            dtype=np.int64,
        )
        task_ids, _ = self._get_task_and_trial_ids_from_reset_state_ids(
            pending_reset_state_ids
        )
        task_id = int(task_ids[0])
        if not np.all(task_ids == task_id):
            raise RuntimeError("one routed reset state produced multiple tasks")
        self._pending_reset_state_ids = pending_reset_state_ids
        self.routed_reset_identity_verified.fill(False)
        self.routed_reset_identity_reset_state_ids.fill(-1)
        self._last_routed_reset_identity_evidence = []
        return {
            "reset_state_id": reset_state_id,
            "task_id": task_id,
            "trajectory_count": int(pending_reset_state_ids.size),
        }

    def set_rollout_policy_rng_identity(
        self, *, trajectory_slot_base: int, episode_index: int
    ) -> dict[str, int]:
        """Route a queue-stable action RNG identity to the next training episode."""
        if self.is_eval:
            raise RuntimeError("training policy RNG routing cannot modify eval")
        if not self._emit_policy_rng_identity():
            raise RuntimeError(
                "training policy RNG routing requires emit_policy_rng_identity=true"
            )
        if type(trajectory_slot_base) is not int or trajectory_slot_base < 0:
            raise ValueError("trajectory slot base must be a non-negative integer")
        if type(episode_index) is not int or episode_index < 0:
            raise ValueError("episode index must be a non-negative integer")
        self._rollout_policy_rng_identity = (
            trajectory_slot_base,
            episode_index,
        )
        return {
            "trajectory_slot_base": trajectory_slot_base,
            "episode_index": episode_index,
            "trajectory_count": int(self.num_envs),
        }

    def set_evaluation_policy_rng_identity(
        self, *, trajectory_slot_base: int, episode_index: int
    ) -> dict[str, int]:
        """Route an exact-evaluation action RNG identity to the next episode."""
        if not self.is_eval:
            raise RuntimeError("evaluation policy RNG routing cannot modify training")
        if not self._emit_policy_rng_identity():
            raise RuntimeError(
                "evaluation policy RNG routing requires emit_policy_rng_identity=true"
            )
        if type(trajectory_slot_base) is not int or trajectory_slot_base < 0:
            raise ValueError("trajectory slot base must be a non-negative integer")
        if type(episode_index) is not int or episode_index < 0:
            raise ValueError("episode index must be a non-negative integer")
        self._rollout_policy_rng_identity = (
            trajectory_slot_base,
            episode_index,
        )
        return {
            "trajectory_slot_base": trajectory_slot_base,
            "episode_index": episode_index,
            "trajectory_count": int(self.num_envs),
        }

    def update_reset_state_ids(self):
        self._pending_reset_state_ids = None
        self._rollout_policy_rng_identity = None
        if self.is_eval or self.cfg.use_ordered_reset_state_ids:
            reset_state_ids = self._get_ordered_reset_state_ids(self.num_group)
        elif self.balanced_reset_state_ids:
            reset_state_ids = self._get_balanced_reset_state_ids(self.num_group)
        else:
            reset_state_ids = self._get_random_reset_state_ids(self.num_group)
        self.reset_state_ids = reset_state_ids.repeat(self.group_size)

    def _init_task_and_trial_ids(self):
        self.task_ids, self.trial_ids = (
            self._get_task_and_trial_ids_from_reset_state_ids(self.reset_state_ids)
        )

    def _get_random_reset_state_ids(self, num_reset_states):
        if self.specific_reset_id is not None:
            reset_state_ids = self.specific_reset_id * np.ones(
                (num_reset_states,), dtype=int
            )
        elif self._valid_reset_state_ids is not None:
            indices = self._generator.integers(
                low=0, high=len(self._valid_reset_state_ids), size=(num_reset_states,)
            )
            reset_state_ids = self._valid_reset_state_ids[indices]
        elif self.task_sampling_weights is not None:
            task_ids = self._generator.choice(
                len(self.trial_id_bins),
                size=num_reset_states,
                p=self.task_sampling_weights,
            )
            task_starts = np.concatenate(([0], self.cumsum_trial_id_bins[:-1]))
            task_sizes = np.asarray(self.trial_id_bins)
            trial_ids = (
                self._generator.random(num_reset_states) * task_sizes[task_ids]
            ).astype(np.int64)
            reset_state_ids = task_starts[task_ids] + trial_ids
        else:
            reset_state_ids = self._generator.integers(
                low=0, high=self.total_num_group_envs, size=(num_reset_states,)
            )
        return reset_state_ids

    def _get_balanced_reset_state_ids(self, num_reset_states):
        candidates = (
            self._valid_reset_state_ids
            if self._valid_reset_state_ids is not None
            else np.arange(self.total_num_group_envs, dtype=np.int64)
        )
        total_slots = self.total_num_processes * num_reset_states
        if total_slots < len(candidates):
            raise ValueError(
                "balanced reset assignment has fewer global slots than candidates"
            )
        assignments = np.resize(candidates, total_slots).copy()
        generator = np.random.default_rng(
            seed=int(self.cfg.seed) + self._balanced_reset_round
        )
        generator.shuffle(assignments)
        assignments = assignments.reshape(self.total_num_processes, num_reset_states)
        result = assignments[self.seed_offset].copy()
        self._balanced_reset_round += 1
        return result

    def get_reset_state_ids_all(self):
        if self.is_eval:
            distribution = self.cfg.get("eval_reset_state_distribution", "round_robin")
            if distribution == "contiguous":
                if self._valid_reset_state_ids is not None:
                    reset_state_ids = self._valid_reset_state_ids.copy()
                else:
                    reset_state_ids = np.arange(
                        self.total_num_group_envs, dtype=np.int64
                    )
                return distribute_reset_state_ids_contiguous(
                    reset_state_ids, self.total_num_processes
                )
            if distribution != "round_robin":
                raise ValueError(
                    "eval_reset_state_distribution must be 'round_robin' "
                    "or 'contiguous'"
                )
            if self._valid_reset_state_ids is not None:
                reset_state_ids = self._valid_reset_state_ids.copy()
            else:
                reset_state_ids = build_interleaved_eval_reset_state_ids(
                    self.trial_id_bins, self.cumsum_trial_id_bins
                )
            return distribute_reset_state_ids_round_robin(
                reset_state_ids, self.total_num_processes
            )

        if self._valid_reset_state_ids is not None:
            reset_state_ids = self._valid_reset_state_ids.copy()
        else:
            reset_state_ids = np.arange(self.total_num_group_envs)

        self._generator_ordered.shuffle(reset_state_ids)

        # Ensure we have enough IDs for all processes by tiling if needed
        if len(reset_state_ids) < self.total_num_processes:
            repeats = (self.total_num_processes // len(reset_state_ids)) + 1
            reset_state_ids = np.tile(reset_state_ids, repeats)

        valid_size = len(reset_state_ids) - (
            len(reset_state_ids) % self.total_num_processes
        )
        reset_state_ids = reset_state_ids[:valid_size]
        reset_state_ids = reset_state_ids.reshape(self.total_num_processes, -1)
        return reset_state_ids

    def _get_ordered_reset_state_ids(self, num_reset_states):
        if self.specific_reset_id is not None:
            return self.specific_reset_id * np.ones((num_reset_states,), dtype=int)

        if self.is_eval:
            pool = self._eval_reset_pool
            if self.start_idx >= len(pool):
                return np.full((num_reset_states,), -1, dtype=np.int64)
            end = min(self.start_idx + num_reset_states, len(pool))
            n_valid = end - self.start_idx
            result = np.full((num_reset_states,), -1, dtype=np.int64)
            if n_valid > 0:
                result[:n_valid] = pool[self.start_idx : end]
            self.start_idx = end
            return result

        if self.start_idx + num_reset_states > len(self.reset_state_ids_all[0]):
            self.reset_state_ids_all = self.get_reset_state_ids_all()
            self.start_idx = 0
        reset_state_ids = self.reset_state_ids_all[self.seed_offset][
            self.start_idx : self.start_idx + num_reset_states
        ]
        self.start_idx = self.start_idx + num_reset_states
        return reset_state_ids

    def _get_task_and_trial_ids_from_reset_state_ids(self, reset_state_ids):
        task_ids = []
        trial_ids = []
        # get task id and trial id from reset state ids
        for reset_state_id in reset_state_ids:
            start_pivot = 0
            for task_id, end_pivot in enumerate(self.cumsum_trial_id_bins):
                if reset_state_id < end_pivot and reset_state_id >= start_pivot:
                    task_ids.append(task_id)
                    trial_ids.append(reset_state_id - start_pivot)
                    break
                start_pivot = end_pivot

        return np.array(task_ids), np.array(trial_ids)

    def _get_reset_states(self, env_idx):
        if env_idx is None:
            env_idx = np.arange(self.num_envs)
        init_state = [
            self.task_suite.get_task_init_states(self.task_ids[env_id])[
                self.trial_ids[env_id]
            ]
            for env_id in env_idx
        ]
        return init_state

    @property
    def elapsed_steps(self):
        return self._elapsed_steps

    @property
    def info_logging_keys(self):
        return []

    @property
    def is_start(self):
        return self._is_start

    @is_start.setter
    def is_start(self, value):
        self._is_start = value

    def _init_metrics(self):
        self.success_once = np.zeros(self.num_envs, dtype=bool)
        self.fail_once = np.zeros(self.num_envs, dtype=bool)
        self.returns = np.zeros(self.num_envs)
        self.success_episode_len = np.zeros(self.num_envs, dtype=np.int32)
        self._task_success_stats: dict[int, dict[str, int]] = {}
        self._eval_seen_trials: set[tuple[int, int]] = set()

    def pop_completed_episode_records(self) -> list[LiberoEpisodeRecord]:
        records = self._completed_episode_records
        self._completed_episode_records = []
        return records

    def get_completed_episode_records(self) -> list[LiberoEpisodeRecord]:
        return list(self._completed_episode_records)

    def clear_completed_episode_records(self) -> None:
        self._completed_episode_records = []

    def _record_exact_eval_initial_observations(
        self, obs: dict[str, torch.Tensor], env_idx: np.ndarray
    ) -> None:
        if not self.capture_exact_eval_diagnostics:
            return
        identity_fields = {
            name: value.detach().cpu().numpy()
            for name, value in obs.items()
            if name.startswith("__n2_action_rng_")
        }
        front = obs["main_images"].detach().cpu().numpy()
        wrist = obs["wrist_images"].detach().cpu().numpy()
        for env_id in env_idx:
            key = (int(self.task_ids[env_id]), int(self.trial_ids[env_id]))
            record = {
                "env_lane": int(env_id),
                "front_x0_sha256": hashlib.sha256(
                    np.ascontiguousarray(front[env_id]).tobytes()
                ).hexdigest(),
                "policy_rng_identity": {
                    name.removeprefix("__n2_action_rng_"): int(values[env_id])
                    for name, values in identity_fields.items()
                },
                "reset_state_id": int(self.trial_ids[env_id]),
                "simulator_reset_seed": int(
                    self._last_simulator_reset_seeds[env_id]
                ),
                "task_id": int(self.task_ids[env_id]),
                "transport_reset_state_id": int(self.reset_state_ids[env_id]),
                "wrist_x0_sha256": hashlib.sha256(
                    np.ascontiguousarray(wrist[env_id]).tobytes()
                ).hexdigest(),
            }
            previous = self._exact_eval_initial_identities.get(key)
            if previous is not None and previous != record:
                raise RuntimeError(
                    f"exact-eval initial identity changed for task/state {key}"
                )
            self._exact_eval_initial_identities[key] = record
            self._exact_eval_action_chunks.setdefault(key, [])

    def _record_exact_eval_simulator_actions(
        self, chunk_actions: np.ndarray
    ) -> None:
        if not self.capture_exact_eval_diagnostics:
            return
        for env_id in np.flatnonzero(~self._needs_reset):
            key = (int(self.task_ids[env_id]), int(self.trial_ids[env_id]))
            if key not in self._exact_eval_initial_identities:
                raise RuntimeError(
                    f"exact-eval action preceded initial identity for {key}"
                )
            self._exact_eval_action_chunks.setdefault(key, []).append(
                np.ascontiguousarray(
                    chunk_actions[env_id], dtype=np.float32
                ).copy()
            )

    def get_exact_eval_diagnostic_records(self) -> list[dict]:
        """Return diagnostic-only exact-eval x0, RNG, and action identities."""
        completions = {
            (record.task_name, int(record.libero_init_state_id)): record
            for record in self._completed_episode_records
        }
        records = []
        for (task_id, reset_state_id), identity in sorted(
            self._exact_eval_initial_identities.items()
        ):
            task_name = canonical_libero_task_name(
                self.task_suite.get_task(task_id).language
            )
            completion = completions.get((task_name, reset_state_id))
            if completion is None:
                raise RuntimeError(
                    "exact-eval diagnostic is missing a completion for "
                    f"task/state {(task_id, reset_state_id)}"
                )
            chunks = self._exact_eval_action_chunks.get(
                (task_id, reset_state_id), []
            )
            expected_chunks = (
                15
                if completion.first_success_step is None
                else (int(completion.first_success_step) + 15) // 16
            )
            if len(chunks) != expected_chunks:
                raise RuntimeError(
                    "exact-eval diagnostic action chunk count differs for "
                    f"task/state {(task_id, reset_state_id)}: "
                    f"{len(chunks)} != {expected_chunks}"
                )
            actions = np.concatenate(chunks, axis=0)
            action_steps = (
                240
                if completion.first_success_step is None
                else int(completion.first_success_step)
            )
            executed_actions = np.ascontiguousarray(actions[:action_steps])
            records.append(
                {
                    **identity,
                    "actions_simulator7_executed_sha256": hashlib.sha256(
                        executed_actions.tobytes()
                    ).hexdigest(),
                    **({"actions_simulator7": executed_actions.tolist()}
                       if self.cfg.get("capture_exact_eval_actions", False) else {}),
                    "action_steps_hashed": action_steps,
                    "chunk_count": len(chunks),
                    "first_success_step": completion.first_success_step,
                    "success": bool(completion.score),
                }
            )
        return records

    def _queue_completed_episode_records(self, completed: np.ndarray) -> None:
        for env_id in np.flatnonzero(completed):
            score = bool(self.success_once[env_id])
            self._completed_episode_records.append(
                LiberoEpisodeRecord(
                    task_name=canonical_libero_task_name(
                        self.task_descriptions[env_id]
                    ),
                    libero_init_state_id=int(self.trial_ids[env_id]),
                    score=score,
                    libero_env_crash=False,
                    first_success_step=(
                        int(self.success_episode_len[env_id]) if score else None
                    ),
                )
            )

    def _reset_metrics(self, env_idx=None):
        if env_idx is not None:
            mask = np.zeros(self.num_envs, dtype=bool)
            mask[env_idx] = True
            self.prev_step_reward[mask] = 0.0
            self.success_once[mask] = False
            self.fail_once[mask] = False
            self.returns[mask] = 0
            self.success_episode_len[mask] = 0
            self._elapsed_steps[env_idx] = 0
        else:
            self.prev_step_reward[:] = 0
            self.success_once[:] = False
            self.fail_once[:] = False
            self.returns[:] = 0.0
            self.success_episode_len[:] = 0
            self._elapsed_steps[:] = 0

    def _record_metrics(self, step_reward, terminations, infos):
        episode_info = {}
        # Only accumulate returns while not yet succeeded
        self.returns += step_reward * (~self.success_once)
        # Record episode_len at first success
        new_success_mask = terminations & ~self.success_once
        if new_success_mask.any():
            self.success_episode_len[new_success_mask] = self.elapsed_steps[
                new_success_mask
            ]

        self.success_once = self.success_once | terminations
        episode_info["success_once"] = self.success_once.copy()
        episode_info["return"] = self.returns.copy()
        episode_info["episode_len"] = self.elapsed_steps.copy()

        # Use success episode_len for reward if already succeeded, else current elapsed
        episode_len_for_reward = np.where(
            self.success_once, self.success_episode_len, self.elapsed_steps
        )
        episode_info["reward"] = episode_info["return"] / np.maximum(
            episode_len_for_reward, 1
        )
        infos["episode"] = to_tensor(episode_info)
        return infos

    def _extract_image_and_state(self, obs):
        return {
            "full_image": get_libero_image(obs),
            "wrist_image": get_libero_wrist_image(obs),
            "state": np.concatenate(
                [
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                ]
            ),
        }

    def _wrap_obs(self, obs_list):
        images_and_states_list = []
        for obs in obs_list:
            images_and_states = self._extract_image_and_state(obs)
            images_and_states_list.append(images_and_states)

        images_and_states = to_tensor(
            list_of_dict_to_dict_of_list(images_and_states_list)
        )

        full_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["full_image"]]
        )
        wrist_image_tensor = torch.stack(
            [value.clone() for value in images_and_states["wrist_image"]]
        )

        states = images_and_states["state"]

        obs = {
            "main_images": full_image_tensor,
            "wrist_images": wrist_image_tensor,
            "states": states,
            "task_descriptions": self.task_descriptions,
        }
        obs.update(self._action_rng_identity_obs())
        return obs

    def _action_rng_identity_obs(self) -> dict[str, torch.Tensor]:
        if not self._emit_policy_rng_identity():
            return {}
        chunk_size = getattr(self, "_policy_action_chunk_size", None)
        if chunk_size is None:
            if np.any(self._elapsed_steps != 0):
                raise RuntimeError(
                    "N2 action RNG identity is missing the action chunk size"
                )
            chunk_indices = np.zeros(self.num_envs, dtype=np.int64)
        else:
            chunk_indices = (
                self._elapsed_steps.astype(np.int64) + chunk_size - 1
            ) // chunk_size
        episode_indices = getattr(self, "_action_rng_episode_indices", None)
        if episode_indices is None or np.any(episode_indices < 0):
            raise RuntimeError("N2 action RNG identity requires a completed reset")
        routed_identity = getattr(self, "_rollout_policy_rng_identity", None)
        if routed_identity is None:
            trajectory_slots = int(self.seed_offset) * int(self.num_envs) + np.arange(
                self.num_envs, dtype=np.int64
            )
        else:
            trajectory_slot_base, routed_episode_index = routed_identity
            trajectory_slots = trajectory_slot_base + np.arange(
                self.num_envs, dtype=np.int64
            )
            episode_indices = np.full(
                self.num_envs,
                routed_episode_index,
                dtype=np.int64,
            )
        identity = {
            "__n2_action_rng_task_id": torch.from_numpy(
                np.asarray(self.task_ids, dtype=np.int64).copy()
            ),
            "__n2_action_rng_init_state_id": torch.from_numpy(
                np.asarray(self.trial_ids, dtype=np.int64).copy()
            ),
            "__n2_action_rng_chunk_index": torch.from_numpy(chunk_indices.copy()),
            "__n2_action_rng_trajectory_slot": torch.from_numpy(trajectory_slots),
            "__n2_action_rng_episode_index": torch.from_numpy(
                np.asarray(episode_indices, dtype=np.int64).copy()
            ),
        }
        if self._emit_policy_rng_replica_identity():
            replica_ids = getattr(self, "_action_rng_replica_ids", None)
            if replica_ids is None or np.any(replica_ids < 0):
                raise RuntimeError(
                    "N2 action RNG replica identity requires a completed reset"
                )
            identity["__n2_action_rng_replica_id"] = torch.from_numpy(
                np.asarray(replica_ids, dtype=np.int64).copy()
            )
        return identity

    def _emit_policy_rng_identity(self) -> bool:
        if hasattr(self.cfg, "get"):
            return bool(self.cfg.get("emit_policy_rng_identity", False))
        return bool(getattr(self.cfg, "emit_policy_rng_identity", False))

    def _emit_policy_rng_replica_identity(self) -> bool:
        if hasattr(self.cfg, "get"):
            return bool(self.cfg.get("emit_policy_rng_replica_identity", False))
        return bool(getattr(self.cfg, "emit_policy_rng_replica_identity", False))

    def _assign_action_rng_replica_ids(self, env_idx: np.ndarray) -> None:
        occurrences = getattr(self, "_action_rng_identity_occurrences", None)
        if occurrences is None:
            occurrences = {}
            self._action_rng_identity_occurrences = occurrences
        replica_ids = getattr(self, "_action_rng_replica_ids", None)
        if replica_ids is None:
            replica_ids = np.full(self.num_envs, -1, dtype=np.int64)
            self._action_rng_replica_ids = replica_ids
        fixed_replica_id = getattr(self, "_policy_rng_replica_id", None)
        if fixed_replica_id is not None:
            replica_ids[env_idx] = fixed_replica_id
            return
        for index in env_idx:
            env_id = int(index)
            key = (int(self.task_ids[env_id]), int(self.trial_ids[env_id]))
            if key[0] < 0 or key[1] < 0:
                raise RuntimeError("N2 action RNG replica identity is invalid")
            replica_id = occurrences.get(key, 0)
            occurrences[key] = replica_id + 1
            replica_ids[env_id] = replica_id

    def _validate_evaluation_reset_seeds(
        self, evaluation_reset_seeds, env_idx: np.ndarray
    ) -> np.ndarray | None:
        if evaluation_reset_seeds is None:
            return None
        if not self.is_eval:
            raise RuntimeError("evaluation reset seeds cannot modify training")
        expected_env_idx = np.arange(self.num_envs, dtype=np.int64)
        if not np.array_equal(env_idx, expected_env_idx):
            raise RuntimeError(
                "evaluation reset seeds require a full environment reset"
            )
        seeds = np.asarray(evaluation_reset_seeds)
        if seeds.shape != (self.num_envs,):
            raise ValueError(
                "evaluation reset seeds must have one value per environment lane"
            )
        if seeds.dtype.kind not in {"i", "u"}:
            raise TypeError("evaluation reset seeds must be integers")
        if seeds.dtype.kind == "u" and np.any(seeds > np.iinfo(np.int64).max):
            raise ValueError("evaluation reset seeds exceed int64")
        seeds = seeds.astype(np.int64, copy=False)
        if np.any(seeds < 0):
            raise ValueError("evaluation reset seeds must be non-negative")
        return seeds.copy()

    def _reconfigure(
        self, reset_state_ids, env_idx, *, evaluation_reset_seeds=None
    ):
        reconfig_env_idx = []
        reset_state_ids = np.asarray(reset_state_ids, dtype=np.int64)
        task_ids, trial_ids = self._get_task_and_trial_ids_from_reset_state_ids(
            reset_state_ids
        )
        if len(reset_state_ids) != len(env_idx) or len(task_ids) != len(env_idx):
            raise ValueError("reset-state IDs must map one-to-one to environment lanes")
        for j, env_id in enumerate(env_idx):
            task_changed = self.task_ids[env_id] != task_ids[j]
            trial_changed = self.trial_ids[env_id] != trial_ids[j]
            self.reset_state_ids[env_id] = reset_state_ids[j]
            self.task_ids[env_id] = task_ids[j]
            self.trial_ids[env_id] = trial_ids[j]
            reconfigure_on_trial_change = self.cfg.get(
                "reconfigure_on_trial_change", True
            )
            if task_changed or (
                reconfigure_on_trial_change and (trial_changed or not self.is_eval)
            ):
                reconfig_env_idx.append(env_id)
        if reconfig_env_idx:
            env_fn_params = self.get_env_fn_params(reconfig_env_idx)
            if not hasattr(self, "_simulator_bddl_paths"):
                self._simulator_bddl_paths = [""] * self.num_envs
            for env_id, params in zip(reconfig_env_idx, env_fn_params):
                self._simulator_bddl_paths[env_id] = os.path.realpath(
                    params["bddl_file_name"]
                )
            self.env.reconfigure_env_fns(env_fn_params, reconfig_env_idx)
        if evaluation_reset_seeds is None:
            base_seed = int(self.seed) * len(env_idx)
            self.env.seed(base_seed)
            self._last_simulator_reset_seeds[env_idx] = (
                base_seed + np.asarray(env_idx, dtype=np.int64)
            )
        else:
            self.env.seed(evaluation_reset_seeds.tolist())
            self._last_simulator_reset_seeds[env_idx] = evaluation_reset_seeds[
                env_idx
            ]
        self.env.reset(id=env_idx)
        variant = os.environ.get(
            "LIBERO_TYPE",
            self.cfg.get("libero_variant", "standard")
            if hasattr(self.cfg, "get")
            else "standard",
        )
        if variant != "plus":
            init_state = self._get_reset_states(env_idx=env_idx)
            self.env.set_init_state(init_state=init_state, id=env_idx)

    def _verify_routed_reset_identity(self, reset_state_ids, env_idx) -> None:
        get_identities = getattr(self.env, "get_libero_identities", None)
        if not callable(get_identities):
            raise RuntimeError(
                "queued rollout reset requires LIBERO subprocess identity probes"
            )
        identities = get_identities(id=env_idx)
        if len(identities) != len(env_idx):
            raise RuntimeError("LIBERO subprocess identity count is malformed")

        evidence = []
        for reset_state_id, env_id, identity in zip(
            reset_state_ids, env_idx, identities
        ):
            env_id = int(env_id)
            reset_state_id = int(reset_state_id)
            task_id = int(self.task_ids[env_id])
            trial_id = int(self.trial_ids[env_id])
            task = self.task_suite.get_task(task_id)
            expected_bddl = os.path.realpath(self._simulator_bddl_paths[env_id])
            actual_bddl = identity.get("bddl_file_name")
            goal_state = identity.get("goal_state")
            language_instruction = identity.get("language_instruction")
            if (
                int(self.reset_state_ids[env_id]) != reset_state_id
                or self.task_descriptions[env_id] != task.language
                or actual_bddl != expected_bddl
                or identity.get("problem_name") != identity.get("parsed_problem_name")
                or not isinstance(goal_state, list)
                or not goal_state
                or not isinstance(language_instruction, (str, list))
                or not language_instruction
                or identity.get("init_state_matches") is not True
            ):
                raise RuntimeError(
                    "queued LIBERO reset identity mismatch: "
                    f"env_id={env_id} reset_state_id={reset_state_id} "
                    f"task_id={task_id} trial_id={trial_id} "
                    f"expected_bddl={expected_bddl!r} identity={identity!r}"
                )
            self.routed_reset_identity_verified[env_id] = True
            self.routed_reset_identity_reset_state_ids[env_id] = reset_state_id
            evidence.append(
                {
                    "env_id": env_id,
                    "reset_state_id": reset_state_id,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "task_description": self.task_descriptions[env_id],
                    **identity,
                }
            )
        self._last_routed_reset_identity_evidence = evidence

    def _renderer_reset_guard(self, reset_state_ids, env_idx):
        if not self._serialize_renderer_reconfiguration():
            return nullcontext()

        task_ids, trial_ids = self._get_task_and_trial_ids_from_reset_state_ids(
            reset_state_ids
        )
        reconfigure_on_trial_change = (
            self.cfg.get("reconfigure_on_trial_change", True)
            if hasattr(self.cfg, "get")
            else getattr(self.cfg, "reconfigure_on_trial_change", True)
        )
        needs_reconfiguration = any(
            self.task_ids[env_id] != task_ids[j]
            or (
                reconfigure_on_trial_change
                and (self.trial_ids[env_id] != trial_ids[j] or not self.is_eval)
            )
            for j, env_id in enumerate(env_idx)
        )
        init_params = self.cfg.get("init_params", {})
        hard_reset = (
            init_params.get("hard_reset", True)
            if hasattr(init_params, "get")
            else getattr(init_params, "hard_reset", True)
        )
        return _renderer_file_lock(exclusive=bool(hard_reset) or needs_reconfiguration)

    def _serialize_renderer_reconfiguration(self):
        return (
            self.cfg.get("serialize_renderer_reconfiguration", False)
            if hasattr(self.cfg, "get")
            else getattr(self.cfg, "serialize_renderer_reconfiguration", False)
        )

    def _renderer_step_guard(self):
        if not self._serialize_renderer_reconfiguration():
            return nullcontext()
        return _renderer_file_lock(exclusive=False)

    def reset(
        self,
        env_idx: Optional[Union[int, list[int], np.ndarray]] = None,
        reset_state_ids=None,
        evaluation_reset_seeds=None,
    ):
        env_idx = self._normalize_env_indices(env_idx)
        evaluation_reset_seeds = self._validate_evaluation_reset_seeds(
            evaluation_reset_seeds, env_idx
        )
        uses_pending_reset_state_ids = False

        if self.is_start:
            if self._emit_policy_rng_replica_identity():
                self._action_rng_identity_occurrences.clear()
                self._action_rng_replica_ids.fill(-1)
            if self.is_eval:
                self._task_success_stats = {}
                self._eval_seen_trials = set()
                self._completed_episode_records = []
                self._exact_eval_action_chunks = {}
                self._exact_eval_initial_identities = {}
                self.start_idx = 0
                self._exact_eval_wave_elapsed_steps = 0
                pool = self.reset_state_ids_all[self.seed_offset]
                repeats = self.cfg.get("eval_reset_pool_repeats", 1)
                self._eval_reset_pool = _repeat_eval_reset_pool(
                    pool,
                    repeats,
                    lanes_per_wave=self.num_group,
                )
                self.update_reset_state_ids()
            reset_state_ids = (
                self.reset_state_ids if self.use_fixed_reset_state_ids else None
            )
            self._is_start = False

        pending_reset_state_ids = getattr(self, "_pending_reset_state_ids", None)
        if pending_reset_state_ids is not None:
            expected_env_idx = np.arange(self.num_envs, dtype=np.int64)
            if not np.array_equal(env_idx, expected_env_idx):
                raise RuntimeError(
                    "a queued rollout reset state requires a full environment reset"
                )
            reset_state_ids = pending_reset_state_ids
            uses_pending_reset_state_ids = True

        if reset_state_ids is None:
            num_reset_states = len(env_idx)
            reset_state_ids = self._get_random_reset_state_ids(num_reset_states)

        with self._renderer_reset_guard(reset_state_ids, env_idx):
            self._reconfigure(
                reset_state_ids,
                env_idx,
                evaluation_reset_seeds=evaluation_reset_seeds,
            )
            if uses_pending_reset_state_ids:
                self._verify_routed_reset_identity(reset_state_ids, env_idx)
                self._pending_reset_state_ids = None
            reset_warmup_steps = int(
                self.cfg.get("reset_warmup_steps", 15)
                if hasattr(self.cfg, "get")
                else getattr(self.cfg, "reset_warmup_steps", 15)
            )
            zero_actions = np.zeros((len(env_idx), 7))
            if self.cfg.reset_gripper_open:
                zero_actions[:, -1] = -1
            if getattr(self, "child_side_chunk_step", False):
                warmup_actions = np.repeat(
                    zero_actions[:, None, :], reset_warmup_steps, axis=1
                )
                warmup_results = self.env.chunk_step(
                    warmup_actions,
                    id=env_idx,
                    render_boundary_only=True,
                    stop_on_termination=False,
                )
                if any(
                    len(results) != reset_warmup_steps for results in warmup_results
                ):
                    raise RuntimeError(
                        "LIBERO reset warmup returned an incomplete chunk"
                    )
                raw_obs = [results[-1][0] for results in warmup_results]
                terminations = np.asarray(
                    [results[-1][2] for results in warmup_results], dtype=bool
                )
                info_lists = [results[-1][3] for results in warmup_results]
            else:
                cameras_suspended = False
                try:
                    if (
                        getattr(self, "render_chunk_boundary_only", False)
                        and reset_warmup_steps > 1
                    ):
                        self.env.set_camera_observables_enabled(False)
                        cameras_suspended = True
                    for warmup_step in range(reset_warmup_steps):
                        if cameras_suspended and warmup_step == reset_warmup_steps - 1:
                            self.env.set_camera_observables_enabled(True)
                            cameras_suspended = False
                        raw_obs, _reward, terminations, info_lists = self.env.step(
                            zero_actions, env_idx
                        )
                finally:
                    if cameras_suspended:
                        self.env.set_camera_observables_enabled(True)
        if self.current_raw_obs is None:
            self.current_raw_obs = [None] * self.num_envs
        for i, idx in enumerate(env_idx):
            self.current_raw_obs[idx] = raw_obs[i]
            self.current_info_list[idx] = info_lists[i]

        if self._emit_policy_rng_identity():
            self._elapsed_steps[env_idx] = 0
            if not hasattr(self, "_action_rng_episode_indices"):
                self._action_rng_episode_indices = np.full(
                    self.num_envs, -1, dtype=np.int64
                )
            self._action_rng_episode_indices[env_idx] += 1
            if self._emit_policy_rng_replica_identity():
                self._assign_action_rng_replica_ids(env_idx)

        obs = self._wrap_obs(self.current_raw_obs)
        infos = self._collate_current_infos()
        self._reset_metrics(env_idx)
        self._needs_reset[env_idx] = False
        self._record_exact_eval_initial_observations(obs, env_idx)
        self._deactivate_unselected_exact_eval_lanes(env_idx)
        self._current_infos = infos
        return obs, infos

    def _deactivate_unselected_exact_eval_lanes(self, env_idx) -> None:
        selected_task_ids = getattr(self, "_canonical_eval_task_ids", None)
        if selected_task_ids is None:
            return
        inactive = [
            env_id
            for env_id in env_idx
            if int(self.task_ids[env_id]) not in selected_task_ids
        ]
        self._needs_reset[inactive] = True

    def _normalize_env_indices(self, env_idx):
        if env_idx is None:
            return np.arange(self.num_envs, dtype=np.int64)
        return np.atleast_1d(np.asarray(env_idx, dtype=np.int64))

    def _collate_current_infos(self):
        keys = set().union(*(info.keys() for info in self.current_info_list))
        return {key: [info.get(key) for info in self.current_info_list] for key in keys}

    def _subprocess_step_failure_message(self, exc, env_idx, actions):
        workers = getattr(self.env, "workers", [])
        lane_contexts = []
        dead_lane_contexts = []
        exact_lane_contexts = []
        failed_worker_pid = getattr(exc, "worker_pid", None)
        action_batch = np.asarray(actions)

        for selected_idx, global_idx in enumerate(env_idx):
            worker = workers[global_idx] if global_idx < len(workers) else None
            process = getattr(worker, "process", None)
            pid = getattr(process, "pid", None)
            exitcode = getattr(process, "exitcode", None)
            try:
                alive = process.is_alive() if process is not None else None
            except (AssertionError, ValueError):
                alive = None

            action = np.asarray(action_batch[selected_idx], dtype=np.float64)
            action_finite = bool(np.isfinite(action).all())
            action_min = float(np.min(action)) if action.size else float("nan")
            action_max = float(np.max(action)) if action.size else float("nan")
            context = (
                f"local_env={int(global_idx)} "
                f"task_id={int(self.task_ids[global_idx])} "
                f"trial_id={int(self.trial_ids[global_idx])} "
                f"reset_state_id={int(self.reset_state_ids[global_idx])} "
                f"elapsed_step={int(self._elapsed_steps[global_idx])} "
                f"pid={pid} exitcode={exitcode} alive={alive} "
                f"action_finite={action_finite} "
                f"action_min={action_min:g} action_max={action_max:g} "
                f"action={np.array2string(action, precision=6, separator=',')}"
            )
            lane_contexts.append(context)
            if failed_worker_pid is not None and pid == failed_worker_pid:
                exact_lane_contexts.append(context)
            if exitcode is not None or alive is False:
                dead_lane_contexts.append(context)

        contexts = exact_lane_contexts or dead_lane_contexts or lane_contexts
        return (
            f"LIBERO subprocess step failed after {type(exc).__name__}: {exc}; "
            f"seed_offset={self.seed_offset}; worker_pid={failed_worker_pid}; "
            f"suspect_lanes=[{' | '.join(contexts)}]"
        )

    def _process_step_result(
        self,
        raw_obs,
        selected_terminations,
        info_lists,
        env_idx,
        *,
        return_observation,
        update_observations,
    ):
        for selected_idx, global_idx in enumerate(env_idx):
            if update_observations and raw_obs[selected_idx] is not None:
                self.current_raw_obs[global_idx] = raw_obs[selected_idx]
            self.current_info_list[global_idx] = info_lists[selected_idx]

        infos = self._collate_current_infos()
        raw_terminations = np.asarray(selected_terminations, dtype=bool).copy()
        full_raw_terminations = np.zeros(self.num_envs, dtype=bool)
        full_raw_terminations[env_idx] = raw_terminations
        truncations = np.zeros(self.num_envs, dtype=bool)
        truncations[env_idx] = self.elapsed_steps[env_idx] >= self.cfg.max_episode_steps
        obs = self._wrap_obs(self.current_raw_obs) if return_observation else None

        step_reward = self._calc_step_reward(raw_terminations, env_idx)

        infos = self._record_metrics(step_reward, full_raw_terminations, infos)
        effective_terminations = full_raw_terminations.copy()
        if self.ignore_terminations and not self._record_exact_eval_cells:
            infos["episode"]["success_at_end"] = to_tensor(full_raw_terminations)
            effective_terminations[:] = False
        if self._record_exact_eval_cells and getattr(
            self, "continue_after_success", False
        ):
            effective_terminations[:] = False

        truncations &= ~effective_terminations
        dones = effective_terminations | truncations
        if self._record_exact_eval_cells:
            self._queue_completed_episode_records(dones)
        self._needs_reset[dones] = True
        self._current_infos = infos
        return (
            obs,
            to_tensor(step_reward),
            to_tensor(effective_terminations),
            to_tensor(truncations),
            infos,
        )

    def step(
        self, actions=None, auto_reset=True, env_idx=None, return_observation=True
    ):
        """Step the environment with the given actions."""
        if isinstance(actions, torch.Tensor):
            actions = actions.detach().cpu().numpy()

        env_idx = self._normalize_env_indices(env_idx)
        self._elapsed_steps[env_idx] += 1
        try:
            with self._renderer_step_guard():
                raw_obs, _reward, selected_terminations, info_lists = self.env.step(
                    actions, id=env_idx
                )
        except (EOFError, ConnectionError) as exc:
            raise RuntimeError(
                self._subprocess_step_failure_message(exc, env_idx, actions)
            ) from exc
        result = self._process_step_result(
            raw_obs,
            selected_terminations,
            info_lists,
            env_idx,
            return_observation=return_observation,
            update_observations=return_observation,
        )
        _auto_reset = auto_reset and self.auto_reset
        dones = result[2].detach().cpu().numpy() | result[3].detach().cpu().numpy()
        if dones.any() and _auto_reset:
            obs, infos = result[0], result[4]
            obs, infos, _ = self._handle_auto_reset(dones, obs, infos)
            self._current_infos = infos
            return obs, result[1], result[2], result[3], infos
        return result

    def chunk_step(self, chunk_actions):
        # chunk_actions: [num_envs, chunk_step, action_dim]
        if isinstance(chunk_actions, torch.Tensor):
            chunk_actions = chunk_actions.detach().cpu().numpy()
        expected_shape = (self.num_envs, 16, 7)
        if (
            self._record_exact_eval_cells
            and tuple(chunk_actions.shape) != expected_shape
        ):
            raise ValueError(
                f"formal N2 LIBERO chunks require exact shape {expected_shape}, "
                f"got {tuple(chunk_actions.shape)}"
            )
        self._record_exact_eval_simulator_actions(chunk_actions)
        chunk_size = chunk_actions.shape[1]
        if self._emit_policy_rng_identity():
            previous_chunk_size = getattr(self, "_policy_action_chunk_size", None)
            if previous_chunk_size is None:
                self._policy_action_chunk_size = int(chunk_size)
            elif previous_chunk_size != int(chunk_size):
                raise ValueError(
                    "N2 action RNG identity requires a stable action chunk size"
                )
        obs_list = []
        infos_list = []

        chunk_rewards = []

        raw_chunk_terminations = []
        raw_chunk_truncations = []
        newly_completed = np.zeros(self.num_envs, dtype=bool)
        child_results_by_env = None
        if getattr(self, "child_side_chunk_step", False):
            initial_active_ids = np.flatnonzero(~self._needs_reset)
            action_chunks = []
            expected_steps_by_env = {}
            for env_id in initial_active_ids:
                remaining_steps = int(
                    self.cfg.max_episode_steps - self._elapsed_steps[env_id]
                )
                if remaining_steps <= 0:
                    raise RuntimeError(
                        f"active LIBERO lane {int(env_id)} has no horizon remaining"
                    )
                action_count = min(chunk_size, remaining_steps)
                action_chunks.append(chunk_actions[env_id, :action_count])
                expected_steps_by_env[int(env_id)] = action_count
            try:
                with self._renderer_step_guard():
                    child_results = self.env.chunk_step(
                        action_chunks,
                        id=initial_active_ids,
                        render_boundary_only=True,
                        stop_on_termination=not self.ignore_terminations,
                    )
            except (EOFError, ConnectionError) as exc:
                raise RuntimeError(
                    self._subprocess_step_failure_message(
                        exc,
                        initial_active_ids,
                        np.asarray([chunk[0] for chunk in action_chunks]),
                    )
                ) from exc
            child_results_by_env = {
                int(env_id): results
                for env_id, results in zip(initial_active_ids, child_results)
            }
            for env_id, results in child_results_by_env.items():
                expected_steps = expected_steps_by_env[env_id]
                if not results or len(results) > expected_steps:
                    raise RuntimeError(
                        f"LIBERO child lane {env_id} returned {len(results)} results "
                        f"for {expected_steps} actions"
                    )
                if len(results) < expected_steps and not bool(results[-1][2]):
                    raise RuntimeError(
                        f"LIBERO child lane {env_id} stopped without termination"
                    )

        cameras_suspended = False
        try:
            if (
                child_results_by_env is None
                and getattr(self, "render_chunk_boundary_only", False)
                and chunk_size > 1
            ):
                self.env.set_camera_observables_enabled(False)
                cameras_suspended = True
            for i in range(chunk_size):
                return_observation = (
                    i == chunk_size - 1
                    if child_results_by_env is not None
                    else not cameras_suspended
                )
                if (
                    child_results_by_env is None
                    and cameras_suspended
                    and i == chunk_size - 1
                ):
                    self.env.set_camera_observables_enabled(True)
                    cameras_suspended = False
                    return_observation = True
                if child_results_by_env is None:
                    active_ids = np.flatnonzero(~self._needs_reset)
                else:
                    active_ids = np.asarray(
                        [
                            env_id
                            for env_id, results in child_results_by_env.items()
                            if i < len(results)
                        ],
                        dtype=np.int64,
                    )
                if len(active_ids) > 0:
                    needs_reset_before = self._needs_reset.copy()
                    if child_results_by_env is None:
                        actions = chunk_actions[active_ids, i]
                        (
                            extracted_obs,
                            step_reward,
                            terminations,
                            truncations,
                            infos,
                        ) = self.step(
                            actions,
                            auto_reset=False,
                            env_idx=active_ids,
                            return_observation=return_observation,
                        )
                    else:
                        step_results = [
                            child_results_by_env[int(env_id)][i]
                            for env_id in active_ids
                        ]
                        self._elapsed_steps[active_ids] += 1
                        (
                            extracted_obs,
                            step_reward,
                            terminations,
                            truncations,
                            infos,
                        ) = self._process_step_result(
                            [result[0] for result in step_results],
                            [result[2] for result in step_results],
                            [result[3] for result in step_results],
                            active_ids,
                            return_observation=return_observation,
                            update_observations=True,
                        )
                    newly_completed |= ~needs_reset_before & self._needs_reset
                else:
                    extracted_obs = (
                        self._wrap_obs(self.current_raw_obs)
                        if return_observation
                        else None
                    )
                    step_reward = torch.zeros(self.num_envs, dtype=torch.float32)
                    terminations = torch.zeros(self.num_envs, dtype=torch.bool)
                    truncations = torch.zeros(self.num_envs, dtype=torch.bool)
                    infos = copy.deepcopy(self._current_infos)
                obs_list.append(extracted_obs)
                infos_list.append(infos)

                chunk_rewards.append(step_reward)
                raw_chunk_terminations.append(terminations)
                raw_chunk_truncations.append(truncations)
        finally:
            if cameras_suspended:
                self.env.set_camera_observables_enabled(True)

        chunk_rewards = torch.stack(chunk_rewards, dim=1)  # [num_envs, chunk_steps]
        raw_chunk_terminations = torch.stack(
            raw_chunk_terminations, dim=1
        )  # [num_envs, chunk_steps]
        raw_chunk_truncations = torch.stack(
            raw_chunk_truncations, dim=1
        )  # [num_envs, chunk_steps]

        past_terminations = raw_chunk_terminations.any(dim=1)
        past_truncations = raw_chunk_truncations.any(dim=1)

        # eval_count_mask: per-env bool, True if this completion counts toward eval metrics.
        eval_count_mask = None
        if newly_completed.any() and self.auto_reset:
            obs_list[-1], infos_list[-1], eval_count_mask = self._handle_auto_reset(
                newly_completed, obs_list[-1], infos_list[-1]
            )
            self._current_infos = infos_list[-1]

        if self.auto_reset:
            chunk_terminations = torch.zeros_like(raw_chunk_terminations)
            chunk_terminations[:, -1] = past_terminations

            chunk_truncations = torch.zeros_like(raw_chunk_truncations)
            chunk_truncations[:, -1] = past_truncations

            if eval_count_mask is not None and getattr(
                self, "mask_duplicate_eval_completions", True
            ):
                eval_count_mask = torch.tensor(
                    eval_count_mask,
                    dtype=torch.bool,
                    device=past_terminations.device,
                )
                chunk_terminations[:, -1] &= eval_count_mask
                chunk_truncations[:, -1] &= eval_count_mask
        else:
            chunk_terminations = raw_chunk_terminations.clone()
            chunk_truncations = raw_chunk_truncations.clone()

        if self._record_exact_eval_cells or self._advance_eval_pool_on_wave_boundary:
            self._exact_eval_wave_elapsed_steps = getattr(
                self, "_exact_eval_wave_elapsed_steps", 0
            ) + int(chunk_size)
            wave_steps = int(self.cfg.max_steps_per_rollout_epoch)
            if self._exact_eval_wave_elapsed_steps > wave_steps:
                raise RuntimeError(
                    "LIBERO eval crossed a rollout-epoch boundary"
                )
            if self._exact_eval_wave_elapsed_steps == wave_steps:
                if not self._needs_reset.all():
                    raise RuntimeError(
                        "LIBERO eval wave ended with active lanes"
                    )
                next_obs = self._advance_exact_eval_wave()
                if next_obs is not None:
                    obs_list[-1] = next_obs
                self._exact_eval_wave_elapsed_steps = 0
        return (
            obs_list,
            chunk_rewards,
            chunk_terminations,
            chunk_truncations,
            infos_list,
        )

    def _handle_auto_reset(self, dones, _final_obs, infos):
        if self.is_eval:
            return self._handle_eval_auto_reset(dones, _final_obs, infos)
        obs, infos = self._handle_train_auto_reset(dones, _final_obs, infos)
        return obs, infos, None

    def _handle_eval_auto_reset(self, dones, _final_obs, infos):
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)

        count_mask = record_completed_episode_task_stats(
            env_idx,
            final_info,
            self.task_ids,
            self.trial_ids,
            self.num_envs,
            self._eval_seen_trials,
            self._task_success_stats,
        )

        if self._record_exact_eval_cells or getattr(
            self, "_advance_eval_pool_on_wave_boundary", False
        ):
            obs = _final_obs
            infos = {}
        else:
            new_reset_state_ids = self._get_ordered_reset_state_ids(len(env_idx))
            valid_mask = new_reset_state_ids >= 0
            env_to_reset = env_idx[valid_mask]
            if len(env_to_reset) > 0:
                self.reset_state_ids[env_to_reset] = new_reset_state_ids[valid_mask]
                obs, infos = self.reset(
                    env_idx=env_to_reset,
                    reset_state_ids=self.reset_state_ids[env_to_reset],
                )
            else:
                obs = _final_obs
                infos = {}

        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = np.asarray(dones, dtype=bool) & count_mask
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos, count_mask

    def _advance_exact_eval_wave(self):
        env_idx = np.flatnonzero(self._needs_reset)
        new_reset_state_ids = self._get_ordered_reset_state_ids(len(env_idx))
        valid_mask = new_reset_state_ids >= 0
        env_to_reset = env_idx[valid_mask]
        if len(env_to_reset) == 0:
            return None
        self.reset_state_ids[env_to_reset] = new_reset_state_ids[valid_mask]
        obs, _infos = self.reset(
            env_idx=env_to_reset,
            reset_state_ids=self.reset_state_ids[env_to_reset],
        )
        return obs

    def _handle_train_auto_reset(self, dones, _final_obs, infos):
        final_obs = copy.deepcopy(_final_obs)
        env_idx = np.arange(0, self.num_envs)[dones]
        final_info = copy.deepcopy(infos)

        if self.use_fixed_reset_state_ids:
            self.update_reset_state_ids()
            obs, infos = self.reset(
                env_idx=env_idx,
                reset_state_ids=self.reset_state_ids[env_idx],
            )
        else:
            obs, infos = self.reset(env_idx=env_idx, reset_state_ids=None)

        infos["final_observation"] = final_obs
        infos["final_info"] = final_info
        infos["_final_info"] = np.asarray(dones, dtype=bool)
        infos["_final_observation"] = dones
        infos["_elapsed_steps"] = dones
        return obs, infos

    def _calc_step_reward(self, terminations, env_idx):
        step_penalty = -1 if self.use_step_penalty else 0
        termination_bonus = self.cfg.reward_coef * terminations
        selected_reward = step_penalty + termination_bonus
        reward = np.zeros(self.num_envs)

        if self.use_rel_reward:
            reward[env_idx] = selected_reward - self.prev_step_reward[env_idx]
            self.prev_step_reward[env_idx] = selected_reward
        else:
            reward[env_idx] = selected_reward
        return reward
