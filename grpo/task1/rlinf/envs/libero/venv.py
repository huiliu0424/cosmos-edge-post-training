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

import multiprocessing
import os
import traceback
import warnings
from multiprocessing import connection
from typing import Any, Callable, Optional, Union

import gym
import numpy as np

from rlinf.envs.libero.utils import get_libero_type
from rlinf.envs.venv import (
    BaseVectorEnv,
    CloudpickleWrapper,
    EnvWorker,
    ShArray,
    SubprocEnvWorker,
    SubprocVectorEnv,
    _setup_buf,
)
from rlinf.envs.venv.venv import SubprocEnvError, _SubprocEnvError

# ---------------------------------------------------------------------------
# Dynamic Module Import Logic for Libero Pro / Plus
# ---------------------------------------------------------------------------
libero_type = get_libero_type()

if libero_type == "pro":
    try:
        from liberopro.liberopro.envs import OffScreenRenderEnv
    except ImportError as e:
        print(
            f"[Venv] Warning: LIBERO_TYPE=pro but import failed ({e}). Falling back to standard libero..."
        )
        from libero.libero.envs import OffScreenRenderEnv

elif libero_type == "plus":
    try:
        from liberoplus.liberoplus.envs import OffScreenRenderEnv
    except ImportError as e:
        print(
            f"[Venv] Warning: LIBERO_TYPE=plus but import failed ({e}). Falling back to standard libero..."
        )
        from libero.libero.envs import OffScreenRenderEnv

else:
    try:
        from libero.libero.envs import OffScreenRenderEnv
    except ImportError:
        try:
            from liberopro.liberopro.envs import OffScreenRenderEnv
        except ImportError:
            try:
                from liberoplus.liberoplus.envs import OffScreenRenderEnv
            except ImportError:
                raise ImportError(
                    "Could not import OffScreenRenderEnv from libero, liberopro, or liberoplus."
                )


gym_old_venv_step_type = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
gym_new_venv_step_type = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]
warnings.simplefilter("once", DeprecationWarning)
_LIBERO_ENV_READY = "__rlinf_libero_env_ready__"


def _set_camera_observables_enabled(env: gym.Env, enabled: bool) -> int:
    def resolve_observable_owner() -> tuple[gym.Env, dict[str, Any]]:
        owner = env
        seen = set()
        while owner is not None and id(owner) not in seen:
            seen.add(id(owner))
            observables = getattr(owner, "_observables", None)
            if isinstance(observables, dict):
                return owner, observables
            owner = getattr(owner, "env", None)
        raise RuntimeError("LIBERO environment does not expose observable metadata")

    def set_enabled_without_reset(observable: Any, enabled: bool) -> None:
        if not hasattr(observable, "_enabled"):
            raise RuntimeError(
                "LIBERO camera observable does not expose its enabled state"
            )
        # Robosuite's public setter clears the sampled value and sampling clock.
        observable._enabled = enabled

    suspended_name = "_rlinf_suspended_camera_observables"
    _, observables = resolve_observable_owner()
    if enabled:
        names = tuple(getattr(env, suspended_name, ()))
        for name in names:
            set_enabled_without_reset(observables[name], True)
        if hasattr(env, suspended_name):
            delattr(env, suspended_name)
        return len(names)

    if hasattr(env, suspended_name):
        raise RuntimeError("LIBERO camera observables are already suspended")
    names = tuple(
        name
        for name, observable in observables.items()
        if getattr(observable, "modality", None) == "image" and observable.is_enabled()
    )
    if not names:
        raise RuntimeError("LIBERO environment has no enabled camera observables")
    for name in names:
        set_enabled_without_reset(observables[name], False)
    setattr(env, suspended_name, names)
    return len(names)


def _make_render_context_current(env: gym.Env) -> None:
    sim = getattr(env, "sim", None)
    render_context = getattr(sim, "_render_context_offscreen", None)
    if render_context is None:
        return

    if not getattr(render_context, "_rlinf_rebinds_read_pixels", False):
        read_pixels = render_context.read_pixels

        def read_pixels_with_current_context(*args, **kwargs):
            render_context.gl_ctx.make_current()
            return read_pixels(*args, **kwargs)

        render_context.read_pixels = read_pixels_with_current_context
        render_context._rlinf_rebinds_read_pixels = True

    render_context.gl_ctx.make_current()


def _get_current_observation(env: gym.Env) -> Any:
    owner = env
    seen = set()
    while owner is not None and id(owner) not in seen:
        seen.add(id(owner))
        get_observations = getattr(owner, "_get_observations", None)
        if callable(get_observations):
            return get_observations(force_update=True)
        owner = getattr(owner, "env", None)
    raise RuntimeError("LIBERO environment does not expose _get_observations")


def _get_libero_identity(env: gym.Env) -> dict[str, Any]:
    simulator = getattr(env, "env", None)
    if simulator is None:
        raise RuntimeError("LIBERO environment does not expose its simulator")

    bddl_file_name = getattr(simulator, "bddl_file_name", None)
    parsed_problem = getattr(simulator, "parsed_problem", None)
    if not isinstance(bddl_file_name, str) or not isinstance(parsed_problem, dict):
        raise RuntimeError("LIBERO simulator does not expose BDDL identity")

    expected_init_state = getattr(env, "_rlinf_last_init_state", None)
    if expected_init_state is None:
        raise RuntimeError("LIBERO simulator has no routed init-state record")
    actual_init_state = np.asarray(env.get_sim_state())
    expected_init_state = np.asarray(expected_init_state)

    return {
        "bddl_file_name": os.path.realpath(bddl_file_name),
        "problem_name": getattr(env, "problem_name", None),
        "parsed_problem_name": parsed_problem.get("problem_name"),
        "language_instruction": getattr(env, "language_instruction", None),
        "goal_state": parsed_problem.get("goal_state"),
        "init_state_matches": bool(
            actual_init_state.shape == expected_init_state.shape
            and np.array_equal(actual_init_state, expected_init_state)
        ),
        "init_state_size": int(expected_init_state.size),
    }


def _run_action_chunk(env: gym.Env, data: dict[str, Any]) -> list[tuple]:
    actions = np.asarray(data["actions"])
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError(
            "LIBERO child action chunk must have shape [steps, action_dim]"
        )

    render_boundary_only = bool(data["render_boundary_only"])
    stop_on_termination = bool(data["stop_on_termination"])
    cameras_suspended = False
    results = []
    try:
        if render_boundary_only and len(actions) > 1:
            _set_camera_observables_enabled(env, False)
            cameras_suspended = True

        for step_index, action in enumerate(actions):
            observation_available = not cameras_suspended
            if cameras_suspended and step_index == len(actions) - 1:
                _set_camera_observables_enabled(env, True)
                cameras_suspended = False
                observation_available = True

            _make_render_context_current(env)
            observation, reward, termination, info = env.step(action)
            if bool(termination) and stop_on_termination and cameras_suspended:
                _set_camera_observables_enabled(env, True)
                cameras_suspended = False
                _make_render_context_current(env)
                observation = _get_current_observation(env)
                observation_available = True

            if not observation_available:
                observation = None
            results.append((observation, reward, termination, info))
            if bool(termination) and stop_on_termination:
                break
    finally:
        if cameras_suspended:
            _set_camera_observables_enabled(env, True)

    return results


def _worker(
    parent: connection.Connection,
    p: connection.Connection,
    env_fn_wrapper: CloudpickleWrapper,
    obs_bufs: Optional[Union[dict, tuple, ShArray]] = None,
) -> None:
    def _encode_obs(
        obs: Union[dict, tuple, np.ndarray], buffer: Union[dict, tuple, ShArray]
    ) -> None:
        if isinstance(obs, np.ndarray) and isinstance(buffer, ShArray):
            buffer.save(obs)
        elif isinstance(obs, tuple) and isinstance(buffer, tuple):
            for o, b in zip(obs, buffer):
                _encode_obs(o, b)
        elif isinstance(obs, dict) and isinstance(buffer, dict):
            for k in obs.keys():
                _encode_obs(obs[k], buffer[k])
        return None

    parent.close()
    try:
        env = env_fn_wrapper.data()
    except BaseException as exc:  # noqa: BLE001 - report startup across the pipe
        try:
            p.send(
                _SubprocEnvError(
                    f"{type(exc).__name__}: {exc}",
                    traceback.format_exc(),
                    "startup",
                )
            )
        finally:
            p.close()
        return
    p.send(_LIBERO_ENV_READY)
    try:
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:  # the pipe has been closed
                p.close()
                break
            if cmd == "step":
                _make_render_context_current(env)
                env_return = env.step(data)
                if obs_bufs is not None:
                    _encode_obs(env_return[0], obs_bufs)
                    env_return = (None, *env_return[1:])
                p.send(env_return)
            elif cmd == "chunk_step":
                try:
                    p.send(_run_action_chunk(env, data))
                except BaseException as exc:  # noqa: BLE001 - report across pipe
                    p.send(
                        _SubprocEnvError(
                            f"{type(exc).__name__}: {exc}",
                            traceback.format_exc(),
                            cmd,
                        )
                    )
                    p.close()
                    break
            elif cmd == "reset":
                _make_render_context_current(env)
                retval = env.reset(**data)
                _make_render_context_current(env)
                reset_returns_info = (
                    isinstance(retval, (tuple, list))
                    and len(retval) == 2
                    and isinstance(retval[1], dict)
                )
                if reset_returns_info:
                    obs, info = retval
                else:
                    obs = retval
                if obs_bufs is not None:
                    _encode_obs(obs, obs_bufs)
                    obs = None
                if reset_returns_info:
                    p.send((obs, info))
                else:
                    p.send(obs)
            elif cmd == "close":
                p.send(env.close())
                p.close()
                break
            elif cmd == "render":
                _make_render_context_current(env)
                p.send(env.render(**data) if hasattr(env, "render") else None)
            elif cmd == "seed":
                if hasattr(env, "seed"):
                    p.send(env.seed(data))
                else:
                    env.reset(seed=data)
                    p.send(None)
            elif cmd == "getattr":
                p.send(getattr(env, data) if hasattr(env, data) else None)
            elif cmd == "setattr":
                setattr(env.unwrapped, data["key"], data["value"])
            elif cmd == "check_success":
                p.send(env.check_success())
            elif cmd == "get_segmentation_of_interest":
                _make_render_context_current(env)
                p.send(env.get_segmentation_of_interest(data))
            elif cmd == "get_sim_state":
                p.send(env.get_sim_state())
            elif cmd == "set_init_state":
                _make_render_context_current(env)
                obs = env.set_init_state(data)
                env._rlinf_last_init_state = np.asarray(data).copy()
                p.send(obs)
            elif cmd == "get_libero_identity":
                try:
                    p.send(_get_libero_identity(env))
                except BaseException as exc:  # noqa: BLE001 - report across pipe
                    p.send(
                        _SubprocEnvError(
                            f"{type(exc).__name__}: {exc}",
                            traceback.format_exc(),
                            cmd,
                        )
                    )
                    p.close()
                    break
            elif cmd == "reconfigure":
                env.close()
                seed = data.pop("seed")
                env = OffScreenRenderEnv(**data)
                env.seed(seed)
                _make_render_context_current(env)
                p.send(None)
            elif cmd == "set_camera_observables_enabled":
                try:
                    result = _set_camera_observables_enabled(env, bool(data))
                except BaseException as exc:  # noqa: BLE001 - report across pipe
                    p.send(
                        _SubprocEnvError(
                            f"{type(exc).__name__}: {exc}",
                            traceback.format_exc(),
                            cmd,
                        )
                    )
                    p.close()
                    break
                p.send(result)
            else:
                p.close()
                raise NotImplementedError
    except KeyboardInterrupt:
        p.close()


class ReconfigureSubprocEnvWorker(SubprocEnvWorker):
    def __init__(
        self,
        env_fn: Callable[[], gym.Env],
        share_memory: bool = False,
        startup_timeout_s: float = 300.0,
    ):
        ctx = multiprocessing.get_context("spawn")
        self.parent_remote, self.child_remote = ctx.Pipe()
        self.share_memory = share_memory
        self.buffer: Optional[Union[dict, tuple, ShArray]] = None
        if self.share_memory:
            dummy = env_fn()
            obs_space = dummy.observation_space
            dummy.close()
            del dummy
            self.buffer = _setup_buf(obs_space)
        args = (
            self.parent_remote,
            self.child_remote,
            CloudpickleWrapper(env_fn),
            self.buffer,
        )
        self.process = ctx.Process(target=_worker, args=args, daemon=True)
        self.process.start()
        self.child_remote.close()
        if not self.parent_remote.poll(startup_timeout_s):
            self.process.terminate()
            self.process.join(timeout=2.0)
            raise TimeoutError(
                f"Timed out waiting {startup_timeout_s}s for LIBERO env startup"
            )
        startup_result = self.parent_remote.recv()
        if isinstance(startup_result, _SubprocEnvError):
            self.process.join(timeout=2.0)
            raise SubprocEnvError(
                f"Subprocess env failed on '{startup_result.cmd}': "
                f"{startup_result.message}\n"
                f"--- child traceback ---\n{startup_result.traceback_str}"
            )
        if startup_result != _LIBERO_ENV_READY:
            self.process.terminate()
            self.process.join(timeout=2.0)
            raise RuntimeError(
                f"Unexpected LIBERO env startup response: {startup_result!r}"
            )
        EnvWorker.__init__(self, env_fn)

    def recv(self):
        try:
            return super().recv()
        except (EOFError, ConnectionError) as exc:
            exc.worker_pid = self.process.pid
            raise

    def reconfigure_env_fn(self, env_fn_param):
        self.parent_remote.send(["reconfigure", env_fn_param])
        return self.parent_remote.recv()

    def set_camera_observables_enabled(self, enabled: bool) -> int:
        self.parent_remote.send(["set_camera_observables_enabled", enabled])
        result = self.parent_remote.recv()
        if isinstance(result, _SubprocEnvError):
            raise SubprocEnvError(
                f"Subprocess env failed on '{result.cmd}' command: "
                f"{result.message}\n--- child traceback ---\n{result.traceback_str}"
            )
        return result

    def get_libero_identity(self) -> dict[str, Any]:
        self.parent_remote.send(["get_libero_identity", None])
        result = self.parent_remote.recv()
        if isinstance(result, _SubprocEnvError):
            raise SubprocEnvError(
                f"Subprocess env failed on '{result.cmd}' command: "
                f"{result.message}\n--- child traceback ---\n{result.traceback_str}"
            )
        if not isinstance(result, dict):
            raise RuntimeError("LIBERO subprocess returned malformed identity")
        return result

    def send_action_chunk(
        self,
        actions: np.ndarray,
        *,
        render_boundary_only: bool,
        stop_on_termination: bool,
    ) -> None:
        self.parent_remote.send(
            [
                "chunk_step",
                {
                    "actions": actions,
                    "render_boundary_only": render_boundary_only,
                    "stop_on_termination": stop_on_termination,
                },
            ]
        )


class ReconfigureSubprocEnv(SubprocVectorEnv):
    def __init__(self, env_fns: list[Callable[[], gym.Env]], **kwargs: Any) -> None:
        def worker_fn(fn: Callable[[], gym.Env]) -> ReconfigureSubprocEnvWorker:
            return ReconfigureSubprocEnvWorker(fn, share_memory=False)

        BaseVectorEnv.__init__(self, env_fns, worker_fn, **kwargs)

    def reconfigure_env_fns(self, env_fns, id=None):
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)

        for j, i in enumerate(id):
            self.workers[i].reconfigure_env_fn(env_fns[j])

    def set_camera_observables_enabled(self, enabled: bool, id=None) -> list[int]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        return [self.workers[i].set_camera_observables_enabled(enabled) for i in id]

    def get_libero_identities(self, id=None) -> list[dict[str, Any]]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        return [self.workers[i].get_libero_identity() for i in id]

    def chunk_step(
        self,
        action_chunks,
        id=None,
        *,
        render_boundary_only: bool,
        stop_on_termination: bool,
    ) -> list[list[tuple]]:
        self._assert_is_not_closed()
        id = self._wrap_id(id)
        if self.is_async:
            self._assert_id(id)
        if len(action_chunks) != len(id):
            raise ValueError(
                "LIBERO action chunk count must match selected environment count"
            )

        results = []
        if self.serial_execution:
            for chunk, env_id in zip(action_chunks, id):
                worker = self.workers[env_id]
                worker.send_action_chunk(
                    chunk,
                    render_boundary_only=render_boundary_only,
                    stop_on_termination=stop_on_termination,
                )
                results.append(worker.recv())
        else:
            for chunk, env_id in zip(action_chunks, id):
                self.workers[env_id].send_action_chunk(
                    chunk,
                    render_boundary_only=render_boundary_only,
                    stop_on_termination=stop_on_termination,
                )
            results = [self.workers[env_id].recv() for env_id in id]

        for env_id, lane_results in zip(id, results):
            for env_return in lane_results:
                env_return[-1]["env_id"] = env_id
        return results
