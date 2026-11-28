"""Run train-image reward-runtime qualification on one exact 8-GPU Ray node."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GPU_COUNT = 8
DEFAULT_NUM_CPUS = 88
DEFAULT_NUM_WORKERS = 2
ACTOR_STOP_TIMEOUT_SECONDS = 30.0
PROCESS_STOP_TIMEOUT_SECONDS = 10.0
SYSTEM_SITE_PACKAGES = Path("/usr/local/lib/python3.12/dist-packages")
SYSTEM_PYTHON_EXECUTABLE = "/usr/bin/python3"
_RAY_PACKAGE_DIRECTORY_RE = re.compile(r"_ray_pkg_[0-9a-f]+\Z")
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SEALED_ROOT_ENV = "WM_REWARD_SEALED_ROOT"
_SEALED_TREE_SHA256_ENV = "WM_REWARD_SEALED_TREE_SHA256"
_SEALED_ROOT_PARENT = Path("/tmp")
EXPECTED_RUNTIME = {
    "python": "3.12.3",
    "torch": "2.7.0a0+79aa17489c.nv25.04",
    "cuda": "12.9",
    "nccl": "2.26.3",
    "transformers": "4.51.3",
    "av": "15.0.0",
    "torchvision": "0.22.0a0",
}
_PARENT_DEATH_TRAMPOLINE = r"""
import ctypes
import os
import signal
import sys

parent_pid = os.getppid()
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, int(signal.SIGTERM), 0, 0, 0) != 0:
    error = ctypes.get_errno()
    raise OSError(error, os.strerror(error))
if os.getppid() != parent_pid:
    os.kill(os.getpid(), signal.SIGTERM)
os.execvp(sys.argv[1], sys.argv[1:])
""".strip()


@dataclass(frozen=True)
class QualificationRequest:
    output_dir: Path
    s3_output_uri: str
    node_id: str | None
    num_cpus: int
    num_workers: int


@dataclass(frozen=True)
class MaterializedRewardIdentity:
    package_id: str
    root_kind: str


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the frozen reward-runtime qualification on one hard-affined 8-GPU Ray actor in the pinned train image."
        )
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--s3-output-uri", required=True)
    parser.add_argument("--node-id")
    parser.add_argument("--num-cpus", type=int, default=DEFAULT_NUM_CPUS)
    parser.add_argument("--nproc-per-node", type=int, default=GPU_COUNT)
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS)
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _validate_output_dir(raw_output_dir: str) -> Path:
    if raw_output_dir != raw_output_dir.strip() or "\\" in raw_output_dir:
        raise ValueError("output-dir must be an exact absolute path beneath /tmp")
    output_dir = Path(raw_output_dir)
    if not output_dir.is_absolute():
        raise ValueError("output-dir must be an exact absolute path beneath /tmp")
    if any(part in {"", ".", ".."} for part in raw_output_dir[1:].split("/")):
        raise ValueError("output-dir must not contain empty or traversal components")

    resolved = output_dir.resolve()
    from wm_reward_model.qualify_train_image_runtime import _require_node_local

    _require_node_local(resolved, name="output-dir")
    if resolved.exists():
        raise FileExistsError(resolved)
    return resolved


def _validate_request(args: argparse.Namespace) -> QualificationRequest:
    if int(args.nproc_per_node) != GPU_COUNT:
        raise ValueError("nproc-per-node must be exactly 8")
    if int(args.num_cpus) != DEFAULT_NUM_CPUS:
        raise ValueError("num-cpus must be exactly 88")
    if int(args.num_workers) < 0:
        raise ValueError("num-workers must be non-negative")
    if args.node_id is not None and (not str(args.node_id) or str(args.node_id) != str(args.node_id).strip()):
        raise ValueError("node-id must be a non-empty exact Ray NodeID")

    output_dir = _validate_output_dir(str(args.output_dir))
    from wm_reward_model.score_generated import _validate_s3_output_uri

    s3_output_uri = _validate_s3_output_uri(str(args.s3_output_uri))
    return QualificationRequest(
        output_dir=output_dir,
        s3_output_uri=s3_output_uri,
        node_id=None if args.node_id is None else str(args.node_id),
        num_cpus=int(args.num_cpus),
        num_workers=int(args.num_workers),
    )


def _select_node(
    nodes: Sequence[Mapping[str, Any]],
    *,
    requested_node_id: str | None,
    num_cpus: int,
) -> dict[str, Any]:
    live_nodes = [node for node in nodes if node.get("Alive") is True]
    if len(live_nodes) != 1:
        raise RuntimeError("qualification requires exactly one live Ray node")
    selected = dict(live_nodes[0])
    node_id = selected.get("NodeID")
    resources = selected.get("Resources")
    if not isinstance(node_id, str) or not node_id:
        raise RuntimeError("selected live Ray node has no exact NodeID")
    if requested_node_id is not None and requested_node_id != node_id:
        raise RuntimeError("--node-id does not match the sole live Ray node")
    if not isinstance(resources, Mapping):
        raise RuntimeError("selected live Ray node has no resource inventory")
    if resources.get("GPU") != GPU_COUNT:
        raise RuntimeError("selected Ray node must expose exactly 8 GPUs")
    cpu_count = resources.get("CPU")
    if not isinstance(cpu_count, int | float) or isinstance(cpu_count, bool):
        raise RuntimeError("selected Ray node has an invalid CPU resource count")
    if cpu_count != num_cpus:
        raise RuntimeError(f"selected Ray node must expose exactly {num_cpus} CPUs")
    accelerator_resources = {
        str(key): float(value)
        for key, value in resources.items()
        if str(key).startswith("accelerator_type:") and float(value) > 0
    }
    if accelerator_resources != {"accelerator_type:H100": 1.0}:
        raise RuntimeError(f"selected Ray node must expose only accelerator_type:H100, got {accelerator_resources}")
    return selected


def _validate_materialized_reward_root(
    working_dir: Path,
    module_file: Path,
) -> Path:
    working_dir = working_dir.resolve()
    sealed_identity = _sealed_source_identity()
    if sealed_identity is not None:
        sealed_root, _ = sealed_identity
        return _reward_root_containing_module(sealed_root, module_file)

    if (
        _RAY_PACKAGE_DIRECTORY_RE.fullmatch(working_dir.name) is None
        or working_dir.parent.name != "working_dir_files"
        or working_dir.parent.parent.name != "runtime_resources"
    ):
        raise RuntimeError("driver and actor must run from an immutable Ray working_dir package")

    return _reward_root_containing_module(working_dir, module_file)


def _reward_root_containing_module(
    working_dir: Path,
    module_file: Path,
) -> Path:
    working_dir = working_dir.resolve()

    module_file = module_file.resolve()
    for reward_root in (working_dir, working_dir / "reward"):
        try:
            relative_module = module_file.relative_to(reward_root.resolve())
        except ValueError:
            continue
        if relative_module.parts and relative_module.parts[0] == "wm_reward_model":
            return reward_root.resolve()
    raise RuntimeError("wm_reward_model does not resolve beneath the materialized reward package root")


def _sealed_source_identity() -> tuple[Path, str] | None:
    raw_root = os.environ.get(_SEALED_ROOT_ENV)
    raw_tree_sha256 = os.environ.get(_SEALED_TREE_SHA256_ENV)
    if raw_root is None and raw_tree_sha256 is None:
        return None
    if raw_root is None or raw_tree_sha256 is None:
        raise RuntimeError("sealed reward source identity is incomplete")
    if raw_root != raw_root.strip() or "\\" in raw_root:
        raise RuntimeError("sealed reward source root is invalid")
    if _SHA256_RE.fullmatch(raw_tree_sha256) is None:
        raise RuntimeError("sealed reward source tree SHA-256 is invalid")

    configured_root = Path(raw_root)
    if not configured_root.is_absolute() or configured_root.is_symlink():
        raise RuntimeError("sealed reward source root must be an absolute non-symlink")
    sealed_root = configured_root.resolve()
    if sealed_root.parent != _SEALED_ROOT_PARENT or not sealed_root.name.endswith("-sealed-source"):
        raise RuntimeError("sealed reward source root must be a run-scoped directory beneath /tmp")

    seal_path = sealed_root / "SOURCE_SEAL.json"
    try:
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError("sealed reward source has no valid SOURCE_SEAL.json") from error
    if (
        seal.get("tree_sha256") != raw_tree_sha256
        or seal.get("failed_or_diagnostic_bundle_reused") is not False
    ):
        raise RuntimeError("sealed reward source identity differs from its source seal")
    return sealed_root, raw_tree_sha256


def _materialized_reward_package_root() -> Path:
    import wm_reward_model

    module_file = getattr(wm_reward_model, "__file__", None)
    if not isinstance(module_file, str) or not module_file:
        raise RuntimeError("wm_reward_model has no concrete module path")
    return _validate_materialized_reward_root(Path.cwd(), Path(module_file))


def _materialized_reward_identity(
    reward_package_root: Path,
) -> MaterializedRewardIdentity:
    root = reward_package_root.resolve()
    sealed_identity = _sealed_source_identity()
    if sealed_identity is not None:
        sealed_root, tree_sha256 = sealed_identity
        if root == sealed_root:
            root_kind = "sealed"
        elif root == sealed_root / "reward":
            root_kind = "sealed_reward"
        else:
            raise RuntimeError("reward package root differs from the sealed source root")
        return MaterializedRewardIdentity(
            package_id=f"sealed-{tree_sha256}",
            root_kind=root_kind,
        )
    if _RAY_PACKAGE_DIRECTORY_RE.fullmatch(root.name) is not None:
        package_root = root
        root_kind = "package"
    elif root.name == "reward" and _RAY_PACKAGE_DIRECTORY_RE.fullmatch(root.parent.name) is not None:
        package_root = root.parent
        root_kind = "reward"
    else:
        raise RuntimeError("reward package root must be an immutable Ray working_dir top-level root")
    if package_root.parent.name != "working_dir_files" or package_root.parent.parent.name != "runtime_resources":
        raise RuntimeError("reward package root must be an immutable Ray working_dir top-level root")
    return MaterializedRewardIdentity(
        package_id=package_root.name,
        root_kind=root_kind,
    )


def _require_materialized_reward_identity(
    reward_package_root: Path,
    *,
    expected_package_id: str,
) -> MaterializedRewardIdentity:
    actual = _materialized_reward_identity(reward_package_root)
    if actual.package_id != expected_package_id:
        raise RuntimeError(
            "qualification actor materialized reward package identity mismatch: "
            f"actor={actual.package_id!r}/{actual.root_kind}, driver={expected_package_id!r}"
        )
    return actual


def _format_nccl_version(version: object) -> str:
    if isinstance(version, tuple | list) and len(version) == 3:
        return ".".join(str(int(component)) for component in version)
    if isinstance(version, int) and not isinstance(version, bool):
        return f"{version // 10000}.{(version % 10000) // 100}.{version % 100}"
    return str(version)


def _collect_actor_runtime() -> dict[str, Any]:
    import av
    import torch
    import torchvision
    import transformers

    import wm_reward_model

    module_paths = {}
    for name, module in (
        ("torch", torch),
        ("transformers", transformers),
        ("av", av),
        ("torchvision", torchvision),
        ("wm_reward_model", wm_reward_model),
    ):
        module_file = getattr(module, "__file__", None)
        if not isinstance(module_file, str) or not module_file:
            raise RuntimeError(f"{name} has no concrete module path")
        module_paths[name] = str(Path(module_file).resolve())

    return {
        "python": ".".join(str(component) for component in sys.version_info[:3]),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "nccl": _format_nccl_version(torch.cuda.nccl.version()),
        "transformers": str(transformers.__version__),
        "av": str(av.__version__),
        "torchvision": str(torchvision.__version__),
        "python_prefix": str(Path(sys.prefix).resolve()),
        "python_base_prefix": str(Path(sys.base_prefix).resolve()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_count": int(torch.cuda.device_count()),
        "cuda_device_names": [str(torch.cuda.get_device_name(index)) for index in range(torch.cuda.device_count())],
        "module_paths": module_paths,
    }


def _is_beneath(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _require_runtime_contract(
    actual: Mapping[str, Any],
    reward_package_root: Path,
) -> None:
    for name, expected in EXPECTED_RUNTIME.items():
        if actual.get(name) != expected:
            raise RuntimeError(f"train-image {name} {actual.get(name)!r} does not match required {expected!r}")
    if actual.get("python_prefix") != actual.get("python_base_prefix"):
        raise RuntimeError("qualification actor must use the train-image system Python")
    if actual.get("cuda_available") is not True or actual.get("cuda_device_count") != GPU_COUNT:
        raise RuntimeError("qualification actor requires exactly 8 visible CUDA GPUs")
    cuda_device_names = actual.get("cuda_device_names")
    if (
        not isinstance(cuda_device_names, list)
        or len(cuda_device_names) != GPU_COUNT
        or any(not isinstance(device_name, str) or "H100" not in device_name for device_name in cuda_device_names)
    ):
        raise RuntimeError("qualification actor requires exactly 8 physical H100 GPUs")

    module_paths = actual.get("module_paths")
    if not isinstance(module_paths, Mapping):
        raise RuntimeError("qualification actor runtime has no module path inventory")
    for name in ("torch", "transformers", "av", "torchvision"):
        module_path = module_paths.get(name)
        if not isinstance(module_path, str) or not _is_beneath(Path(module_path), SYSTEM_SITE_PACKAGES):
            raise RuntimeError(f"protected module {name} must resolve beneath {SYSTEM_SITE_PACKAGES}")
    wm_reward_model_path = module_paths.get("wm_reward_model")
    if not isinstance(wm_reward_model_path, str) or not _is_beneath(Path(wm_reward_model_path), reward_package_root):
        raise RuntimeError("wm_reward_model must resolve beneath the actor's materialized reward package root")


def _validate_actor_runtime(reward_package_root: Path) -> dict[str, Any]:
    actual = _collect_actor_runtime()
    _require_runtime_contract(actual, reward_package_root)
    return actual


def _cuda_bf16_smoke(torch_module: Any) -> None:
    matrix = torch_module.full(
        (16, 16),
        1.0,
        device="cuda",
        dtype=torch_module.bfloat16,
    )
    result = matrix @ matrix
    finite = bool(torch_module.isfinite(result).all().item())
    torch_module.cuda.synchronize()
    if not finite:
        raise RuntimeError("train-image BF16 CUDA matmul produced non-finite values")


def _run_cuda_bf16_smoke() -> None:
    import torch

    _cuda_bf16_smoke(torch)


def _import_ray() -> Any:
    import ray

    return ray


def _import_node_affinity_strategy() -> Any:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    return NodeAffinitySchedulingStrategy


def _require_actor_identity(ray_module: Any, expected_node_id: str) -> dict[str, Any]:
    actual_node_id = str(ray_module.get_runtime_context().get_node_id())
    if actual_node_id != expected_node_id:
        raise RuntimeError(f"qualification actor node identity mismatch: {actual_node_id!r} != {expected_node_id!r}")
    gpu_ids = list(ray_module.get_gpu_ids())
    if len(gpu_ids) != GPU_COUNT or len({str(gpu_id) for gpu_id in gpu_ids}) != GPU_COUNT:
        raise RuntimeError("qualification actor must own all 8 unique Ray GPU resources")
    return {"node_id": actual_node_id, "gpu_ids": gpu_ids}


def _qualification_argv(
    *,
    output_dir: str,
    s3_output_uri: str,
    num_workers: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "wm_reward_model.qualify_train_image_runtime",
        "--output-dir",
        output_dir,
        "--s3-output-uri",
        s3_output_uri,
        "--nproc-per-node",
        str(GPU_COUNT),
        "--num-workers",
        str(num_workers),
    ]


def build_parent_death_command(
    command: Sequence[str],
    *,
    python_executable: str,
) -> list[str]:
    """Wrap exact argv with a Linux parent-death signal before exec."""

    if not command or not python_executable:
        raise ValueError("parent-death command and Python executable must be non-empty")
    return [python_executable, "-c", _PARENT_DEATH_TRAMPOLINE, *command]


def _terminate_process_group(
    process: subprocess.Popen[Any],
    *,
    timeout_seconds: float = PROCESS_STOP_TIMEOUT_SECONDS,
) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"qualification process group {process.pid} did not stop after SIGKILL") from error


class _QualificationActor:
    def __init__(self) -> None:
        self._process: subprocess.Popen[Any] | None = None
        self._process_lock = threading.Lock()

    def run(
        self,
        expected_node_id: str,
        expected_reward_package_id: str,
        output_dir: str,
        s3_output_uri: str,
        num_workers: int,
    ) -> dict[str, Any]:
        ray_module = _import_ray()
        identity = _require_actor_identity(ray_module, expected_node_id)
        reward_package_root = _materialized_reward_package_root()
        _require_materialized_reward_identity(
            reward_package_root,
            expected_package_id=expected_reward_package_id,
        )
        runtime = _validate_actor_runtime(reward_package_root)
        _run_cuda_bf16_smoke()

        argv = _qualification_argv(
            output_dir=output_dir,
            s3_output_uri=s3_output_uri,
            num_workers=num_workers,
        )
        with self._process_lock:
            if self._process is not None:
                raise RuntimeError("qualification actor already owns a subprocess")
            process = subprocess.Popen(
                build_parent_death_command(
                    argv,
                    python_executable=sys.executable,
                ),
                cwd=str(reward_package_root),
                start_new_session=True,
            )
            self._process = process

        try:
            returncode = process.wait()
        except BaseException:
            _terminate_process_group(process)
            raise
        finally:
            with self._process_lock:
                if self._process is process:
                    self._process = None
        if returncode != 0:
            raise subprocess.CalledProcessError(
                returncode,
                [sys.executable, "-m", "wm_reward_model.qualify_train_image_runtime"],
            )
        return {
            **identity,
            "cuda_device_names": list(runtime["cuda_device_names"]),
            "returncode": returncode,
        }

    def stop(self) -> bool:
        with self._process_lock:
            process = self._process
        if process is None:
            return False
        _terminate_process_group(process)
        return True


def _require_actor_result(
    result: object,
    *,
    expected_node_id: str,
) -> dict[str, Any]:
    if not isinstance(result, Mapping):
        raise RuntimeError("qualification actor returned an invalid result")
    if result.get("node_id") != expected_node_id:
        raise RuntimeError("qualification actor result has the wrong node identity")
    gpu_ids = result.get("gpu_ids")
    if not isinstance(gpu_ids, list) or len(gpu_ids) != GPU_COUNT:
        raise RuntimeError("qualification actor result does not own all 8 GPUs")
    cuda_device_names = result.get("cuda_device_names")
    if (
        not isinstance(cuda_device_names, list)
        or len(cuda_device_names) != GPU_COUNT
        or any(not isinstance(device_name, str) or "H100" not in device_name for device_name in cuda_device_names)
    ):
        raise RuntimeError("qualification actor result does not see 8 physical H100 GPUs")
    if result.get("returncode") != 0:
        raise RuntimeError("qualification actor did not report successful completion")
    return dict(result)


def _stop_and_kill_actor(ray_module: Any, actor: Any) -> None:
    stop_error: BaseException | None = None
    try:
        ray_module.get(
            actor.stop.remote(),
            timeout=ACTOR_STOP_TIMEOUT_SECONDS,
        )
    except BaseException as error:
        stop_error = error
    try:
        ray_module.kill(actor, no_restart=True)
    except BaseException as error:
        if stop_error is None:
            stop_error = error
    if stop_error is not None:
        raise RuntimeError("failed to stop and kill qualification actor") from stop_error


@contextmanager
def _termination_signal_guard() -> Any:
    previous_handlers: dict[int, Any] = {}
    received_signal = False

    def terminate(signum: int, frame: object) -> None:
        nonlocal received_signal
        del frame
        if received_signal:
            return
        received_signal = True
        raise SystemExit(128 + signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, terminate)
    try:
        yield
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _run_driver(request: QualificationRequest) -> dict[str, Any]:
    ray_module = _import_ray()
    affinity_class = _import_node_affinity_strategy()
    with _termination_signal_guard():
        actor = None
        ray_initialized = False
        cleanup_error: BaseException | None = None
        try:
            ray_module.init(address="auto")
            ray_initialized = True
            reward_package_root = _materialized_reward_package_root()
            reward_package_identity = _materialized_reward_identity(reward_package_root)
            selected = _select_node(
                ray_module.nodes(),
                requested_node_id=request.node_id,
                num_cpus=DEFAULT_NUM_CPUS,
            )
            node_id = str(selected["NodeID"])
            scheduling_strategy = affinity_class(node_id=node_id, soft=False)
            actor_class = ray_module.remote(_QualificationActor)
            actor = actor_class.options(
                num_gpus=GPU_COUNT,
                num_cpus=DEFAULT_NUM_CPUS,
                runtime_env={"py_executable": SYSTEM_PYTHON_EXECUTABLE},
                scheduling_strategy=scheduling_strategy,
                max_restarts=0,
                max_task_retries=0,
                max_concurrency=2,
            ).remote()
            result = ray_module.get(
                actor.run.remote(
                    node_id,
                    reward_package_identity.package_id,
                    str(request.output_dir),
                    request.s3_output_uri,
                    request.num_workers,
                )
            )
            return _require_actor_result(result, expected_node_id=node_id)
        finally:
            active_exception = sys.exc_info()[0] is not None
            if actor is not None:
                try:
                    _stop_and_kill_actor(ray_module, actor)
                except BaseException as error:
                    cleanup_error = error
            if ray_initialized:
                try:
                    ray_module.shutdown()
                except BaseException as error:
                    if cleanup_error is None:
                        cleanup_error = error
            if cleanup_error is not None and not active_exception:
                raise cleanup_error


def main(argv: Sequence[str] | None = None) -> None:
    request = _validate_request(parse_args(argv))
    _run_driver(request)


if __name__ == "__main__":
    main()
