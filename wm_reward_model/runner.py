"""Create an attempt-local Python environment before running an RM job."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


TARGET_MODULES = (
    "wm_reward_model.evaluate",
    "wm_reward_model.train_val",
    "wm_reward_model.promote_topk",
)


def parse_args() -> tuple[Path, str, list[str]]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-env-dir", required=True)
    parser.add_argument("--target-module", choices=TARGET_MODULES, required=True)
    parser.add_argument("target_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    target_args = list(args.target_args)
    if target_args and target_args[0] == "--":
        target_args.pop(0)
    if not target_args:
        parser.error("target arguments are required after --")
    return Path(args.runtime_env_dir).resolve(), str(args.target_module), target_args


def main() -> None:
    runtime_env_dir, target_module, target_args = parse_args()
    if Path("/tmp") not in runtime_env_dir.parents:
        raise ValueError("runtime-env-dir must be attempt-local under /tmp")
    if runtime_env_dir.exists():
        raise FileExistsError(runtime_env_dir)
    runtime_env_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "venv",
            "--without-pip",
            "--system-site-packages",
            str(runtime_env_dir),
        ],
        check=True,
    )
    python = runtime_env_dir / "bin" / "python"
    if not python.is_file():
        raise RuntimeError(f"venv did not create {python}")
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "WM_RM_ATTEMPT_RUNTIME": str(runtime_env_dir),
        }
    )
    os.execve(
        python,
        [str(python), "-m", target_module, *target_args],
        environment,
    )


if __name__ == "__main__":
    main()
