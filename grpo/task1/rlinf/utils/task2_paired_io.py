"""Durable evaluation-only snapshots and paired Task2 result records."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish a complete JSON document atomically, refusing replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("x") as stream:
            json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_snapshot(marker: str | Path, *, verify_weights: bool = True) -> dict:
    from dreamrl_cosmos3.task2_wm_comparison.contracts import ARMS, EVAL_STEPS

    path = Path(marker)
    value = json.loads(path.read_text())
    if (
        value.get("format") != "task2_paired_eval_snapshot_v1"
        or value.get("status") != "complete"
        or value.get("arm") not in ARMS
        or type(value.get("step")) is not int
        or value["step"] not in EVAL_STEPS
        or value.get("resumable") is not False
    ):
        raise ValueError("Invalid Task2 evaluation snapshot identity")
    weights = Path(value["weights_path"])
    if (
        weights.is_symlink()
        or weights.stat().st_size != value["size_bytes"]
        or (verify_weights and file_sha256(weights) != value["weights_sha256"])
    ):
        raise ValueError("Task2 evaluation weights are incomplete or corrupt")
    return value


def publish_snapshot(
    weights: Path,
    *,
    arm: str,
    step: int,
    run_id: str,
    source: dict,
    output_uri: str,
    frozen_runtime: dict,
) -> dict:
    """Upload immutable weights, read them back, then publish completion last."""
    import torch
    from rlinf.utils.checkpoint_storage import (
        _copy_local_file_to_s3_exclusive,
        write_s3_json_exclusive,
    )
    from rlinf.utils.embodied_on_policy import fingerprint_named_state

    import time
    from rlinf.utils.retained_operations import measured, record_phase
    timing_root = weights.parents[4]
    with measured(timing_root, "snapshot_local_file_hash", step):
        digest = file_sha256(weights)
    fingerprint_started = time.monotonic()
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Snapshot must contain the complete actor state")
    tensor_fingerprint = fingerprint_named_state(
        state, sorted(state), hash_full_tensor=True
    )
    key_count = len(state)
    del state
    record_phase(timing_root, "snapshot_tensor_fingerprint", step, time.monotonic() - fingerprint_started)
    uri = output_uri.rstrip("/") + "/full_weights.pt"
    uploaded = _copy_local_file_to_s3_exclusive(
        weights, uri, timing_callback=lambda phase, seconds: record_phase(timing_root, phase, step, seconds)
    )
    remote_sha, remote_size = uploaded["sha256"], uploaded["size_bytes"]
    if remote_sha != digest or remote_size != weights.stat().st_size:
        raise RuntimeError("Task2 eval snapshot remote readback differs")
    payload = {
        "format": "task2_paired_eval_snapshot_v1",
        "status": "complete",
        "arm": arm,
        "step": step,
        "run_id": run_id,
        "resumable": False,
        "weights_path": str(weights),
        "weights_uri": uri,
        "weights_sha256": digest,
        "size_bytes": remote_size,
        "key_count": key_count,
        "tensor_fingerprint": tensor_fingerprint,
        "source": source,
        "frozen_runtime": frozen_runtime,
    }
    with measured(timing_root, "snapshot_completion_commit", step):
        write_s3_json_exclusive(output_uri.rstrip("/") + "/COMPLETE.json", payload)
        write_json(weights.parents[2] / "COMPLETE.json", payload)
    return payload


def load_snapshot(model: Any, marker: str, *, expected_step: int) -> None:
    import torch

    value = validate_snapshot(marker)
    if value["step"] != expected_step:
        raise ValueError("Evaluation step differs from immutable snapshot")
    state = torch.load(
        value["weights_path"], map_location="cpu", mmap=True, weights_only=True
    )
    if set(state) != set(model.state_dict()) or len(state) != value["key_count"]:
        raise ValueError("Evaluation snapshot model keys differ")
    model.load_state_dict(state, strict=True)


def publish_eval_result(output: Path, marker: str, records: list[dict]) -> dict:
    """Bind exact50 action/outcome rows to the exported policy identity."""
    snapshot = validate_snapshot(marker)
    rows = sorted(records, key=lambda row: row["reset_state_id"])
    if [row["reset_state_id"] for row in rows] != list(range(50)) or any(
        row["task_id"] != 1 for row in rows
    ):
        raise ValueError("Task2 result requires exactly initial states 0..49")
    import numpy as np

    for row in rows:
        actions = np.asarray(row["actions_simulator7"], dtype=np.float32)
        if (
            actions.shape != (row["action_steps_hashed"], 7)
            or not np.isfinite(actions).all()
            or hashlib.sha256(actions.tobytes()).hexdigest()
            != row["actions_simulator7_executed_sha256"]
        ):
            raise ValueError("Task2 executed action evidence differs")
    payload = {
        "status": "complete",
        "arm": snapshot["arm"],
        "step": snapshot["step"],
        "snapshot": snapshot,
        "records": rows,
        "episode_count": 50,
        "success_count": sum(row["success"] for row in rows),
    }
    payload["success_rate"] = payload["success_count"] / 50
    write_json(output / "RESULT.json", payload)
    return payload


def seal_training_launch(cfg: Any) -> None:
    """Bind the validated launch configuration and sealed source before updates."""
    from omegaconf import OmegaConf
    from rlinf.utils.checkpoint_storage import publish_s3_code_provenance

    root = Path(os.environ["TASK2_CAMPAIGN_ROOT"])
    campaign = json.loads((root / "CAMPAIGN.json").read_text())
    source = Path(campaign["source"])
    arm = str(cfg.runner.task2_paired.arm)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    canonical = (
        json.dumps(resolved, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode()
    config_source = Path(os.environ["DREAMRL_ACTUAL_CONFIG"]) if os.environ.get("DREAMRL_ACTUAL_CONFIG") else source / "rlinf/examples/embodiment/config" / f"task2_{arm}.yaml"
    receipt = {
        "resolved_config_sha256": hashlib.sha256(canonical).hexdigest(),
        "source_config_sha256": file_sha256(config_source),
        "source_seals": campaign["source_seals"],
        "arm": arm,
    }
    receipt["config_seal_sha256"] = hashlib.sha256(
        json.dumps(receipt, sort_keys=True).encode()
    ).hexdigest()
    for key in ("resolved_config_sha256", "source_config_sha256", "config_seal_sha256"):
        os.environ["TASK2_FD10000_" + key.upper()] = receipt[key]
    write_json(Path(str(cfg.runner.logger.log_path)) / "CONFIG_SEAL.json", receipt)
    provenance = publish_s3_code_provenance(
        os.environ["COSMOS3_CODE_PROVENANCE_ROOT"],
        code_bundle_path=root / "source.zip",
        launch_contract=campaign,
        resolved_config=resolved,
        source_repositories=campaign["source_seals"],
        submission_id=os.environ["TASK2_RAY_SUBMISSION_ID"],
        workflow_id=os.environ["TASK2_WORKFLOW_ID"],
        inputs={
            "config_provenance": receipt,
            "world_model": campaign["arms"][arm]["checkpoint"],
        },
    )
    write_json(Path(str(cfg.runner.logger.log_path)) / "CODE_PROVENANCE.json", provenance)
