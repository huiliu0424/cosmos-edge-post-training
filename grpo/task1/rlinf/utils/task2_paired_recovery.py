"""Admit an exact full-state checkpoint after quota reclamation."""

import hashlib
import json
from pathlib import Path


def state_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_resume_admission(path: str, digest: str, run_id: str) -> dict:
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise RuntimeError("Full-state resume admission SHA256 differs")
    value = json.loads(payload)
    if (
        value.get("kind") != "cosmos_rl_full_dcp_resume_admission"
        or value.get("status") != "admitted_for_quota_resume_only"
        or value.get("target_run_id") != run_id
        or type(value.get("global_step")) is not int
        or not 0 <= value["global_step"] <= int(value.get("maximum_rounds", 100))
        or value.get("dcp_shards") != 8
        or value.get("checkpoint_uri") != (
            "s3://GearHome/release/INPUT_REQUIRED" + value.get("source_run_id", "")
            + f"/checkpoints/iter_{value['global_step']:08d}"
        )
    ):
        raise RuntimeError("Full-state resume admission identity differs")
    return value


def verify_resume_state(admission: dict, live_ranks: list, live_queue: dict) -> None:
    if len(live_ranks) != 8 or state_digest(live_ranks) != admission["rank_state_sha256"]:
        raise RuntimeError("Resumed model/optimizer/scheduler/rank RNG differs from saved state")
    if state_digest(live_queue) != admission["queue_state_sha256"]:
        raise RuntimeError("Resumed initial-state queue differs from saved state")
