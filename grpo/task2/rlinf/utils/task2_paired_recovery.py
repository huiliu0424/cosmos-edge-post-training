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


def read_initial_sync_receipt(
    path: str, digest: str, *, actor_ranks: int, rollout_ranks: int, profile: str
) -> dict:
    """Verify the original step-zero sync receipt before restoring a resume gate."""
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise RuntimeError("Initial sync receipt SHA256 differs")
    value = json.loads(payload)
    fingerprint = value.get("fingerprint", {})
    if (
        value.get("accepted") is not True
        or value.get("step") != 0
        or value.get("actor_ranks") != actor_ranks
        or value.get("rollout_ranks") != rollout_ranks
        or fingerprint.get("policy_version") != 0
        or fingerprint.get("fingerprint_profile") != profile
    ):
        raise RuntimeError("Initial sync receipt identity differs")
    manifest = fingerprint.get("manifest")
    if not isinstance(manifest, list) or not manifest:
        raise RuntimeError("Initial sync receipt manifest is missing")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != fingerprint.get("manifest_sha256"):
        raise RuntimeError("Initial sync receipt manifest SHA256 differs")
    state_hash = fingerprint.get("state_sha256")
    if not isinstance(state_hash, str) or len(state_hash) != 64:
        raise RuntimeError("Initial sync receipt state fingerprint is invalid")
    try:
        bytes.fromhex(state_hash)
    except ValueError as error:
        raise RuntimeError("Initial sync receipt state fingerprint is invalid") from error
    return value
