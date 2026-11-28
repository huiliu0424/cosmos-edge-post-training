# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

COSMOS3_LIBERO_SPATIAL_TASK4_PROTOCOL = "cosmos3-libero-spatial-task4-v2"
COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-task4-parallel8-osmesa-v1"
)
COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE4_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-task4-native4-parallel32-osmesa-v1"
)
COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE20_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-task4-native20-parallel32-osmesa-v1"
)
COSMOS3_LIBERO_SPATIAL_TASK4_TRAIN_ALIGNED4_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-task4-train-aligned4-parallel32-osmesa-v1"
)
_COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL32_PROTOCOLS = {
    COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE4_PARALLEL_PROTOCOL,
    COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE20_PARALLEL_PROTOCOL,
    COSMOS3_LIBERO_SPATIAL_TASK4_TRAIN_ALIGNED4_PARALLEL_PROTOCOL,
}
COSMOS3_LIBERO_SPATIAL_EXACT500_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-exact500-parallel8-osmesa-v1"
)
COSMOS3_LIBERO_SPATIAL_EXACT500_TRAIN_ALIGNED4_PARALLEL_PROTOCOL = (
    "cosmos3-libero-spatial-exact500-train-aligned4-parallel32-osmesa-v1"
)
_COSMOS3_LIBERO_SPATIAL_EXACT500_PROTOCOLS = {
    COSMOS3_LIBERO_SPATIAL_EXACT500_PARALLEL_PROTOCOL,
    COSMOS3_LIBERO_SPATIAL_EXACT500_TRAIN_ALIGNED4_PARALLEL_PROTOCOL,
}
COSMOS3_LIBERO_SPATIAL_TASK4_NAME = (
    "libero_sim/"
    "pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_"
    "and_place_it_on_the_plate"
)
COSMOS3_LIBERO_SPATIAL_SCREEN_PROTOCOL = "cosmos3-libero-spatial-screen5-v1"
COSMOS3_LIBERO_SPATIAL_SCREEN_INIT_STATE_IDS = tuple(range(5))
COSMOS3_LIBERO_SPATIAL_TASKS = (
    "libero_sim/pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_plate",
    COSMOS3_LIBERO_SPATIAL_TASK4_NAME,
    "libero_sim/pick_up_the_black_bowl_on_the_ramekin_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_plate",
    "libero_sim/pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_on_the_plate",
)
COSMOS3_LIBERO_SPATIAL_SCREEN_RESET_STATE_IDS = tuple(
    task_id * 50 + state_id
    for task_id in range(10)
    for state_id in COSMOS3_LIBERO_SPATIAL_SCREEN_INIT_STATE_IDS
)
COSMOS3_AMLFS01_ROOT = Path("/mnt/amlfs-01")
COSMOS3_LOCAL_CHECKPOINT_STORAGE = "amlfs01-temporary-user-override"
COSMOS3_LOCAL_MODEL_KEY_COUNT = 809
COSMOS3_LIVE_EVAL_SYNC_SOURCE = "live_actor_rollout_sync"
COSMOS3_SYNC_FINGERPRINT_PROFILE = "cosmos3-sync-state-v2"
COSMOS3_LEGACY_SYNC_FINGERPRINT_PROFILE = "cosmos3-sync-state-v1"


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def _task4_evaluator_count(protocol: str) -> int:
    if protocol in _COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL32_PROTOCOLS:
        return 32
    if protocol == COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL:
        return 8
    return 1


def _exact500_evaluator_count(protocol: str) -> int:
    if protocol == COSMOS3_LIBERO_SPATIAL_EXACT500_TRAIN_ALIGNED4_PARALLEL_PROTOCOL:
        return 32
    if protocol == COSMOS3_LIBERO_SPATIAL_EXACT500_PARALLEL_PROTOCOL:
        return 8
    raise ValueError("unsupported Cosmos3 Spatial exact-500 result protocol")


def _write_exclusive_json(path: Path, value: object) -> None:
    payload = _canonical_json(value)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(64 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _physical_amlfs01_path(value: str | Path, description: str) -> Path:
    path = Path(value).absolute()
    root = COSMOS3_AMLFS01_ROOT.resolve(strict=True)
    resolved = path.resolve(strict=True)
    if (
        path != resolved
        or path == root
        or root not in path.parents
        or path.is_symlink()
    ):
        raise ValueError(f"{description} must be a physical AMLFS-01 path")
    return path


def _physical_regular_file(path: Path, description: str) -> Path:
    if not path.is_file() or path.is_symlink() or path.resolve(strict=True) != path:
        raise ValueError(f"{description} must be a physical regular file")
    return path


def validate_local_cosmos3_checkpoint(
    checkpoint_root: str | Path,
    *,
    expected_global_step: int,
    expected_dcp_shards: int = 8,
    expected_key_count: int = COSMOS3_LOCAL_MODEL_KEY_COUNT,
    expected_weights_sha256: str | None = None,
    expected_weights_size_bytes: int | None = None,
    verify_weights_sha256: bool = True,
) -> dict[str, Any]:
    """Validate one complete temporary AMLFS-01 Cosmos3 training checkpoint."""

    if type(expected_global_step) is not int or expected_global_step <= 0:
        raise ValueError("local Cosmos3 checkpoint step must be positive")
    if type(expected_dcp_shards) is not int or expected_dcp_shards <= 0:
        raise ValueError("local Cosmos3 DCP shard count must be positive")
    if type(expected_key_count) is not int or expected_key_count <= 0:
        raise ValueError("local Cosmos3 model key count must be positive")
    if expected_weights_sha256 is not None and (
        not isinstance(expected_weights_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_weights_sha256) is None
    ):
        raise ValueError("local Cosmos3 eval-weights SHA-256 is invalid")
    if expected_weights_size_bytes is not None and (
        type(expected_weights_size_bytes) is not int or expected_weights_size_bytes <= 0
    ):
        raise ValueError("local Cosmos3 eval-weights size is invalid")

    root = _physical_amlfs01_path(checkpoint_root, "Cosmos3 checkpoint root")
    if not root.is_dir() or root.name != f"global_step_{expected_global_step}":
        raise ValueError("local Cosmos3 checkpoint root does not match its step")

    complete_path = root / "SAVE_COMPLETE"
    _physical_regular_file(complete_path, "local Cosmos3 checkpoint completion marker")
    complete = _read_canonical_json(
        complete_path, "local Cosmos3 checkpoint completion marker"
    )
    if complete != {"schema_version": 1, "step": expected_global_step}:
        raise ValueError("local Cosmos3 checkpoint completion identity mismatch")

    queue_path = root / "init_state_dataset_queue.json"
    _physical_regular_file(queue_path, "local Cosmos3 checkpoint queue sidecar")
    try:
        queue = json.loads(queue_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("local Cosmos3 checkpoint queue sidecar is invalid") from error
    if (
        not isinstance(queue, dict)
        or set(queue) != {"global_step", "queue"}
        or queue["global_step"] != expected_global_step
        or not isinstance(queue["queue"], dict)
    ):
        raise ValueError("local Cosmos3 checkpoint queue identity mismatch")

    dcp_root = root / "actor" / "dcp_checkpoint"
    metadata_path = dcp_root / ".metadata"
    _physical_regular_file(metadata_path, "local Cosmos3 checkpoint DCP metadata")
    shard_paths = sorted(dcp_root.glob("*.distcp"))
    if len(shard_paths) != expected_dcp_shards or any(
        path.is_symlink() or not path.is_file() or path.resolve(strict=True) != path
        for path in shard_paths
    ):
        raise ValueError("local Cosmos3 checkpoint DCP shard inventory mismatch")

    weights_path = root / "actor" / "model_state_dict" / "full_weights.pt"
    _physical_regular_file(weights_path, "local Cosmos3 eval weights")
    weights_size = weights_path.stat().st_size
    if (
        expected_weights_size_bytes is not None
        and weights_size != expected_weights_size_bytes
    ):
        raise ValueError("local Cosmos3 eval-weights size mismatch")
    weights_sha256 = expected_weights_sha256
    if verify_weights_sha256 or weights_sha256 is None:
        observed_sha256 = _sha256_file(weights_path)
        if weights_sha256 is not None and observed_sha256 != weights_sha256:
            raise ValueError("local Cosmos3 eval-weights SHA-256 mismatch")
        weights_sha256 = observed_sha256
    assert weights_sha256 is not None

    return {
        "checkpoint_root": str(root),
        "complete_path": str(complete_path),
        "dcp_shards": expected_dcp_shards,
        "eval_weights_path": str(weights_path),
        "global_step": expected_global_step,
        "key_count": expected_key_count,
        "sha256": weights_sha256,
        "size_bytes": weights_size,
        "storage": COSMOS3_LOCAL_CHECKPOINT_STORAGE,
    }


def validate_local_cosmos3_eval_weights(
    eval_weights_path: str | Path,
    *,
    expected_global_step: int,
    expected_key_count: int = COSMOS3_LOCAL_MODEL_KEY_COUNT,
    expected_sha256: str | None = None,
    expected_size_bytes: int | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Validate the full-weights export inside a local Cosmos3 checkpoint."""

    path = _physical_amlfs01_path(eval_weights_path, "Cosmos3 eval weights")
    expected_suffix = Path("actor/model_state_dict/full_weights.pt")
    if Path(*path.parts[-4:]) != Path(
        f"global_step_{expected_global_step}", expected_suffix
    ):
        raise ValueError("local Cosmos3 eval-weights path does not match its step")
    receipt = validate_local_cosmos3_checkpoint(
        path.parents[2],
        expected_global_step=expected_global_step,
        expected_key_count=expected_key_count,
        expected_weights_sha256=expected_sha256,
        expected_weights_size_bytes=expected_size_bytes,
        verify_weights_sha256=verify_sha256,
    )
    if receipt["eval_weights_path"] != str(path):
        raise ValueError("local Cosmos3 eval-weights path identity mismatch")
    return receipt


def _valid_eval_weights_receipt(
    eval_weights: Mapping[str, Any], global_step: int
) -> bool:
    if eval_weights.get("global_step") != global_step:
        return False
    if str(eval_weights.get("eval_weights_uri", "")).startswith("s3://"):
        return len(str(eval_weights.get("manifest_sha256", ""))) == 64 and str(
            eval_weights.get("complete_uri", "")
        ).startswith("s3://")
    local_fields = {
        "checkpoint_root",
        "complete_path",
        "dcp_shards",
        "eval_weights_path",
        "global_step",
        "key_count",
        "sha256",
        "size_bytes",
        "storage",
    }
    return (
        set(eval_weights) == local_fields
        and eval_weights.get("storage") == COSMOS3_LOCAL_CHECKPOINT_STORAGE
        and str(eval_weights.get("eval_weights_path", "")).startswith("/mnt/amlfs-01/")
        and str(eval_weights.get("checkpoint_root", "")).endswith(
            f"/global_step_{global_step}"
        )
        and eval_weights.get("eval_weights_path")
        == f"{eval_weights.get('checkpoint_root')}/actor/model_state_dict/full_weights.pt"
        and eval_weights.get("key_count") == COSMOS3_LOCAL_MODEL_KEY_COUNT
        and eval_weights.get("dcp_shards") == 8
        and eval_weights.get("complete_path")
        == f"{eval_weights.get('checkpoint_root')}/SAVE_COMPLETE"
        and type(eval_weights.get("size_bytes")) is int
        and eval_weights["size_bytes"] > 0
        and re.fullmatch(r"[0-9a-f]{64}", str(eval_weights.get("sha256", "")))
        is not None
    )


def _valid_cosmos3_sync_fingerprint(
    fingerprint: Mapping[str, Any], global_step: int
) -> bool:
    fields = {
        "fingerprint_profile",
        "manifest",
        "manifest_sha256",
        "policy_version",
        "state_sha256",
    }
    if (
        set(fingerprint) != fields
        or fingerprint.get("fingerprint_profile")
        not in {
            COSMOS3_SYNC_FINGERPRINT_PROFILE,
            COSMOS3_LEGACY_SYNC_FINGERPRINT_PROFILE,
        }
        or fingerprint.get("policy_version") != global_step
        or re.fullmatch(r"[0-9a-f]{64}", str(fingerprint.get("state_sha256", "")))
        is None
    ):
        return False
    manifest = fingerprint.get("manifest")
    if not isinstance(manifest, list) or len(manifest) != 5:
        return False
    profile = fingerprint["fingerprint_profile"]
    record_fields = (
        {"coverage", "dtype", "name", "numel", "shape"}
        if profile == COSMOS3_SYNC_FINGERPRINT_PROFILE
        else {"dtype", "indices", "name", "shape"}
    )
    for record in manifest:
        if (
            not isinstance(record, dict)
            or set(record) != record_fields
            or not isinstance(record.get("name"), str)
            or not record["name"]
            or not isinstance(record.get("dtype"), str)
            or not record["dtype"].startswith("torch.")
            or not isinstance(record.get("shape"), list)
            or any(type(value) is not int or value < 0 for value in record["shape"])
        ):
            return False
        if profile == COSMOS3_SYNC_FINGERPRINT_PROFILE:
            if (
                record.get("coverage") != "full"
                or type(record.get("numel")) is not int
                or record["numel"] <= 0
            ):
                return False
        elif (
            not isinstance(record.get("indices"), list)
            or not record["indices"]
            or any(type(value) is not int or value < 0 for value in record["indices"])
        ):
            return False
    manifest_bytes = json.dumps(
        manifest, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(manifest_bytes).hexdigest() == fingerprint.get(
        "manifest_sha256"
    )


def cosmos3_live_eval_sync_receipt_path(
    artifact_root: str | Path, global_step: int
) -> Path:
    if type(global_step) is not int or global_step <= 0:
        raise ValueError("Cosmos3 live-eval sync step must be positive")
    return Path(artifact_root).absolute() / (
        f"live_eval_sync_step_{global_step:08d}.json"
    )


def _valid_live_eval_sync_receipt(receipt: Mapping[str, Any], global_step: int) -> bool:
    fields = {
        "actor_ranks",
        "fingerprint",
        "global_step",
        "receipt_path",
        "receipt_sha256",
        "rollout_ranks",
        "source",
    }
    path = Path(str(receipt.get("receipt_path", ""))).absolute()
    amlfs_root = COSMOS3_AMLFS01_ROOT.absolute()
    return (
        set(receipt) == fields
        and receipt.get("source") == COSMOS3_LIVE_EVAL_SYNC_SOURCE
        and receipt.get("global_step") == global_step
        and type(receipt.get("actor_ranks")) is int
        and receipt["actor_ranks"] > 0
        and type(receipt.get("rollout_ranks")) is int
        and receipt["rollout_ranks"] > 0
        and path.name == f"live_eval_sync_step_{global_step:08d}.json"
        and amlfs_root in path.parents
        and re.fullmatch(r"[0-9a-f]{64}", str(receipt.get("receipt_sha256", "")))
        is not None
        and isinstance(receipt.get("fingerprint"), Mapping)
        and _valid_cosmos3_sync_fingerprint(receipt["fingerprint"], global_step)
    )


def write_cosmos3_live_eval_sync_receipt(
    artifact_root: str | Path,
    *,
    global_step: int,
    actor_ranks: int,
    rollout_ranks: int,
    fingerprint: Mapping[str, Any],
) -> dict[str, Any]:
    """Seal the actor-to-rollout synchronization used by one live evaluation."""

    if type(actor_ranks) is not int or actor_ranks <= 0:
        raise ValueError("Cosmos3 live-eval actor rank count must be positive")
    if type(rollout_ranks) is not int or rollout_ranks <= 0:
        raise ValueError("Cosmos3 live-eval rollout rank count must be positive")
    if not _valid_cosmos3_sync_fingerprint(fingerprint, global_step):
        raise ValueError("Cosmos3 live-eval sync fingerprint is invalid")
    root = Path(artifact_root).absolute()
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Cosmos3 live-eval artifact root must be physical")
    path = cosmos3_live_eval_sync_receipt_path(root, global_step)
    payload = {
        "actor_ranks": actor_ranks,
        "fingerprint": dict(fingerprint),
        "format": "cosmos3_live_eval_sync",
        "format_version": 1,
        "global_step": global_step,
        "rollout_ranks": rollout_ranks,
    }
    _write_exclusive_json(path, payload)
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return {
        "actor_ranks": actor_ranks,
        "fingerprint": dict(fingerprint),
        "global_step": global_step,
        "receipt_path": str(path),
        "receipt_sha256": _sha256_file(path),
        "rollout_ranks": rollout_ranks,
        "source": COSMOS3_LIVE_EVAL_SYNC_SOURCE,
    }


def validate_cosmos3_live_eval_sync_receipt(
    receipt_path: str | Path,
    *,
    expected_global_step: int,
    expected_actor_ranks: int,
    expected_rollout_ranks: int,
) -> dict[str, Any]:
    """Validate a physical AMLFS-01 live-evaluation synchronization receipt."""

    path = _physical_amlfs01_path(receipt_path, "Cosmos3 live-eval sync receipt")
    _physical_regular_file(path, "Cosmos3 live-eval sync receipt")
    expected_path = cosmos3_live_eval_sync_receipt_path(
        path.parent, expected_global_step
    )
    if path != expected_path:
        raise ValueError("Cosmos3 live-eval sync receipt path mismatch")
    payload = _read_canonical_json(path, "Cosmos3 live-eval sync receipt")
    fields = {
        "actor_ranks",
        "fingerprint",
        "format",
        "format_version",
        "global_step",
        "rollout_ranks",
    }
    if (
        set(payload) != fields
        or payload.get("format") != "cosmos3_live_eval_sync"
        or payload.get("format_version") != 1
        or payload.get("global_step") != expected_global_step
        or payload.get("actor_ranks") != expected_actor_ranks
        or payload.get("rollout_ranks") != expected_rollout_ranks
        or not isinstance(payload.get("fingerprint"), dict)
        or not _valid_cosmos3_sync_fingerprint(
            payload["fingerprint"], expected_global_step
        )
    ):
        raise ValueError("Cosmos3 live-eval sync receipt identity mismatch")
    receipt = {
        "actor_ranks": expected_actor_ranks,
        "fingerprint": payload["fingerprint"],
        "global_step": expected_global_step,
        "receipt_path": str(path),
        "receipt_sha256": _sha256_file(path),
        "rollout_ranks": expected_rollout_ranks,
        "source": COSMOS3_LIVE_EVAL_SYNC_SOURCE,
    }
    if not _valid_live_eval_sync_receipt(receipt, expected_global_step):
        raise ValueError("Cosmos3 live-eval sync receipt is invalid")
    return receipt


def write_cosmos3_task4_result_completion(
    result_root: str | Path,
    *,
    raw_result_hashes: Mapping[str, str],
    protocol: str,
    global_step: int,
    model_path: str,
    eval_weights: Mapping[str, Any] | None,
    code_provenance: Mapping[str, Any],
    submission_id: str,
    workflow_id: str,
    live_eval_sync: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind an exact-50 Task 4 result to its code and model identities."""

    if protocol not in {
        COSMOS3_LIBERO_SPATIAL_TASK4_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE20_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_TRAIN_ALIGNED4_PARALLEL_PROTOCOL,
    }:
        raise ValueError("unsupported Cosmos3 Task 4 result protocol")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("Cosmos3 result global step must be non-negative")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("Cosmos3 result model path is required")
    if not isinstance(submission_id, str) or not submission_id:
        raise ValueError("Cosmos3 result submission ID is required")
    if not isinstance(workflow_id, str) or not workflow_id:
        raise ValueError("Cosmos3 result workflow ID is required")

    provenance_fields = {
        "complete_uri",
        "manifest_sha256",
        "manifest_uri",
        "provenance_uri",
        "submission_id",
        "workflow_id",
    }
    if not provenance_fields.issubset(code_provenance):
        raise ValueError("Cosmos3 result code provenance receipt is incomplete")
    if (
        code_provenance["submission_id"] != submission_id
        or code_provenance["workflow_id"] != workflow_id
        or not str(code_provenance["provenance_uri"]).startswith("s3://")
        or len(str(code_provenance["manifest_sha256"])) != 64
    ):
        raise ValueError("Cosmos3 result code provenance identity mismatch")

    if eval_weights is not None and live_eval_sync is not None:
        raise ValueError(
            "Cosmos3 result cannot use checkpoint and live-sync identities together"
        )
    if global_step == 0:
        if eval_weights is not None or live_eval_sync is not None:
            raise ValueError("Cosmos3 step-0 result must use its base model identity")
    elif eval_weights is None and live_eval_sync is None:
        raise ValueError(
            "nonzero Cosmos3 result step requires checkpoint or live-sync identity"
        )
    elif eval_weights is not None and not _valid_eval_weights_receipt(
        eval_weights, global_step
    ):
        raise ValueError("Cosmos3 result eval-weights identity mismatch")
    elif live_eval_sync is not None and not _valid_live_eval_sync_receipt(
        live_eval_sync, global_step
    ):
        raise ValueError("Cosmos3 result live-sync identity mismatch")

    if set(raw_result_hashes) != {COSMOS3_LIBERO_SPATIAL_TASK4_NAME}:
        raise ValueError("Cosmos3 Task 4 result hash inventory mismatch")
    expected_hash = raw_result_hashes[COSMOS3_LIBERO_SPATIAL_TASK4_NAME]
    if len(expected_hash) != 64:
        raise ValueError("Cosmos3 Task 4 result hash is invalid")

    root = Path(result_root).absolute()
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")
    raw_path = root / COSMOS3_LIBERO_SPATIAL_TASK4_NAME / "raw_result.json"
    raw_payload = raw_path.read_bytes()
    if hashlib.sha256(raw_payload).hexdigest() != expected_hash:
        raise ValueError("Cosmos3 Task 4 raw result hash changed after publication")
    result = json.loads(raw_payload)
    if (
        result.get("libero_init_state_id") != list(range(50))
        or len(result.get("scores", ())) != 50
        or any(type(score) is not bool for score in result["scores"])
        or result.get("libero_env_crash") != [False] * 50
    ):
        raise ValueError("Cosmos3 Task 4 raw result is not exact-50")

    success_count = sum(result["scores"])
    topology = {
        "evaluators": _task4_evaluator_count(protocol),
        "n_vec_envs": 1,
        "spawn_workers_per_evaluator": 1,
    }
    manifest = {
        "code_provenance": dict(code_provenance),
        "evaluation": {
            "global_step": global_step,
            "init_state_ids": list(range(50)),
            "protocol": protocol,
            "task_id": 4,
            "task_name": COSMOS3_LIBERO_SPATIAL_TASK4_NAME,
            "topology": topology,
        },
        "format": "cosmos3_libero_task4_result",
        "format_version": 2,
        "model": {
            "base_model_path": model_path,
            "eval_weights": None if eval_weights is None else dict(eval_weights),
            "live_eval_sync": (
                None if live_eval_sync is None else dict(live_eval_sync)
            ),
        },
        "result": {
            "episode_count": 50,
            "files": [
                {
                    "path": raw_path.relative_to(root).as_posix(),
                    "sha256": expected_hash,
                    "size_bytes": len(raw_payload),
                }
            ],
            "success_count": success_count,
            "success_rate": success_count / 50,
        },
        "submission_id": submission_id,
        "workflow_id": workflow_id,
    }
    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    if manifest_path.exists() or complete_path.exists():
        raise FileExistsError("Cosmos3 result completion boundary already exists")
    _write_exclusive_json(manifest_path, manifest)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    _write_exclusive_json(
        complete_path,
        {
            "format": "cosmos3_libero_task4_result_complete",
            "format_version": 2,
            "global_step": global_step,
            "manifest_sha256": manifest_sha256,
            "status": "complete",
            "success_count": success_count,
        },
    )
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return manifest


def _read_canonical_json(path: Path, description: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"{description} must be a regular nonsymlink file")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{description} is not valid JSON") from error
    if not isinstance(value, dict) or raw != _canonical_json(value):
        raise ValueError(f"{description} must be a canonical JSON object")
    return value


def validate_cosmos3_task4_result_completion(
    result_root: str | Path,
    *,
    expected_protocol: str,
    expected_global_step: int,
    expected_model_path: str,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a sealed exact-50 Task 4 result and return its identity."""

    if expected_protocol not in {
        COSMOS3_LIBERO_SPATIAL_TASK4_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE20_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_TRAIN_ALIGNED4_PARALLEL_PROTOCOL,
    }:
        raise ValueError("unsupported expected Cosmos3 Task 4 protocol")
    if type(expected_global_step) is not int or expected_global_step < 0:
        raise ValueError("expected Cosmos3 result global step must be non-negative")
    if not isinstance(expected_model_path, str) or not expected_model_path:
        raise ValueError("expected Cosmos3 result model path is required")
    if expected_manifest_sha256 is not None and (
        not isinstance(expected_manifest_sha256, str)
        or len(expected_manifest_sha256) != 64
    ):
        raise ValueError("expected Cosmos3 result manifest SHA-256 is invalid")

    root = Path(result_root).absolute()
    resolved = root.resolve(strict=True)
    if root != resolved or root.is_symlink() or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")

    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    manifest = _read_canonical_json(manifest_path, "Cosmos3 result manifest")
    complete = _read_canonical_json(complete_path, "Cosmos3 result completion marker")
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if (
        expected_manifest_sha256 is not None
        and manifest_sha256 != expected_manifest_sha256
    ):
        raise ValueError("Cosmos3 result manifest SHA-256 mismatch")

    if set(manifest) != {
        "code_provenance",
        "evaluation",
        "format",
        "format_version",
        "model",
        "result",
        "submission_id",
        "workflow_id",
    }:
        raise ValueError("Cosmos3 result manifest schema mismatch")
    format_version = manifest.get("format_version")
    if (
        manifest["format"] != "cosmos3_libero_task4_result"
        or format_version not in {1, 2}
        or not isinstance(manifest["submission_id"], str)
        or not manifest["submission_id"]
        or not isinstance(manifest["workflow_id"], str)
        or not manifest["workflow_id"]
    ):
        raise ValueError("Cosmos3 result manifest metadata mismatch")

    expected_complete = {
        "format": "cosmos3_libero_task4_result_complete",
        "format_version": format_version,
        "global_step": expected_global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    if set(complete) != {*expected_complete, "success_count"} or any(
        complete.get(key) != value for key, value in expected_complete.items()
    ):
        raise ValueError("Cosmos3 result completion identity mismatch")

    evaluation = manifest["evaluation"]
    expected_topology = {
        "evaluators": _task4_evaluator_count(expected_protocol),
        "n_vec_envs": 1,
        "spawn_workers_per_evaluator": 1,
    }
    if not isinstance(evaluation, dict) or evaluation != {
        "global_step": expected_global_step,
        "init_state_ids": list(range(50)),
        "protocol": expected_protocol,
        "task_id": 4,
        "task_name": COSMOS3_LIBERO_SPATIAL_TASK4_NAME,
        "topology": expected_topology,
    }:
        raise ValueError("Cosmos3 result evaluation identity mismatch")

    model = manifest["model"]
    expected_model_fields = {"base_model_path", "eval_weights"}
    if format_version == 2:
        expected_model_fields.add("live_eval_sync")
    if (
        not isinstance(model, dict)
        or set(model) != expected_model_fields
        or model["base_model_path"] != expected_model_path
    ):
        raise ValueError("Cosmos3 result model identity mismatch")
    eval_weights = model["eval_weights"]
    live_eval_sync = model.get("live_eval_sync")
    if expected_global_step == 0:
        if eval_weights is not None or live_eval_sync is not None:
            raise ValueError("Cosmos3 step-0 result must use its base model identity")
    elif format_version == 1:
        if not isinstance(eval_weights, dict) or not _valid_eval_weights_receipt(
            eval_weights, expected_global_step
        ):
            raise ValueError("Cosmos3 result eval-weights identity mismatch")
    elif (eval_weights is None) == (live_eval_sync is None):
        raise ValueError("Cosmos3 result policy identity is ambiguous")
    elif eval_weights is not None:
        if not isinstance(eval_weights, dict) or not _valid_eval_weights_receipt(
            eval_weights, expected_global_step
        ):
            raise ValueError("Cosmos3 result eval-weights identity mismatch")
    else:
        if not isinstance(live_eval_sync, dict) or not _valid_live_eval_sync_receipt(
            live_eval_sync, expected_global_step
        ):
            raise ValueError("Cosmos3 result live-sync identity mismatch")
        observed_live_sync = validate_cosmos3_live_eval_sync_receipt(
            live_eval_sync["receipt_path"],
            expected_global_step=expected_global_step,
            expected_actor_ranks=live_eval_sync["actor_ranks"],
            expected_rollout_ranks=live_eval_sync["rollout_ranks"],
        )
        if observed_live_sync != live_eval_sync:
            raise ValueError("Cosmos3 result live-sync receipt changed")

    provenance = manifest["code_provenance"]
    provenance_fields = {
        "complete_uri",
        "manifest_sha256",
        "manifest_uri",
        "provenance_uri",
        "submission_id",
        "workflow_id",
    }
    if (
        not isinstance(provenance, dict)
        or not provenance_fields.issubset(provenance)
        or provenance.get("submission_id") != manifest["submission_id"]
        or provenance.get("workflow_id") != manifest["workflow_id"]
        or not str(provenance.get("provenance_uri", "")).startswith("s3://")
        or len(str(provenance.get("manifest_sha256", ""))) != 64
    ):
        raise ValueError("Cosmos3 result code-provenance identity mismatch")

    result = manifest["result"]
    expected_raw_path = (
        Path(COSMOS3_LIBERO_SPATIAL_TASK4_NAME) / "raw_result.json"
    ).as_posix()
    if (
        not isinstance(result, dict)
        or set(result) != {"episode_count", "files", "success_count", "success_rate"}
        or result.get("episode_count") != 50
        or not isinstance(result.get("files"), list)
        or len(result["files"]) != 1
    ):
        raise ValueError("Cosmos3 result summary schema mismatch")
    file_record = result["files"][0]
    if (
        not isinstance(file_record, dict)
        or set(file_record) != {"path", "sha256", "size_bytes"}
        or file_record.get("path") != expected_raw_path
        or len(str(file_record.get("sha256", ""))) != 64
        or type(file_record.get("size_bytes")) is not int
        or file_record["size_bytes"] <= 0
    ):
        raise ValueError("Cosmos3 raw-result file identity is invalid")
    raw_path = root / expected_raw_path
    if not raw_path.is_file() or raw_path.is_symlink():
        raise ValueError("Cosmos3 raw result must be a regular nonsymlink file")
    raw_payload = raw_path.read_bytes()
    if (
        len(raw_payload) != file_record["size_bytes"]
        or hashlib.sha256(raw_payload).hexdigest() != file_record["sha256"]
    ):
        raise ValueError("Cosmos3 raw-result file identity mismatch")
    try:
        raw_result = json.loads(raw_payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Cosmos3 raw result is not valid JSON") from error
    if (
        not isinstance(raw_result, dict)
        or raw_result.get("libero_init_state_id") != list(range(50))
        or len(raw_result.get("scores", ())) != 50
        or any(type(score) is not bool for score in raw_result["scores"])
        or raw_result.get("libero_env_crash") != [False] * 50
    ):
        raise ValueError("Cosmos3 Task 4 raw result is not exact-50")
    success_count = sum(raw_result["scores"])
    if (
        type(result.get("success_count")) is not int
        or result["success_count"] != success_count
        or complete.get("success_count") != success_count
        or result.get("success_rate") != success_count / 50
    ):
        raise ValueError("Cosmos3 result success summary mismatch")

    return {
        "complete_path": str(complete_path),
        "global_step": expected_global_step,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "model_path": expected_model_path,
        "protocol": expected_protocol,
        "result_root": str(root),
        "submission_id": manifest["submission_id"],
        "success_count": success_count,
        "success_rate": success_count / 50,
        "workflow_id": manifest["workflow_id"],
    }


def _validate_cosmos3_result_policy_identity(
    *,
    global_step: int,
    eval_weights: Mapping[str, Any] | None,
    live_eval_sync: Mapping[str, Any] | None,
) -> None:
    if eval_weights is not None and not isinstance(eval_weights, Mapping):
        raise ValueError("Cosmos3 result eval-weights identity is invalid")
    if live_eval_sync is not None and not isinstance(live_eval_sync, Mapping):
        raise ValueError("Cosmos3 result live-sync identity is invalid")
    if eval_weights is not None and live_eval_sync is not None:
        raise ValueError(
            "Cosmos3 result cannot use checkpoint and live-sync identities together"
        )
    if global_step == 0:
        if eval_weights is not None or live_eval_sync is not None:
            raise ValueError("Cosmos3 step-0 result must use its base model identity")
    elif eval_weights is None and live_eval_sync is None:
        raise ValueError(
            "nonzero Cosmos3 result step requires checkpoint or live-sync identity"
        )
    elif eval_weights is not None and not _valid_eval_weights_receipt(
        eval_weights, global_step
    ):
        raise ValueError("Cosmos3 result eval-weights identity mismatch")
    elif live_eval_sync is not None and not _valid_live_eval_sync_receipt(
        live_eval_sync, global_step
    ):
        raise ValueError("Cosmos3 result live-sync identity mismatch")


def _validate_cosmos3_result_provenance(
    code_provenance: Mapping[str, Any],
    *,
    submission_id: str,
    workflow_id: str,
) -> None:
    required = {
        "complete_uri",
        "manifest_sha256",
        "manifest_uri",
        "provenance_uri",
        "submission_id",
        "workflow_id",
    }
    if (
        not isinstance(code_provenance, Mapping)
        or not required.issubset(code_provenance)
        or code_provenance.get("submission_id") != submission_id
        or code_provenance.get("workflow_id") != workflow_id
        or not str(code_provenance.get("provenance_uri", "")).startswith("s3://")
        or re.fullmatch(
            r"[0-9a-f]{64}", str(code_provenance.get("manifest_sha256", ""))
        )
        is None
    ):
        raise ValueError("Cosmos3 result code provenance identity mismatch")


def _exact50_success_count(raw_payload: bytes, task_name: str) -> int:
    try:
        result = json.loads(raw_payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"Cosmos3 raw result is not valid JSON: {task_name}"
        ) from error
    if (
        not isinstance(result, dict)
        or result.get("libero_init_state_id") != list(range(50))
        or len(result.get("scores", ())) != 50
        or any(type(score) is not bool for score in result["scores"])
        or result.get("libero_env_crash") != [False] * 50
    ):
        raise ValueError(f"Cosmos3 raw result is not exact-50: {task_name}")
    return sum(result["scores"])


def write_cosmos3_spatial_exact500_result_completion(
    result_root: str | Path,
    *,
    raw_result_hashes: Mapping[str, str],
    protocol: str,
    global_step: int,
    model_path: str,
    eval_weights: Mapping[str, Any] | None,
    code_provenance: Mapping[str, Any],
    submission_id: str,
    workflow_id: str,
    live_eval_sync: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind an exact 10-task x 50-state result to code and model identities."""

    if protocol not in _COSMOS3_LIBERO_SPATIAL_EXACT500_PROTOCOLS:
        raise ValueError("unsupported Cosmos3 Spatial exact-500 result protocol")
    if type(global_step) is not int or global_step < 0:
        raise ValueError("Cosmos3 result global step must be non-negative")
    if not isinstance(model_path, str) or not model_path:
        raise ValueError("Cosmos3 result model path is required")
    if not isinstance(submission_id, str) or not submission_id:
        raise ValueError("Cosmos3 result submission ID is required")
    if not isinstance(workflow_id, str) or not workflow_id:
        raise ValueError("Cosmos3 result workflow ID is required")
    _validate_cosmos3_result_provenance(
        code_provenance,
        submission_id=submission_id,
        workflow_id=workflow_id,
    )
    _validate_cosmos3_result_policy_identity(
        global_step=global_step,
        eval_weights=eval_weights,
        live_eval_sync=live_eval_sync,
    )
    if set(raw_result_hashes) != set(COSMOS3_LIBERO_SPATIAL_TASKS):
        raise ValueError("Cosmos3 Spatial exact-500 result hash inventory mismatch")

    root = Path(result_root).absolute()
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")

    files = []
    per_task = []
    total_successes = 0
    for task_id, task_name in enumerate(COSMOS3_LIBERO_SPATIAL_TASKS):
        expected_hash = raw_result_hashes[task_name]
        if re.fullmatch(r"[0-9a-f]{64}", expected_hash) is None:
            raise ValueError(f"Cosmos3 raw result hash is invalid: {task_name}")
        raw_path = root / task_name / "raw_result.json"
        if not raw_path.is_file() or raw_path.is_symlink():
            raise ValueError(f"Cosmos3 raw result is not a regular file: {task_name}")
        raw_payload = raw_path.read_bytes()
        if hashlib.sha256(raw_payload).hexdigest() != expected_hash:
            raise ValueError(
                f"Cosmos3 raw result hash changed after publication: {task_name}"
            )
        success_count = _exact50_success_count(raw_payload, task_name)
        total_successes += success_count
        files.append(
            {
                "path": raw_path.relative_to(root).as_posix(),
                "sha256": expected_hash,
                "size_bytes": len(raw_payload),
            }
        )
        per_task.append(
            {
                "episode_count": 50,
                "success_count": success_count,
                "success_rate": success_count / 50,
                "task_id": task_id,
                "task_name": task_name,
            }
        )

    manifest = {
        "code_provenance": dict(code_provenance),
        "evaluation": {
            "global_step": global_step,
            "init_state_ids": list(range(50)),
            "protocol": protocol,
            "task_ids": list(range(10)),
            "task_names": list(COSMOS3_LIBERO_SPATIAL_TASKS),
            "topology": {
                "evaluators": _exact500_evaluator_count(protocol),
                "n_vec_envs": 1,
                "spawn_workers_per_evaluator": 1,
            },
        },
        "format": "cosmos3_libero_spatial_exact500_result",
        "format_version": 1,
        "model": {
            "base_model_path": model_path,
            "eval_weights": None if eval_weights is None else dict(eval_weights),
            "live_eval_sync": (
                None if live_eval_sync is None else dict(live_eval_sync)
            ),
        },
        "result": {
            "episode_count": 500,
            "files": files,
            "per_task": per_task,
            "success_count": total_successes,
            "success_rate": total_successes / 500,
        },
        "submission_id": submission_id,
        "workflow_id": workflow_id,
    }
    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    if manifest_path.exists() or complete_path.exists():
        raise FileExistsError("Cosmos3 result completion boundary already exists")
    _write_exclusive_json(manifest_path, manifest)
    manifest_sha256 = _sha256_file(manifest_path)
    _write_exclusive_json(
        complete_path,
        {
            "format": "cosmos3_libero_spatial_exact500_result_complete",
            "format_version": 1,
            "global_step": global_step,
            "manifest_sha256": manifest_sha256,
            "status": "complete",
            "success_count": total_successes,
        },
    )
    descriptor = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return manifest


def validate_cosmos3_spatial_exact500_result_completion(
    result_root: str | Path,
    *,
    expected_protocol: str,
    expected_global_step: int,
    expected_model_path: str,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate a sealed exact-500 Spatial result and return its identity."""

    if expected_protocol not in _COSMOS3_LIBERO_SPATIAL_EXACT500_PROTOCOLS:
        raise ValueError("unsupported expected Cosmos3 Spatial exact-500 protocol")
    if type(expected_global_step) is not int or expected_global_step < 0:
        raise ValueError("expected Cosmos3 result global step must be non-negative")
    if not isinstance(expected_model_path, str) or not expected_model_path:
        raise ValueError("expected Cosmos3 result model path is required")
    if (
        expected_manifest_sha256 is not None
        and re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256) is None
    ):
        raise ValueError("expected Cosmos3 result manifest SHA-256 is invalid")

    root = Path(result_root).absolute()
    if root.is_symlink() or root.resolve(strict=True) != root or not root.is_dir():
        raise ValueError("Cosmos3 result root must be a physical directory")
    manifest_path = root / "RESULT_MANIFEST.json"
    complete_path = root / "RESULT_COMPLETE"
    manifest = _read_canonical_json(manifest_path, "Cosmos3 result manifest")
    complete = _read_canonical_json(complete_path, "Cosmos3 result completion marker")
    manifest_sha256 = _sha256_file(manifest_path)
    if (
        expected_manifest_sha256 is not None
        and manifest_sha256 != expected_manifest_sha256
    ):
        raise ValueError("Cosmos3 result manifest SHA-256 mismatch")

    if set(manifest) != {
        "code_provenance",
        "evaluation",
        "format",
        "format_version",
        "model",
        "result",
        "submission_id",
        "workflow_id",
    } or any(
        (
            manifest.get("format") != "cosmos3_libero_spatial_exact500_result",
            manifest.get("format_version") != 1,
            not isinstance(manifest.get("submission_id"), str),
            not manifest.get("submission_id"),
            not isinstance(manifest.get("workflow_id"), str),
            not manifest.get("workflow_id"),
        )
    ):
        raise ValueError("Cosmos3 exact-500 result manifest metadata mismatch")
    expected_complete = {
        "format": "cosmos3_libero_spatial_exact500_result_complete",
        "format_version": 1,
        "global_step": expected_global_step,
        "manifest_sha256": manifest_sha256,
        "status": "complete",
    }
    if set(complete) != {*expected_complete, "success_count"} or any(
        complete.get(key) != value for key, value in expected_complete.items()
    ):
        raise ValueError("Cosmos3 exact-500 result completion identity mismatch")

    expected_evaluation = {
        "global_step": expected_global_step,
        "init_state_ids": list(range(50)),
        "protocol": expected_protocol,
        "task_ids": list(range(10)),
        "task_names": list(COSMOS3_LIBERO_SPATIAL_TASKS),
        "topology": {
            "evaluators": _exact500_evaluator_count(expected_protocol),
            "n_vec_envs": 1,
            "spawn_workers_per_evaluator": 1,
        },
    }
    if manifest.get("evaluation") != expected_evaluation:
        raise ValueError("Cosmos3 exact-500 result evaluation identity mismatch")

    model = manifest.get("model")
    if (
        not isinstance(model, dict)
        or set(model) != {"base_model_path", "eval_weights", "live_eval_sync"}
        or model.get("base_model_path") != expected_model_path
    ):
        raise ValueError("Cosmos3 result model identity mismatch")
    eval_weights = model["eval_weights"]
    live_eval_sync = model["live_eval_sync"]
    _validate_cosmos3_result_policy_identity(
        global_step=expected_global_step,
        eval_weights=eval_weights,
        live_eval_sync=live_eval_sync,
    )
    if live_eval_sync is not None:
        observed = validate_cosmos3_live_eval_sync_receipt(
            live_eval_sync["receipt_path"],
            expected_global_step=expected_global_step,
            expected_actor_ranks=live_eval_sync["actor_ranks"],
            expected_rollout_ranks=live_eval_sync["rollout_ranks"],
        )
        if observed != live_eval_sync:
            raise ValueError("Cosmos3 result live-sync receipt changed")
    provenance = manifest.get("code_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Cosmos3 result code provenance is invalid")
    _validate_cosmos3_result_provenance(
        provenance,
        submission_id=manifest["submission_id"],
        workflow_id=manifest["workflow_id"],
    )

    result = manifest.get("result")
    if (
        not isinstance(result, dict)
        or set(result)
        != {"episode_count", "files", "per_task", "success_count", "success_rate"}
        or result.get("episode_count") != 500
        or not isinstance(result.get("files"), list)
        or len(result["files"]) != 10
        or not isinstance(result.get("per_task"), list)
        or len(result["per_task"]) != 10
    ):
        raise ValueError("Cosmos3 exact-500 result summary schema mismatch")

    observed_per_task = []
    task_success_counts = {}
    for task_id, task_name in enumerate(COSMOS3_LIBERO_SPATIAL_TASKS):
        file_record = result["files"][task_id]
        expected_path = (Path(task_name) / "raw_result.json").as_posix()
        if (
            not isinstance(file_record, dict)
            or set(file_record) != {"path", "sha256", "size_bytes"}
            or file_record.get("path") != expected_path
            or re.fullmatch(r"[0-9a-f]{64}", str(file_record.get("sha256", ""))) is None
            or type(file_record.get("size_bytes")) is not int
            or file_record["size_bytes"] <= 0
        ):
            raise ValueError(f"Cosmos3 raw-result identity is invalid: {task_name}")
        raw_path = root / expected_path
        if not raw_path.is_file() or raw_path.is_symlink():
            raise ValueError(f"Cosmos3 raw result is not a regular file: {task_name}")
        raw_payload = raw_path.read_bytes()
        if (
            len(raw_payload) != file_record["size_bytes"]
            or hashlib.sha256(raw_payload).hexdigest() != file_record["sha256"]
        ):
            raise ValueError(f"Cosmos3 raw-result identity mismatch: {task_name}")
        success_count = _exact50_success_count(raw_payload, task_name)
        task_success_counts[task_name] = success_count
        observed_per_task.append(
            {
                "episode_count": 50,
                "success_count": success_count,
                "success_rate": success_count / 50,
                "task_id": task_id,
                "task_name": task_name,
            }
        )
    total_successes = sum(task_success_counts.values())
    if (
        result["per_task"] != observed_per_task
        or type(result.get("success_count")) is not int
        or result["success_count"] != total_successes
        or complete.get("success_count") != total_successes
        or result.get("success_rate") != total_successes / 500
    ):
        raise ValueError("Cosmos3 exact-500 result success summary mismatch")

    return {
        "complete_path": str(complete_path),
        "global_step": expected_global_step,
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "model_path": expected_model_path,
        "protocol": expected_protocol,
        "result_root": str(root),
        "submission_id": manifest["submission_id"],
        "success_count": total_successes,
        "success_rate": total_successes / 500,
        "task_success_counts": task_success_counts,
        "workflow_id": manifest["workflow_id"],
    }


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if hasattr(cfg, "get"):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def is_cosmos3_libero_spatial_task4_eval_config(cfg: Any) -> bool:
    """Validate an exact 50-state Task 4 evaluation matrix."""

    protocol = _get(cfg, "protocol")
    if protocol == COSMOS3_LIBERO_SPATIAL_TASK4_PROTOCOL:
        total_num_envs, rollout_epoch = 1, 50
    elif protocol in {
        COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE4_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_NATIVE20_PARALLEL_PROTOCOL,
        COSMOS3_LIBERO_SPATIAL_TASK4_TRAIN_ALIGNED4_PARALLEL_PROTOCOL,
    }:
        total_num_envs = _get(cfg, "total_num_envs")
        rollout_epoch = _get(cfg, "rollout_epoch")
        expected_shapes = (
            {(32, 2)}
            if protocol in _COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL32_PROTOCOLS
            else {(8, 7), (32, 2)}
        )
        if (total_num_envs, rollout_epoch) not in expected_shapes:
            raise ValueError(
                "formal Cosmos3 LIBERO Task 4 config mismatch: "
                f"{{'total_num_envs': {total_num_envs}, "
                f"'rollout_epoch': {rollout_epoch}}}"
            )
    else:
        return False
    required = {
        "env_type": "libero",
        "task_suite_name": "libero_spatial",
        "is_eval": True,
        "group_size": 1,
        "total_num_envs": total_num_envs,
        "rollout_epoch": rollout_epoch,
        "auto_reset": True,
        "ignore_terminations": False,
        "specific_reset_id": None,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "eval_reset_state_distribution": "contiguous",
        "reset_gripper_open": True,
    }
    if protocol in _COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL32_PROTOCOLS:
        required.update(
            seed=42,
            fixed_seed_across_workers=True,
            reset_warmup_steps=5,
            max_episode_steps=240,
            max_steps_per_rollout_epoch=240,
            serialize_subproc_env=False,
            serialize_renderer_reconfiguration=True,
        )
    else:
        required.update(
            reset_warmup_steps=10,
            max_episode_steps=220,
            max_steps_per_rollout_epoch=224,
        )
        if protocol == COSMOS3_LIBERO_SPATIAL_TASK4_PARALLEL_PROTOCOL:
            required.update(
                serialize_subproc_env=False,
                serialize_renderer_reconfiguration=True,
            )
    mismatches = {
        key: _get(cfg, key)
        for key, expected in required.items()
        if _get(cfg, key) != expected
    }
    if list(_get(cfg, "task_id_filter", [])) != [4]:
        mismatches["task_id_filter"] = _get(cfg, "task_id_filter")
    if list(_get(cfg, "canonical_eval_task_ids", [])) != [4]:
        mismatches["canonical_eval_task_ids"] = _get(cfg, "canonical_eval_task_ids")
    if list(_get(cfg, "canonical_eval_tasks", [])) != [
        COSMOS3_LIBERO_SPATIAL_TASK4_NAME
    ]:
        mismatches["canonical_eval_tasks"] = _get(cfg, "canonical_eval_tasks")
    if mismatches:
        raise ValueError(f"formal Cosmos3 LIBERO Task 4 config mismatch: {mismatches}")
    return True


def is_cosmos3_libero_spatial_exact500_eval_config(cfg: Any) -> bool:
    """Validate the exact 10-task x 50-state parallel evaluation matrix."""

    protocol = _get(cfg, "protocol")
    if protocol not in _COSMOS3_LIBERO_SPATIAL_EXACT500_PROTOCOLS:
        return False
    aligned32 = (
        protocol == COSMOS3_LIBERO_SPATIAL_EXACT500_TRAIN_ALIGNED4_PARALLEL_PROTOCOL
    )
    required = {
        "env_type": "libero",
        "task_suite_name": "libero_spatial",
        "is_eval": True,
        "group_size": 1,
        "total_num_envs": 32 if aligned32 else 8,
        "rollout_epoch": 16 if aligned32 else 63,
        "auto_reset": True,
        "ignore_terminations": False,
        "specific_reset_id": None,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "eval_reset_state_distribution": "contiguous",
        "reset_warmup_steps": 5 if aligned32 else 10,
        "reset_gripper_open": True,
        "serialize_subproc_env": False,
        "serialize_renderer_reconfiguration": True,
        "reconfigure_on_trial_change": False,
        "max_episode_steps": 240 if aligned32 else 220,
        "max_steps_per_rollout_epoch": 240 if aligned32 else 224,
    }
    if aligned32:
        required.update(seed=42, fixed_seed_across_workers=True)
    mismatches = {
        key: _get(cfg, key)
        for key, expected in required.items()
        if _get(cfg, key) != expected
    }
    exact_lists = {
        "task_id_filter": tuple(range(10)),
        "canonical_eval_task_ids": tuple(range(10)),
        "canonical_eval_tasks": COSMOS3_LIBERO_SPATIAL_TASKS,
    }
    for key, expected in exact_lists.items():
        if tuple(_get(cfg, key, ())) != expected:
            mismatches[key] = _get(cfg, key)
    if mismatches:
        raise ValueError(
            f"formal Cosmos3 LIBERO Spatial exact-500 config mismatch: {mismatches}"
        )
    return True


def is_cosmos3_libero_spatial_screen_eval_config(cfg: Any) -> bool:
    """Validate the fixed five-state-per-task fresh Cosmos3 screen."""

    if _get(cfg, "protocol") != COSMOS3_LIBERO_SPATIAL_SCREEN_PROTOCOL:
        return False
    required = {
        "env_type": "libero",
        "task_suite_name": "libero_spatial",
        "is_eval": True,
        "group_size": 1,
        "total_num_envs": 1,
        "rollout_epoch": 50,
        "auto_reset": True,
        "ignore_terminations": False,
        "specific_reset_id": None,
        "use_fixed_reset_state_ids": True,
        "use_ordered_reset_state_ids": True,
        "eval_reset_state_distribution": "contiguous",
        "reset_warmup_steps": 10,
        "reset_gripper_open": True,
        "reconfigure_on_trial_change": False,
        "max_episode_steps": 220,
        "max_steps_per_rollout_epoch": 224,
    }
    mismatches = {
        key: _get(cfg, key)
        for key, expected in required.items()
        if _get(cfg, key) != expected
    }
    exact_lists = {
        "task_id_filter": tuple(range(10)),
        "canonical_eval_task_ids": tuple(range(10)),
        "canonical_eval_tasks": COSMOS3_LIBERO_SPATIAL_TASKS,
        "reset_state_id_filter": COSMOS3_LIBERO_SPATIAL_SCREEN_RESET_STATE_IDS,
    }
    for key, expected in exact_lists.items():
        if tuple(_get(cfg, key, ())) != expected:
            mismatches[key] = _get(cfg, key)
    if mismatches:
        raise ValueError(
            f"fresh Cosmos3 LIBERO Spatial screen config mismatch: {mismatches}"
        )
    return True
