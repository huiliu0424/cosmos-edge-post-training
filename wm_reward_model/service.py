"""Ray service for online Panda front+wrist success scoring."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wm_reward_model.model import (
    RUNNING_MAX_EVENT,
    RUNNING_TOP_K_MEAN_EVENT,
    load_checkpoint,
    preprocess_video_batch,
    success_probabilities,
)

ONLINE_STATE_FIELDS = {
    "observed_window_count",
    "top_k_scores",
    "latched",
}


def _online_aggregator_k(contract: dict[str, Any]) -> int:
    event = contract.get("sparse_reward_event")
    if event == RUNNING_MAX_EVENT:
        return 1
    if event != RUNNING_TOP_K_MEAN_EVENT:
        raise ValueError("checkpoint sparse reward contract is incompatible")
    if contract.get("online_episode_aggregator") != "running_top_k_mean":
        raise ValueError("checkpoint online episode aggregator is incompatible")
    top_k = contract.get("online_episode_aggregator_k")
    minimum = contract.get("online_episode_aggregator_min_observations")
    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 2
        or minimum != top_k
        or contract.get("online_episode_state")
        != ["observed_window_count", "top_k_scores", "latched"]
    ):
        raise ValueError("checkpoint running-top-k state contract is invalid")
    return top_k


def initial_online_reward_state() -> dict[str, Any]:
    return {
        "observed_window_count": 0,
        "top_k_scores": [],
        "latched": False,
    }


def update_online_reward_state(
    contract: dict[str, Any],
    state: dict[str, Any],
    score: float,
) -> dict[str, Any]:
    """Apply one ordered window score using only bounded episode-local state."""

    top_k = _online_aggregator_k(contract)
    threshold = float(contract.get("threshold", math.nan))
    value = float(score)
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("checkpoint threshold is invalid")
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("window score must be finite and in [0, 1]")
    if set(state) != ONLINE_STATE_FIELDS:
        raise ValueError("online reward state fields are invalid")
    observed = state["observed_window_count"]
    top_scores = state["top_k_scores"]
    latched = state["latched"]
    if (
        not isinstance(observed, int)
        or isinstance(observed, bool)
        or observed < 0
        or not isinstance(top_scores, list)
        or len(top_scores) > top_k
        or type(latched) is not bool
        or any(
            not isinstance(item, int | float)
            or isinstance(item, bool)
            or not math.isfinite(float(item))
            or not 0.0 <= float(item) <= 1.0
            for item in top_scores
        )
    ):
        raise ValueError("online reward state values are invalid")
    updated_scores = sorted(
        [*(float(item) for item in top_scores), value],
        reverse=True,
    )[:top_k]
    updated_observed = observed + 1
    aggregate_score = (
        sum(updated_scores) / top_k
        if updated_observed >= top_k
        else None
    )
    reward_event = bool(
        not latched
        and aggregate_score is not None
        and aggregate_score >= threshold
    )
    updated_state = {
        "observed_window_count": updated_observed,
        "top_k_scores": updated_scores,
        "latched": latched or reward_event,
    }
    return {
        "state": updated_state,
        "aggregate_score": aggregate_score,
        "reward_event": reward_event,
    }


def _s3_endpoint() -> str:
    return (
        os.environ.get("S3_ENDPOINT_URL")
        or os.environ.get("AWS_ENDPOINT_URL")
        or "https://pdx.s8k.io"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(uri: str, destination: Path) -> None:
    s5cmd = shutil.which("s5cmd")
    if s5cmd is None:
        raise RuntimeError("Panda RM service requires s5cmd")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [s5cmd, "--endpoint-url", _s3_endpoint(), "cp", uri, str(destination)],
        check=True,
    )


def materialize_deployment_checkpoint(
    s3_output_uri: str, cache_dir: str | Path
) -> tuple[Path, dict[str, Any]]:
    """Download only a marker-verified deployment checkpoint from S3."""

    if not s3_output_uri.startswith("s3://"):
        raise ValueError("s3_output_uri must use s3://")
    cache = Path(cache_dir).resolve()
    if Path("/tmp") not in cache.parents:
        raise ValueError("RM cache_dir must be node-local under /tmp")
    cache.mkdir(parents=True, exist_ok=False)
    marker_path = cache / "S3_COMPLETE.json"
    manifest_path = cache / "OUTPUT_MANIFEST.json"
    complete_path = cache / "complete.json"
    prefix = s3_output_uri.rstrip("/")
    _download_file(f"{prefix}/S3_COMPLETE.json", marker_path)
    marker = json.loads(marker_path.read_text())
    if marker.get("status") != "complete" or marker.get("s3_output_uri") != prefix:
        raise ValueError("RM S3 completion marker does not match requested output")
    _download_file(f"{prefix}/OUTPUT_MANIFEST.json", manifest_path)
    if _sha256(manifest_path) != marker.get("output_manifest_sha256"):
        raise ValueError("RM output manifest hash does not match completion marker")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format_version") != 1 or not isinstance(
        manifest.get("files"), dict
    ):
        raise ValueError("RM output manifest has an unsupported format")
    _download_file(f"{prefix}/complete.json", complete_path)
    complete = json.loads(complete_path.read_text())
    if complete.get("status") != "complete":
        raise ValueError("RM complete.json is not complete")
    complete_record = manifest["files"].get("complete.json")
    if (
        not isinstance(complete_record, dict)
        or _sha256(complete_path) != complete_record.get("sha256")
        or complete_path.stat().st_size != complete_record.get("size_bytes")
    ):
        raise ValueError("RM complete.json identity mismatch")
    checkpoint_relative = str(complete["deployment_checkpoint"])
    if Path(checkpoint_relative).is_absolute() or ".." in Path(checkpoint_relative).parts:
        raise ValueError("unsafe deployment checkpoint path")
    checkpoint_record = manifest.get("files", {}).get(checkpoint_relative)
    if not isinstance(checkpoint_record, dict):
        raise ValueError("deployment checkpoint is absent from output manifest")
    checkpoint_path = cache / checkpoint_relative
    _download_file(f"{prefix}/{checkpoint_relative}", checkpoint_path)
    checkpoint_sha256 = _sha256(checkpoint_path)
    if (
        checkpoint_sha256 != complete.get("deployment_checkpoint_sha256")
        or checkpoint_sha256 != checkpoint_record.get("sha256")
        or checkpoint_path.stat().st_size != checkpoint_record.get("size_bytes")
    ):
        raise ValueError("deployment checkpoint identity mismatch")
    provenance = {
        "s3_output_uri": prefix,
        "checkpoint_relative_path": checkpoint_relative,
        "checkpoint_sha256": checkpoint_sha256,
        "runtime_provenance": complete.get("runtime_provenance"),
        "deployment_threshold": complete.get("deployment_threshold"),
        "reward_delivery_stride": complete.get("reward_delivery_stride"),
    }
    return checkpoint_path, provenance


class PandaRewardModelService:
    """GPU-backed stateless scorer used by the RLinf world-model environment."""

    def __init__(
        self,
        *,
        s3_output_uri: str,
        cache_dir: str,
        batch_size: int = 8,
        device: str | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        checkpoint, provenance = materialize_deployment_checkpoint(
            s3_output_uri, cache_dir
        )
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, payload = load_checkpoint(str(checkpoint), map_location="cpu")
        metadata = payload.get("metadata", {})
        if not metadata.get("deployment_approved", False):
            raise ValueError("checkpoint is not an approved deployment checkpoint")
        if metadata.get("checkpoint_role") != "deployment_final":
            raise ValueError("checkpoint does not declare the deployment-final role")
        self.contract = dict(payload["contract"])
        self.online_aggregator_k = _online_aggregator_k(self.contract)
        if (
            self.contract.get("reward_delivery_stride") != 16
            or provenance.get("reward_delivery_stride") != 16
        ):
            raise ValueError("checkpoint reward-delivery stride is incompatible")
        if float(self.contract.get("threshold", math.nan)) != float(
            provenance["deployment_threshold"]
        ):
            raise ValueError("checkpoint threshold does not match complete.json")
        runtime = provenance.get("runtime_provenance") or {}
        import av
        import transformers

        actual_runtime = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "av": av.__version__,
        }
        for package, actual in actual_runtime.items():
            expected = runtime.get(package)
            if expected is not None and actual != expected:
                raise RuntimeError(
                    f"RM service {package} {actual} does not match training {expected}"
                )
        self.provenance = provenance
        self.batch_size = batch_size
        self.model = self.model.to(self.device).eval()

    def ping(self) -> str:
        return "pong"

    def model_config(self) -> dict[str, Any]:
        return {
            "service_type": "panda_front_wrist_binary_reward_model",
            "contract": self.contract,
            "provenance": self.provenance,
        }

    def initial_online_reward_state(self) -> dict[str, Any]:
        return initial_online_reward_state()

    def update_online_reward_state(
        self,
        state: dict[str, Any],
        score: float,
    ) -> dict[str, Any]:
        return update_online_reward_state(self.contract, state, score)

    def score_windows(
        self, request: dict[str, Any]
    ) -> dict[str, Any]:
        if (
            not isinstance(request, dict)
            or set(request) != {"schema_version", "front", "wrist"}
            or request["schema_version"] != 1
        ):
            raise ValueError("RM score request must use schema version 1")
        front_array = np.asarray(request["front"])
        wrist_array = np.asarray(request["wrist"])
        if front_array.shape != wrist_array.shape:
            raise ValueError("front and wrist window shapes differ")
        if (
            front_array.ndim != 5
            or front_array.shape[1:] != (8, 256, 256, 3)
            or front_array.dtype != np.uint8
        ):
            raise ValueError(
                "RM windows must be uint8 [N,8,256,256,3] front+wrist"
            )
        scores: list[float] = []
        for start in range(0, len(front_array), self.batch_size):
            stop = start + self.batch_size
            front_batch = preprocess_video_batch(
                torch.from_numpy(front_array[start:stop]).to(self.device)
            )
            wrist_batch = preprocess_video_batch(
                torch.from_numpy(wrist_array[start:stop]).to(self.device)
            )
            with torch.no_grad(), torch.autocast(
                device_type=self.device.type,
                dtype=torch.bfloat16,
                enabled=self.device.type == "cuda",
            ):
                batch_scores = success_probabilities(
                    self.model(front_batch, wrist_batch)
                ).cpu()
            scores.extend(float(value) for value in batch_scores)
        if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
            raise RuntimeError("RM produced a non-finite or out-of-range probability")
        return {
            "scores": scores,
            "threshold": float(self.contract["threshold"]),
            "checkpoint_sha256": self.provenance["checkpoint_sha256"],
        }


try:
    import ray
except ImportError:  # pragma: no cover - only minimal non-Ray unit environments
    PandaRewardModelActor = None
else:
    PandaRewardModelActor = ray.remote(num_gpus=1, max_concurrency=1)(
        PandaRewardModelService
    )
