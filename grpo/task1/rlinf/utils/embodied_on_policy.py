from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch

N2_PREUPDATE_FINGERPRINT_STATE_KEYS = (
    "transformer.transformer_blocks.0.attn1.norm_q.weight",
    "action_encoder.W1.b",
    "state_encoder.mlp.layer1.b",
    "video_tokenizer.view_embed.weight",
    "action_decoder.mlp.layer2.b",
)
N2_PREUPDATE_FINGERPRINT_PROFILE = "gr00t-n2-v1"
COSMOS3_PREUPDATE_FINGERPRINT_PROFILE = "cosmos3-sync-state-v2"
COSMOS3_LEGACY_PREUPDATE_FINGERPRINT_PROFILE = "cosmos3-sync-state-v1"
COSMOS3_PREUPDATE_FINGERPRINT_STATE_COUNT = 5


def n2_stochastic_denoise_step_count(num_steps: int, noise_method: str | None) -> int:
    if num_steps < 1:
        raise ValueError("N2 denoise step count must be positive")
    if noise_method == "cps":
        return num_steps
    if num_steps < 2:
        raise ValueError(
            "N2 flow-SDE requires at least two steps to keep a deterministic endpoint"
        )
    return num_steps - 1


@dataclass(frozen=True)
class PreupdateStats:
    count: int
    logratio_sum: float
    logratio_abs_sum: float
    logratio_abs_max: float
    ratio_clip_count: int


def compute_preupdate_stats(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    loss_mask: torch.Tensor | None,
    clip_ratio_low: float,
    clip_ratio_high: float,
    k_ratio_mode: str | None = None,
) -> PreupdateStats:
    if logprobs.dtype != torch.float32 or old_logprobs.dtype != torch.float32:
        raise TypeError("preupdate log-probs must be float32")
    if logprobs.shape != old_logprobs.shape or logprobs.ndim < 2:
        raise ValueError(
            "preupdate log-prob shapes must match and include a batch axis"
        )
    if not 0 <= clip_ratio_low < 1 or clip_ratio_high < 0:
        raise ValueError("preupdate PPO clip ratios are invalid")

    delta = logprobs - old_logprobs
    if k_ratio_mode == "per_step":
        if logprobs.ndim != 4:
            raise ValueError(
                "per-step preupdate log-probs must have shape "
                "[batch, denoise_steps, horizon, action_dim]"
            )
        logratio = delta.reshape(logprobs.shape[0], logprobs.shape[1], -1).sum(2)
    else:
        logratio = delta.reshape(logprobs.shape[0], -1).sum(1)
    if not torch.isfinite(logratio).all():
        raise ValueError("preupdate chunk log-ratio contains non-finite values")

    valid = torch.ones(logprobs.shape[0], dtype=torch.bool, device=logprobs.device)
    if loss_mask is not None:
        if loss_mask.shape[0] != logprobs.shape[0]:
            raise ValueError("preupdate loss mask batch size does not match log-probs")
        valid = loss_mask.reshape(loss_mask.shape[0], -1).bool().any(1)
    if not valid.any():
        raise ValueError("preupdate batch has no valid chunks")

    selected = logratio[valid].reshape(-1).double()
    lower_logratio = math.log1p(-float(clip_ratio_low))
    upper_logratio = math.log1p(float(clip_ratio_high))
    return PreupdateStats(
        count=int(selected.numel()),
        logratio_sum=float(selected.sum().item()),
        logratio_abs_sum=float(selected.abs().sum().item()),
        logratio_abs_max=float(selected.abs().max().item()),
        ratio_clip_count=int(
            ((selected < lower_logratio) | (selected > upper_logratio)).sum().item()
        ),
    )


def merge_preupdate_stats(stats: Iterable[PreupdateStats]) -> PreupdateStats:
    values = list(stats)
    if not values:
        raise ValueError("at least one preupdate statistic is required")
    return PreupdateStats(
        count=sum(value.count for value in values),
        logratio_sum=sum(value.logratio_sum for value in values),
        logratio_abs_sum=sum(value.logratio_abs_sum for value in values),
        logratio_abs_max=max(value.logratio_abs_max for value in values),
        ratio_clip_count=sum(value.ratio_clip_count for value in values),
    )


def finalize_preupdate_stats(stats: PreupdateStats) -> dict[str, float]:
    if stats.count <= 0:
        raise ValueError("preupdate statistic count must be positive")
    return {
        "preupdate_logratio_mean": stats.logratio_sum / stats.count,
        "preupdate_logratio_abs_mean": stats.logratio_abs_sum / stats.count,
        "preupdate_logratio_abs_max": stats.logratio_abs_max,
        "preupdate_ratio_clip_fraction": stats.ratio_clip_count / stats.count,
    }


def assert_preupdate_closure(
    metrics: Mapping[str, float],
    *,
    abs_max_threshold: float = 0.02,
) -> None:
    abs_max = float(metrics["preupdate_logratio_abs_max"])
    clip_fraction = float(metrics["preupdate_ratio_clip_fraction"])
    if not math.isfinite(abs_max) or not math.isfinite(clip_fraction):
        raise RuntimeError("preupdate on-policy metrics contain non-finite values")
    if abs_max >= abs_max_threshold:
        raise RuntimeError(
            f"preupdate on-policy abs-max gate failed: {abs_max} >= {abs_max_threshold}"
        )
    if clip_fraction != 0.0:
        raise RuntimeError(
            f"preupdate on-policy clip-fraction gate failed: {clip_fraction} != 0"
        )


def build_replay_permutation(
    denoise_steps: torch.Tensor,
    micro_batch_size: int,
    mode: str,
    seed: int,
) -> torch.Tensor:
    if micro_batch_size <= 0:
        raise ValueError("preupdate replay microbatch size must be positive")
    steps = denoise_steps.detach().cpu().reshape(-1).long()
    if steps.numel() == 0 or steps.numel() % micro_batch_size:
        raise ValueError(
            "preupdate replay sample count must divide the microbatch size"
        )

    if mode == "original":
        order = torch.arange(steps.numel())
        if any(
            torch.unique(steps[chunk]).numel() != 1
            for chunk in order.split(micro_batch_size)
        ):
            raise ValueError(
                "original replay microbatch must contain a single denoise timestep"
            )
        return order

    if mode != "mixed":
        raise ValueError(f"unsupported preupdate replay mode: {mode}")
    generator = torch.Generator().manual_seed(int(seed))
    order = torch.randperm(steps.numel(), generator=generator)
    if not any(
        torch.unique(steps[chunk]).numel() > 1
        for chunk in order.split(micro_batch_size)
    ):
        raise ValueError(
            "mixed replay permutation did not create a mixed-timestep microbatch"
        )
    return order


def _materialize_tensor(value: Any) -> torch.Tensor:
    if hasattr(value, "full_tensor"):
        value = value.full_tensor()
    if not isinstance(value, torch.Tensor):
        raise TypeError("fingerprint state value must materialize to a tensor")
    return value


def _tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def fingerprint_named_state(
    state_dict: Mapping[str, Any],
    names: Sequence[str],
    *,
    transport_dtype: torch.dtype | None = None,
    hash_full_tensor: bool = False,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    manifest = []
    for name in names:
        if name not in state_dict:
            raise KeyError(f"fingerprint state key is missing: {name}")
        materialized = _materialize_tensor(state_dict[name]).detach()
        if transport_dtype is not None:
            materialized = materialized.to(transport_dtype)
        tensor = materialized.reshape(-1)
        if tensor.numel() == 0:
            raise ValueError(f"fingerprint state tensor is empty: {name}")
        record = {
            "name": name,
            "shape": list(materialized.shape),
            "dtype": str(tensor.dtype),
        }
        if hash_full_tensor:
            record.update(
                {
                    "coverage": "full",
                    "numel": tensor.numel(),
                }
            )
            fingerprint_values = tensor
        else:
            indices = tuple(
                dict.fromkeys((0, tensor.numel() // 2, tensor.numel() - 1))
            )
            record["indices"] = list(indices)
            fingerprint_values = tensor[list(indices)]
        record_bytes = json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        digest.update(record_bytes)
        digest.update(_tensor_bytes(fingerprint_values))
        manifest.append(record)

    manifest_bytes = json.dumps(
        manifest,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "state_sha256": digest.hexdigest(),
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


def fingerprint_cosmos3_sync_state(
    state_dict: Mapping[str, Any],
    synchronized_names: Sequence[str],
    *,
    transport_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    names = sorted(set(synchronized_names))
    if len(names) < COSMOS3_PREUPDATE_FINGERPRINT_STATE_COUNT:
        raise RuntimeError(
            "Cosmos3 sync fingerprint requires at least five synchronized tensors"
        )
    last = len(names) - 1
    indices = tuple(
        offset * last // (COSMOS3_PREUPDATE_FINGERPRINT_STATE_COUNT - 1)
        for offset in range(COSMOS3_PREUPDATE_FINGERPRINT_STATE_COUNT)
    )
    selected_names = tuple(names[index] for index in indices)
    if len(set(selected_names)) != COSMOS3_PREUPDATE_FINGERPRINT_STATE_COUNT:
        raise RuntimeError("Cosmos3 sync fingerprint selection is not unique")
    fingerprint = fingerprint_named_state(
        state_dict,
        selected_names,
        transport_dtype=transport_dtype,
        hash_full_tensor=True,
    )
    fingerprint["fingerprint_profile"] = COSMOS3_PREUPDATE_FINGERPRINT_PROFILE
    return fingerprint


def fingerprint_vae_scale(model: torch.nn.Module) -> dict[str, Any]:
    matches = [
        module
        for module in model.modules()
        if module.__class__.__name__ == "WanVideoVAE"
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "VAE scale fingerprint requires exactly one WanVideoVAE; "
            f"found {len(matches)}"
        )
    vae = matches[0]
    scale = getattr(vae, "scale", None)
    values = {
        "mean": getattr(vae, "mean", None),
        "std": getattr(vae, "std", None),
        "reciprocal_std": scale[1]
        if isinstance(scale, (list, tuple)) and len(scale) == 2
        else None,
    }
    if not all(isinstance(value, torch.Tensor) for value in values.values()):
        raise RuntimeError("WanVideoVAE scale tensors are missing")

    digest = hashlib.sha256()
    result: dict[str, Any] = {}
    for name, value in values.items():
        metadata = {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
        }
        digest.update(
            json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
        )
        digest.update(_tensor_bytes(value))
        result[f"{name}_dtype"] = str(value.dtype)
        result[f"{name}_device"] = str(value.device)
        result[f"{name}_values_fp32"] = value.detach().float().cpu().tolist()
    result["vae_scale_sha256"] = digest.hexdigest()
    return result


def fingerprint_n2_execution_config(
    model: torch.nn.Module,
) -> dict[str, bool]:
    matches = [
        module
        for module in model.modules()
        if module.__class__.__name__ == "CosmosTransformer3DModel"
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "N2 execution fingerprint requires exactly one "
            f"CosmosTransformer3DModel; found {len(matches)}"
        )
    compile_flex_attention = getattr(matches[0], "compile_flex_attention", None)
    if not isinstance(compile_flex_attention, bool):
        raise RuntimeError(
            "CosmosTransformer3DModel compile_flex_attention must be a boolean"
        )
    return {"compile_flex_attention": compile_flex_attention}


def validate_preupdate_sync_fingerprints(
    actor_fingerprints: Sequence[Mapping[str, Any]],
    rollout_fingerprints: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not actor_fingerprints or not rollout_fingerprints:
        raise RuntimeError(
            "preupdate sync fingerprint gate requires actor and rollout ranks"
        )

    combined = [*actor_fingerprints, *rollout_fingerprints]
    profiles = {
        fingerprint.get(
            "fingerprint_profile", N2_PREUPDATE_FINGERPRINT_PROFILE
        )
        for fingerprint in combined
    }
    if len(profiles) != 1:
        raise RuntimeError("preupdate fingerprint profile mismatch across ranks")
    profile = profiles.pop()
    fields = [
        ("policy_version", "policy version"),
        ("state_sha256", "state fingerprint"),
        ("manifest_sha256", "state manifest"),
    ]
    if profile == N2_PREUPDATE_FINGERPRINT_PROFILE:
        fields.extend(
            [
                ("vae_scale_sha256", "VAE scale fingerprint"),
                ("compile_flex_attention", "FlexAttention compile mode"),
            ]
        )
    elif profile not in {
        COSMOS3_PREUPDATE_FINGERPRINT_PROFILE,
        COSMOS3_LEGACY_PREUPDATE_FINGERPRINT_PROFILE,
    }:
        raise RuntimeError(f"unsupported preupdate fingerprint profile: {profile}")
    for field, label in fields:
        if any(field not in fingerprint for fingerprint in combined):
            raise RuntimeError(f"preupdate {label} is missing")
        expected = combined[0][field]
        if any(fingerprint[field] != expected for fingerprint in combined[1:]):
            raise RuntimeError(f"preupdate {label} mismatch across ranks")
    return dict(combined[0])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_preupdate_capsule_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    forward_inputs = batch.get("forward_inputs")
    if not isinstance(forward_inputs, Mapping):
        raise ValueError("preupdate capsule requires forward inputs")
    mask = forward_inputs.get("__preupdate_self_replay_mask")
    if not isinstance(mask, torch.Tensor) or mask.ndim < 3:
        raise ValueError("preupdate capsule requires a batched self-replay mask")
    leading_shape = tuple(mask.shape[:2])
    flat_mask = mask.reshape(leading_shape[0] * leading_shape[1], -1).bool().any(1)
    if not flat_mask.any():
        raise ValueError("preupdate capsule self-replay mask selects no samples")

    def select(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            if tuple(value.shape[:2]) != leading_shape:
                raise ValueError(
                    "preupdate capsule tensor does not share chunk/batch axes"
                )
            flattened = value.reshape(
                leading_shape[0] * leading_shape[1],
                *value.shape[2:],
            )
            return flattened[flat_mask].unsqueeze(0).cpu().contiguous()
        if isinstance(value, Mapping):
            return {key: select(item) for key, item in value.items()}
        if value is None:
            return None
        raise TypeError(f"unsupported preupdate capsule value: {type(value)}")

    selected = {
        "prev_logprobs": select(batch["prev_logprobs"]),
        "forward_inputs": select(forward_inputs),
    }
    if batch.get("loss_mask") is not None:
        selected["loss_mask"] = select(batch["loss_mask"])
    steps = selected["forward_inputs"]["denoise_inds"].reshape(-1).long()
    self_logprobs = selected["forward_inputs"].get("__preupdate_self_logprobs")
    per_step_k = (
        int(self_logprobs.shape[2])
        if isinstance(self_logprobs, torch.Tensor) and self_logprobs.ndim == 5
        else None
    )
    if per_step_k is not None and per_step_k not in {3, 4}:
        raise ValueError("preupdate per-step capsule must contain 3 or 4 denoise steps")
    if per_step_k is None and set(steps.tolist()) != {0, 1, 2}:
        raise ValueError("preupdate capsule must contain denoise steps 0, 1, and 2")
    return selected


def _preupdate_capsule_denoise_histogram(
    selected: Mapping[str, Any],
) -> dict[str, int]:
    steps = selected["forward_inputs"]["denoise_inds"].reshape(-1).long()
    self_logprobs = selected["forward_inputs"].get("__preupdate_self_logprobs")
    if isinstance(self_logprobs, torch.Tensor) and self_logprobs.ndim == 5:
        return {
            str(step): int(steps.numel()) for step in range(int(self_logprobs.shape[2]))
        }
    unique, counts = torch.unique(steps, return_counts=True)
    return {
        str(int(step)): int(count)
        for step, count in zip(unique.tolist(), counts.tolist())
    }


def _clone_training_capsule(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, Mapping):
        return {key: _clone_training_capsule(item) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported training capsule value: {type(value)}")


def write_preupdate_capsule(
    root: str | Path,
    *,
    rank: int,
    batch: Mapping[str, Any],
    full_training_batch: bool = False,
) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"actor-rank-{int(rank):05d}.pt"
    if destination.exists():
        raise FileExistsError(destination)

    selected = (
        _clone_training_capsule(batch)
        if full_training_batch
        else _select_preupdate_capsule_batch(batch)
    )
    staging = root / f".{destination.name}.{uuid.uuid4().hex}.tmp"
    local_staging_dir = None
    local_staging = staging
    if full_training_batch:
        local_staging_dir = tempfile.TemporaryDirectory(
            prefix=f"n2-preupdate-rank-{int(rank):05d}-"
        )
        local_staging = Path(local_staging_dir.name) / destination.name
    try:
        torch.save(selected, local_staging)
        with local_staging.open("rb") as stream:
            os.fsync(stream.fileno())
        sha256 = _sha256_file(local_staging)
        if local_staging != staging:
            shutil.copyfile(local_staging, staging)
            with staging.open("rb") as stream:
                os.fsync(stream.fileno())
        try:
            os.link(staging, destination)
        except FileExistsError:
            raise FileExistsError(destination) from None
        staging.unlink()
        directory_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if staging.exists():
            staging.unlink()
        if local_staging_dir is not None:
            local_staging_dir.cleanup()

    steps = selected["forward_inputs"]["denoise_inds"].reshape(-1).long()
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256,
        "sample_count": int(steps.numel()),
        "denoise_histogram": _preupdate_capsule_denoise_histogram(selected),
        "full_training_batch": bool(full_training_batch),
    }


def load_preupdate_capsule(
    root: str | Path,
    *,
    rank: int,
    expected_sha256: str,
) -> dict[str, Any]:
    path = Path(root) / f"actor-rank-{int(rank):05d}.pt"
    observed_sha256 = _sha256_file(path)
    if observed_sha256 != expected_sha256:
        raise RuntimeError(
            "preupdate capsule SHA-256 mismatch: "
            f"expected {expected_sha256}, observed {observed_sha256}"
        )
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        raise RuntimeError("preupdate capsule payload is not a dictionary")
    return loaded
