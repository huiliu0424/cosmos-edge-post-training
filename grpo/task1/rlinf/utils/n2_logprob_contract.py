from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping

import torch


def n2_stochastic_denoise_step_count(num_steps: int, noise_method: str | None) -> int:
    if num_steps < 1:
        raise ValueError("N2 denoise step count must be positive")
    if noise_method == "cps":
        return num_steps
    if num_steps < 2:
        raise ValueError("N2 flow-SDE requires at least two denoise steps")
    return num_steps - 1


@dataclass(frozen=True)
class LogprobContractStats:
    count: int
    logratio_sum: float
    logratio_abs_sum: float
    logratio_abs_max: float
    ratio_clip_count: int


def compute_logprob_contract_stats(
    logprobs: torch.Tensor,
    rollout_logprobs: torch.Tensor,
    loss_mask: torch.Tensor | None,
    clip_ratio_low: float,
    clip_ratio_high: float,
) -> LogprobContractStats:
    if logprobs.dtype != torch.float32 or rollout_logprobs.dtype != torch.float32:
        raise TypeError("logprob contract requires float32 log-probs")
    if logprobs.shape != rollout_logprobs.shape or logprobs.ndim < 2:
        raise ValueError("logprob contract shapes must match and include a batch axis")
    if not 0 <= clip_ratio_low < 1 or clip_ratio_high < 0:
        raise ValueError("logprob contract PPO clip ratios are invalid")

    logratio = (logprobs - rollout_logprobs).reshape(logprobs.shape[0], -1).sum(1)
    if not torch.isfinite(logratio).all():
        raise ValueError("logprob contract contains a non-finite chunk log-ratio")

    valid = torch.ones(logprobs.shape[0], dtype=torch.bool, device=logprobs.device)
    if loss_mask is not None:
        if loss_mask.shape[0] != logprobs.shape[0]:
            raise ValueError("logprob contract loss-mask batch size does not match")
        valid = loss_mask.reshape(loss_mask.shape[0], -1).bool().any(1)
    if not valid.any():
        raise ValueError("logprob contract batch has no valid chunks")

    selected = logratio[valid].reshape(-1).double()
    lower = math.log1p(-float(clip_ratio_low))
    upper = math.log1p(float(clip_ratio_high))
    return LogprobContractStats(
        count=int(selected.numel()),
        logratio_sum=float(selected.sum().item()),
        logratio_abs_sum=float(selected.abs().sum().item()),
        logratio_abs_max=float(selected.abs().max().item()),
        ratio_clip_count=int(((selected < lower) | (selected > upper)).sum().item()),
    )


def merge_logprob_contract_stats(
    values: Iterable[LogprobContractStats],
) -> LogprobContractStats:
    stats = list(values)
    if not stats:
        raise ValueError("at least one logprob contract statistic is required")
    return LogprobContractStats(
        count=sum(value.count for value in stats),
        logratio_sum=sum(value.logratio_sum for value in stats),
        logratio_abs_sum=sum(value.logratio_abs_sum for value in stats),
        logratio_abs_max=max(value.logratio_abs_max for value in stats),
        ratio_clip_count=sum(value.ratio_clip_count for value in stats),
    )


def logprob_contract_payload(stats: LogprobContractStats) -> dict[str, float | int]:
    if stats.count <= 0:
        raise ValueError("logprob contract statistic count must be positive")
    return {
        "count": stats.count,
        "logratio_sum": stats.logratio_sum,
        "logratio_abs_sum": stats.logratio_abs_sum,
        "logratio_abs_max": stats.logratio_abs_max,
        "ratio_clip_count": stats.ratio_clip_count,
        "logratio_mean": stats.logratio_sum / stats.count,
        "logratio_abs_mean": stats.logratio_abs_sum / stats.count,
        "ratio_clip_fraction": stats.ratio_clip_count / stats.count,
    }


def logprob_contract_stats_from_payload(
    payload: Mapping[str, float | int],
) -> LogprobContractStats:
    return LogprobContractStats(
        count=int(payload["count"]),
        logratio_sum=float(payload["logratio_sum"]),
        logratio_abs_sum=float(payload["logratio_abs_sum"]),
        logratio_abs_max=float(payload["logratio_abs_max"]),
        ratio_clip_count=int(payload["ratio_clip_count"]),
    )


def assert_logprob_contract_closure(
    payload: Mapping[str, float | int], *, abs_max_threshold: float
) -> None:
    abs_max = float(payload["logratio_abs_max"])
    clip_fraction = float(payload["ratio_clip_fraction"])
    if not math.isfinite(abs_max) or not math.isfinite(clip_fraction):
        raise RuntimeError("logprob contract metrics are non-finite")
    if abs_max >= abs_max_threshold:
        raise RuntimeError(
            f"logprob contract abs-max gate failed: {abs_max} >= {abs_max_threshold}"
        )
    if clip_fraction != 0.0:
        raise RuntimeError(
            f"logprob contract clip-fraction gate failed: {clip_fraction} != 0"
        )
