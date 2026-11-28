from __future__ import annotations

import torch


def _broadcast_like(
    value: torch.Tensor, target: torch.Tensor, name: str
) -> torch.Tensor:
    while value.ndim > target.ndim and value.shape[-1] == 1:
        value = value.squeeze(-1)
    while value.ndim < target.ndim:
        value = value.unsqueeze(-1)
    try:
        return torch.broadcast_to(value, target.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} cannot broadcast to value predictions") from error


def distributed_ppo_value_diagnostics(
    returns: torch.Tensor,
    previous_values: torch.Tensor,
    replay_values: torch.Tensor,
    loss_mask: torch.Tensor | None,
    task_ids: torch.Tensor,
    *,
    value_clip: float,
    group=None,
    collective_device: torch.device | None = None,
) -> dict[str, float]:
    """Aggregate PPO value diagnostics from samples, not micro-batch metrics."""
    if returns.shape != previous_values.shape or returns.shape != replay_values.shape:
        raise ValueError("PPO value diagnostic tensors must have identical shapes")
    if returns.numel() == 0:
        raise ValueError("PPO value diagnostics require at least one sample")
    if value_clip < 0:
        raise ValueError("value_clip must be nonnegative")
    if task_ids.dtype == torch.bool or task_ids.is_floating_point():
        raise ValueError("PPO value diagnostic task IDs must be integers")

    returns = returns.to(dtype=torch.float64)
    previous_values = previous_values.to(dtype=torch.float64)
    replay_values = replay_values.to(dtype=torch.float64)
    tasks = _broadcast_like(task_ids, returns, "task IDs").long()
    if (tasks < 0).any():
        raise ValueError("PPO value diagnostic task IDs must be nonnegative")
    valid = (
        torch.ones_like(returns, dtype=torch.bool)
        if loss_mask is None
        else _broadcast_like(loss_mask.bool(), returns, "loss mask")
    )

    local_max_task = int(tasks[valid].max().item()) if valid.any() else -1
    max_task = torch.tensor(local_max_task, dtype=torch.long, device=returns.device)
    if torch.distributed.is_initialized():
        reduced_max = (
            max_task.to(collective_device)
            if collective_device is not None
            else max_task
        )
        torch.distributed.all_reduce(
            reduced_max,
            op=torch.distributed.ReduceOp.MAX,
            group=group,
        )
        max_task = reduced_max.to(returns.device)
    if max_task.item() < 0:
        raise RuntimeError("PPO value diagnostics have no valid samples")

    stats = torch.zeros(
        (int(max_task.item()) + 1, 12),
        dtype=torch.float64,
        device=returns.device,
    )
    valid_returns = returns[valid]
    valid_previous = previous_values[valid]
    valid_replay = replay_values[valid]
    valid_tasks = tasks[valid]
    previous_residual = valid_returns - valid_previous
    replay_residual = valid_returns - valid_replay
    prediction_delta = valid_replay - valid_previous
    rows = torch.stack(
        (
            torch.ones_like(valid_returns),
            valid_returns,
            valid_returns.square(),
            previous_residual,
            previous_residual.square(),
            replay_residual,
            replay_residual.square(),
            prediction_delta,
            prediction_delta.abs(),
            prediction_delta.square(),
            (prediction_delta.abs() > value_clip).to(dtype=torch.float64),
            valid_replay,
        ),
        dim=-1,
    )
    stats.index_add_(0, valid_tasks, rows)
    if torch.distributed.is_initialized():
        reduced_stats = (
            stats.to(collective_device) if collective_device is not None else stats
        )
        torch.distributed.all_reduce(
            reduced_stats,
            op=torch.distributed.ReduceOp.SUM,
            group=group,
        )
        stats = reduced_stats.to(returns.device)

    def metrics_for(row: torch.Tensor, prefix: str) -> dict[str, float]:
        count = row[0]
        if count.item() <= 0:
            return {}
        return_mean = row[1] / count
        return_variance = (row[2] / count - return_mean.square()).clamp_min(0)
        previous_residual_mean = row[3] / count
        previous_residual_variance = (
            row[4] / count - previous_residual_mean.square()
        ).clamp_min(0)
        replay_residual_mean = row[5] / count
        replay_residual_variance = (
            row[6] / count - replay_residual_mean.square()
        ).clamp_min(0)
        previous_ev = (
            1 - previous_residual_variance / return_variance
            if return_variance.item() > 0
            else torch.tensor(float("nan"), device=row.device)
        )
        replay_ev = (
            1 - replay_residual_variance / return_variance
            if return_variance.item() > 0
            else torch.tensor(float("nan"), device=row.device)
        )
        return {
            f"{prefix}/count": float(count.item()),
            f"{prefix}/return_variance": float(return_variance.item()),
            f"{prefix}/explained_variance_behavior": float(previous_ev.item()),
            f"{prefix}/explained_variance_replay": float(replay_ev.item()),
            f"{prefix}/value_bias": float((-replay_residual_mean).item()),
            f"{prefix}/value_mse": float((row[6] / count).item()),
            f"{prefix}/value_prediction_delta": float((row[7] / count).item()),
            f"{prefix}/value_prediction_delta_abs": float((row[8] / count).item()),
            f"{prefix}/value_prediction_delta_rms": float(
                (row[9] / count).sqrt().item()
            ),
            f"{prefix}/value_clip_ratio": float((row[10] / count).item()),
            f"{prefix}/value_prediction_mean": float((row[11] / count).item()),
        }

    metrics = metrics_for(stats.sum(dim=0), "critic/distributed_batch")
    for task_id, row in enumerate(stats):
        metrics.update(metrics_for(row, f"critic/per_task/task_{task_id}"))
    return metrics
