from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class RewardGroupSelection:
    means: torch.Tensor
    eligible: torch.Tensor
    rejected_low: torch.Tensor
    rejected_high: torch.Tensor


TrajectorySource = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class RewardGroupDiagnostics:
    success_counts: torch.Tensor
    task_ids: torch.Tensor
    reset_state_ids: torch.Tensor
    source_ids: tuple[tuple[TrajectorySource, ...], ...]


_SOURCE_METADATA_FIELDS = (
    "rollout_attempt",
    "env_worker_rank",
    "pipeline_stage",
    "rollout_epoch",
    "env_lane",
)


def get_retained_trajectory_batch_size(cfg: Any) -> int:
    """Return the retained rollout target independently of actor train batch size."""
    value = cfg.algorithm.get(
        "retained_trajectory_batch_size", cfg.actor.global_batch_size
    )
    if type(value) is not int or value <= 0:
        raise ValueError("retained_trajectory_batch_size must be a positive integer")
    return value


def _constant_trajectory_values(
    value: torch.Tensor, *, batch_size: int, name: str
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a tensor")
    if value.ndim < 2 or value.shape[1] != batch_size:
        raise ValueError(f"{name} must use dimension 1 as the trajectory dimension")
    flattened = value.transpose(0, 1).reshape(batch_size, -1)
    first = flattened[:, 0]
    if not torch.equal(flattened, first[:, None].expand_as(flattened)):
        raise ValueError(f"{name} changes within a trajectory")
    if first.is_floating_point() and not torch.equal(first, first.round()):
        raise ValueError(f"{name} must contain integer values")
    return first.long().cpu()


def diagnose_reward_groups(
    batch: dict[str, Any],
    selection: RewardGroupSelection,
    *,
    group_size: int,
    success_source: str = "terminations",
) -> RewardGroupDiagnostics:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    versions = batch.get("versions")
    metadata = batch.get("group_diagnostics")
    if not isinstance(versions, torch.Tensor):
        raise ValueError("direct group diagnostics require policy versions")
    if not isinstance(metadata, dict):
        raise ValueError("direct group diagnostics require source metadata")

    batch_size = batch["rewards"].shape[1]
    if batch_size % group_size:
        raise ValueError("trajectory batch must contain complete groups")
    group_count = batch_size // group_size
    if selection.eligible.numel() != group_count:
        raise ValueError("reward selection does not match diagnostic groups")
    if success_source == "terminations":
        terminations = batch.get("terminations")
        if not isinstance(terminations, torch.Tensor):
            raise ValueError("direct group diagnostics require terminations")
        if terminations.ndim < 2 or terminations.shape[1] != batch_size:
            raise ValueError(
                "terminations must use dimension 1 as the trajectory dimension"
            )
        successes = (
            terminations.transpose(0, 1)
            .reshape(batch_size, -1)
            .bool()
            .any(dim=1)
        )
    elif success_source in {"positive_rewards", "terminal_reward_equals_5"}:
        rewards = batch["rewards"]
        if batch.get("loss_mask") is not None:
            rewards = rewards * batch["loss_mask"]
        flattened = rewards.transpose(0, 1).reshape(batch_size, -1)
        if success_source == "terminal_reward_equals_5":
            if not torch.isfinite(flattened).all() or not torch.all(
                (flattened == 0.0) | (flattened == 5.0)
            ):
                raise ValueError("Task2 direct rewards must be terminal binary 0/5")
            successes = (flattened == 5.0).any(dim=1)
        else:
            successes = flattened.sum(dim=1) > 0
    else:
        raise ValueError(f"unsupported group diagnostic success source: {success_source}")
    success_counts = successes.reshape(group_count, group_size).sum(dim=1).long()
    expected_eligible = (success_counts > 0) & (success_counts < group_size)
    expected_low = success_counts == 0
    expected_high = success_counts == group_size
    if not (
        torch.equal(selection.eligible.cpu(), expected_eligible.cpu())
        and torch.equal(selection.rejected_low.cpu(), expected_low.cpu())
        and torch.equal(selection.rejected_high.cpu(), expected_high.cpu())
    ):
        raise ValueError("direct success counts disagree with reward bounds")

    task_values = _constant_trajectory_values(
        metadata.get("task_id"), batch_size=batch_size, name="task_id"
    )
    reset_values = _constant_trajectory_values(
        metadata.get("reset_state_id"),
        batch_size=batch_size,
        name="reset_state_id",
    )
    policy_versions = _constant_trajectory_values(
        versions, batch_size=batch_size, name="policy_version"
    )
    source_values = [
        _constant_trajectory_values(
            metadata.get(name), batch_size=batch_size, name=name
        )
        for name in _SOURCE_METADATA_FIELDS
    ]

    task_groups = task_values.reshape(group_count, group_size)
    if (task_groups != task_groups[:, :1]).any():
        raise ValueError("a reward group contains more than one task")
    reset_groups = reset_values.reshape(group_count, group_size)
    if (reset_groups != reset_groups[:, :1]).any():
        raise ValueError("a reward group contains more than one reset state")
    version_groups = policy_versions.reshape(group_count, group_size)
    if (version_groups != version_groups[:, :1]).any():
        raise ValueError("a reward group crosses policy versions")

    trajectory_sources = tuple(
        tuple(int(values[index].item()) for values in (policy_versions, *source_values))
        for index in range(batch_size)
    )
    if len(set(trajectory_sources)) != batch_size:
        raise ValueError("duplicate trajectory source in candidate batch")
    source_ids = tuple(
        tuple(trajectory_sources[start : start + group_size])
        for start in range(0, batch_size, group_size)
    )
    for group_sources in source_ids:
        attempts = {source[1] for source in group_sources}
        if len(attempts) != 1:
            raise ValueError("a reward group crosses rollout attempts")

    return RewardGroupDiagnostics(
        success_counts=success_counts.cpu(),
        task_ids=task_groups[:, 0].cpu(),
        reset_state_ids=reset_groups[:, 0].cpu(),
        source_ids=source_ids,
    )


def classify_reward_groups(
    batch: dict[str, Any],
    group_size: int,
    lower: float,
    upper: float,
) -> RewardGroupSelection:
    if group_size <= 0:
        raise ValueError("group_size must be positive")
    if lower > upper:
        raise ValueError("reward lower bound must not exceed upper bound")

    rewards = batch["rewards"]
    if rewards.ndim < 2:
        raise ValueError("rewards must include step and trajectory dimensions")
    if batch.get("loss_mask") is not None:
        rewards = rewards * batch["loss_mask"]

    batch_size = rewards.shape[1]
    if batch_size % group_size:
        raise ValueError(
            f"trajectory batch {batch_size} is not divisible by group size {group_size}"
        )

    totals = rewards.transpose(0, 1).reshape(batch_size, -1).sum(dim=-1)
    means = totals.reshape(-1, group_size).mean(dim=1)
    return RewardGroupSelection(
        means=means,
        eligible=(means >= lower) & (means <= upper),
        rejected_low=means < lower,
        rejected_high=means > upper,
    )


def _index_nested_trajectory_dim(
    value: Any, indices: torch.Tensor, batch_size: int
) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return {
            key: _index_nested_trajectory_dim(item, indices, batch_size)
            for key, item in value.items()
        }
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"unsupported rollout batch value: {type(value).__name__}")
    if value.ndim < 2 or value.shape[1] != batch_size:
        raise ValueError(
            "all rollout tensors must use dimension 1 as the trajectory dimension"
        )
    return value.index_select(1, indices.to(value.device))


def select_trajectory_groups(
    batch: dict[str, Any], group_mask: torch.Tensor, group_size: int
) -> dict[str, Any]:
    if group_mask.ndim != 1 or group_mask.dtype != torch.bool:
        raise ValueError("group_mask must be a one-dimensional bool tensor")
    if group_size <= 0:
        raise ValueError("group_size must be positive")

    batch_size = batch["rewards"].shape[1]
    if batch_size != group_mask.numel() * group_size:
        raise ValueError("group mask does not match rollout trajectory count")

    group_ids = torch.nonzero(group_mask, as_tuple=False).flatten()
    offsets = torch.arange(group_size, device=group_ids.device)
    indices = (group_ids[:, None] * group_size + offsets).reshape(-1)
    return _index_nested_trajectory_dim(batch, indices, batch_size)


def _concat_nested_trajectory_dim(left: Any, right: Any) -> Any:
    if left is None and right is None:
        return None
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            raise ValueError("rollout batches must have identical keys")
        return {
            key: _concat_nested_trajectory_dim(left[key], right[key]) for key in left
        }
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.cat((left, right), dim=1)
    raise TypeError("rollout batch structures do not match")


class NodeGroupRefillPool:
    def __init__(
        self,
        group_size: int,
        target_groups: int,
        *,
        discard_suffix_after_completion: bool = False,
    ):
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if target_groups <= 0:
            raise ValueError("target_groups must be positive")
        self.group_size = group_size
        self.target_groups = target_groups
        self.discard_suffix_after_completion = discard_suffix_after_completion
        self.reset()

    def reset(self) -> None:
        self.batch: dict[str, Any] | None = None
        self._candidate_groups = 0
        self._eligible_groups = 0
        self._rejected_low_groups = 0
        self._rejected_high_groups = 0
        self._retained_groups = 0
        self._overflow_groups = 0
        self._diagnostics_mode: bool | None = None
        self._seen_candidate_sources: set[TrajectorySource] = set()
        self._retained_sources: list[TrajectorySource] = []
        self._group_success_histogram = [0] * (self.group_size + 1)
        self._task_histogram: dict[str, dict[str, int]] = {}
        self._attempt_histogram: dict[str, dict[str, Any]] = {}
        self._completion_group: dict[str, Any] | None = None

    @property
    def complete(self) -> bool:
        return self._retained_groups == self.target_groups

    def add(
        self,
        source_rank: int,
        batch: dict[str, Any],
        selection: RewardGroupSelection,
        diagnostics: RewardGroupDiagnostics | None = None,
    ) -> dict[str, Any]:
        return self.add_attempt(
            {source_rank: (batch, selection, diagnostics)},
            priority_task_ids=(),
        )

    def add_attempt(
        self,
        contributions: dict[
            int,
            tuple[
                dict[str, Any],
                RewardGroupSelection,
                RewardGroupDiagnostics | None,
            ],
        ],
        *,
        priority_task_ids: tuple[int, ...] = (),
    ) -> dict[str, Any]:
        if not contributions:
            raise ValueError("node refill attempt must contain contributions")
        if any(
            type(task_id) is not int or task_id < 0 for task_id in priority_task_ids
        ):
            raise ValueError("priority task IDs must be non-negative integers")
        if len(set(priority_task_ids)) != len(priority_task_ids):
            raise ValueError("priority task IDs must be unique")
        if self.discard_suffix_after_completion and priority_task_ids:
            raise ValueError("FIFO refill cannot prioritize tasks")

        normalized = []
        diagnostics_modes = set()
        candidate_sources: list[TrajectorySource] = []
        attempt_ids = set()
        fifo_order_keys: dict[tuple[int, int], tuple[int, int, int, int]] = {}
        for source_rank in sorted(contributions):
            if type(source_rank) is not int or source_rank < 0:
                raise ValueError("source_rank must be a non-negative integer")
            payload = contributions[source_rank]
            if not isinstance(payload, tuple) or len(payload) != 3:
                raise TypeError(
                    "node refill contribution must contain batch, selection, diagnostics"
                )
            batch, selection, diagnostics = payload
            candidate_groups = selection.eligible.numel()
            if (
                selection.means.numel() != candidate_groups
                or selection.rejected_low.numel() != candidate_groups
                or selection.rejected_high.numel() != candidate_groups
            ):
                raise ValueError(
                    "reward group selection tensors must have equal lengths"
                )
            if batch["rewards"].shape[1] != candidate_groups * self.group_size:
                raise ValueError("reward selection does not match rollout batch")

            diagnostics_modes.add(diagnostics is not None)
            if diagnostics is not None:
                if (
                    diagnostics.success_counts.numel() != candidate_groups
                    or diagnostics.task_ids.numel() != candidate_groups
                    or len(diagnostics.source_ids) != candidate_groups
                ):
                    raise ValueError("group diagnostics do not match reward selection")
                for group_sources in diagnostics.source_ids:
                    candidate_sources.extend(group_sources)
                    attempt_ids.update(source[1] for source in group_sources)
                if self.discard_suffix_after_completion:
                    for group_id, group_sources in enumerate(diagnostics.source_ids):
                        source_prefix = group_sources[0][:5]
                        if any(source[:5] != source_prefix for source in group_sources):
                            raise ValueError(
                                "FIFO reward group crosses source schedule entries"
                            )
                        if tuple(source[5] for source in group_sources) != tuple(
                            range(self.group_size)
                        ):
                            raise ValueError(
                                "FIFO reward group must contain every environment lane"
                            )
                        if source_prefix[3] != 0:
                            raise ValueError(
                                "FIFO refill requires a single pipeline stage"
                            )
                        fifo_order_keys[(source_rank, group_id)] = (
                            source_prefix[1],
                            source_prefix[2],
                            source_prefix[3],
                            source_prefix[4],
                        )
            normalized.append((source_rank, batch, selection, diagnostics))

        if len(diagnostics_modes) != 1:
            raise ValueError("node refill diagnostics must be present on every add")
        diagnostics_mode = diagnostics_modes.pop()
        if priority_task_ids and not diagnostics_mode:
            raise ValueError("priority task selection requires group diagnostics")
        if self._diagnostics_mode is None:
            self._diagnostics_mode = diagnostics_mode
        elif self._diagnostics_mode != diagnostics_mode:
            raise ValueError("node refill diagnostics must be present on every add")

        attempt_key = None
        if diagnostics_mode:
            if len(attempt_ids) != 1:
                raise ValueError("node refill contribution set must use one attempt")
            attempt_key = str(next(iter(attempt_ids)))
            if len(set(candidate_sources)) != len(candidate_sources):
                raise ValueError("duplicate trajectory source in candidate batch")
            duplicate = self._seen_candidate_sources.intersection(candidate_sources)
            if duplicate:
                raise ValueError(
                    f"duplicate trajectory source across refill: {min(duplicate)}"
                )

        eligible_candidates: list[tuple[int, int, int | None]] = []
        by_rank = {}
        for source_rank, batch, selection, diagnostics in normalized:
            by_rank[source_rank] = (batch, selection, diagnostics)
            eligible_ids = (
                torch.nonzero(selection.eligible, as_tuple=False).flatten().tolist()
            )
            for group_id in eligible_ids:
                task_id = (
                    int(diagnostics.task_ids[group_id].item())
                    if diagnostics is not None
                    else None
                )
                eligible_candidates.append((source_rank, group_id, task_id))
        if self.discard_suffix_after_completion:
            if len(set(fifo_order_keys.values())) != len(fifo_order_keys):
                raise ValueError("FIFO refill source schedule entries must be unique")
            eligible_candidates.sort(
                key=lambda candidate: fifo_order_keys[candidate[:2]]
            )

        remaining_groups = self.target_groups - self._retained_groups
        selected: list[tuple[int, int, int | None]] = []
        selected_keys: set[tuple[int, int]] = set()

        def select(candidate: tuple[int, int, int | None]) -> None:
            if len(selected) >= remaining_groups:
                return
            key = candidate[:2]
            if key not in selected_keys:
                selected.append(candidate)
                selected_keys.add(key)

        for priority_task_id in priority_task_ids:
            for candidate in eligible_candidates:
                if candidate[2] == priority_task_id:
                    select(candidate)
                    break

        priority_set = set(priority_task_ids)
        for candidate in eligible_candidates:
            if candidate[2] in priority_set:
                select(candidate)
        for candidate in eligible_candidates:
            if candidate[2] not in priority_set:
                select(candidate)

        selected_by_rank: dict[int, list[int]] = {}
        for source_rank, group_id, _ in selected:
            selected_by_rank.setdefault(source_rank, []).append(group_id)

        cutoff = None
        cutoff_order_key = None
        if self.discard_suffix_after_completion and len(selected) == remaining_groups:
            if not selected:
                raise RuntimeError("refill completed without selecting a group")
            cutoff = selected[-1][:2]
            cutoff_order_key = fifo_order_keys[cutoff]
            cutoff_rank, cutoff_group_id = cutoff
            _, _, cutoff_diagnostics = by_rank[cutoff_rank]
            completion_group: dict[str, Any] = {
                "source_rank": cutoff_rank,
                "group_id": cutoff_group_id,
            }
            if cutoff_diagnostics is not None:
                completion_group.update(
                    {
                        "task_id": int(
                            cutoff_diagnostics.task_ids[cutoff_group_id].item()
                        ),
                        "reset_state_id": int(
                            cutoff_diagnostics.reset_state_ids[cutoff_group_id].item()
                        ),
                        "success_count": int(
                            cutoff_diagnostics.success_counts[cutoff_group_id].item()
                        ),
                        "source_id": list(
                            cutoff_diagnostics.source_ids[cutoff_group_id][0]
                        ),
                    }
                )
            self._completion_group = completion_group

        for source_rank, _, selection, diagnostics in normalized:
            candidate_group_ids = list(range(selection.eligible.numel()))
            if cutoff is not None:
                candidate_group_ids = [
                    group_id
                    for group_id in candidate_group_ids
                    if fifo_order_keys[(source_rank, group_id)] <= cutoff_order_key
                ]
            eligible_ids = (
                torch.nonzero(selection.eligible, as_tuple=False).flatten().tolist()
            )
            candidate_group_set = set(candidate_group_ids)
            eligible_ids = [
                group_id for group_id in eligible_ids if group_id in candidate_group_set
            ]
            retained_ids = selected_by_rank.get(source_rank, [])
            retained_set = set(retained_ids)
            overflow_ids = [
                group_id for group_id in eligible_ids if group_id not in retained_set
            ]
            if diagnostics is not None:
                self._record_group_diagnostics(
                    diagnostics,
                    selection,
                    candidate_ids=candidate_group_ids,
                    retained_ids=retained_ids,
                    overflow_ids=overflow_ids,
                )
            self._candidate_groups += len(candidate_group_ids)
            self._eligible_groups += len(eligible_ids)
            if candidate_group_ids:
                candidate_index = torch.as_tensor(
                    candidate_group_ids,
                    device=selection.eligible.device,
                    dtype=torch.long,
                )
                self._rejected_low_groups += int(
                    selection.rejected_low.index_select(0, candidate_index).sum().item()
                )
                self._rejected_high_groups += int(
                    selection.rejected_high.index_select(0, candidate_index)
                    .sum()
                    .item()
                )
            self._overflow_groups += len(overflow_ids)

        if attempt_key is not None:
            attempt_partition = self._attempt_histogram[attempt_key]
            recorded_priority = attempt_partition.get("priority_task_ids")
            expected_priority = list(priority_task_ids)
            if recorded_priority is not None and recorded_priority != expected_priority:
                raise ValueError("rollout attempt changed priority task IDs")
            attempt_partition["priority_task_ids"] = expected_priority

        for source_rank, group_id, _ in selected:
            batch, selection, _ = by_rank[source_rank]
            retained_mask = torch.zeros_like(selection.eligible)
            retained_mask[group_id] = True
            retained_batch = select_trajectory_groups(
                batch, retained_mask, self.group_size
            )
            self.batch = (
                retained_batch
                if self.batch is None
                else _concat_nested_trajectory_dim(self.batch, retained_batch)
            )
        self._retained_groups += len(selected)

        return self.status()

    @staticmethod
    def _new_partition(group_size: int) -> dict[str, Any]:
        return {
            "candidate_groups": 0,
            "eligible_groups": 0,
            "rejected_low_groups": 0,
            "rejected_high_groups": 0,
            "retained_groups": 0,
            "overflow_groups": 0,
            "groups_all_zero": 0,
            "groups_all_positive": 0,
            "groups_mixed": 0,
            "candidate_trajectories": 0,
            "retained_trajectories": 0,
            "group_success_histogram": {str(k): 0 for k in range(group_size + 1)},
        }

    def _update_partition(
        self,
        partition: dict[str, Any],
        *,
        success_count: int,
        eligible: bool,
        rejected_low: bool,
        rejected_high: bool,
        retained: bool,
        overflow: bool,
    ) -> None:
        partition["candidate_groups"] += 1
        partition["eligible_groups"] += int(eligible)
        partition["rejected_low_groups"] += int(rejected_low)
        partition["rejected_high_groups"] += int(rejected_high)
        partition["retained_groups"] += int(retained)
        partition["overflow_groups"] += int(overflow)
        partition["groups_all_zero"] += int(success_count == 0)
        partition["groups_all_positive"] += int(success_count == self.group_size)
        partition["groups_mixed"] += int(0 < success_count < self.group_size)
        partition["candidate_trajectories"] += self.group_size
        partition["retained_trajectories"] += int(retained) * self.group_size
        partition["group_success_histogram"][str(success_count)] += 1

    def _record_group_diagnostics(
        self,
        diagnostics: RewardGroupDiagnostics,
        selection: RewardGroupSelection,
        *,
        candidate_ids: list[int] | None = None,
        retained_ids: list[int],
        overflow_ids: list[int],
    ) -> None:
        group_count = selection.eligible.numel()
        if diagnostics.success_counts.numel() != group_count:
            raise ValueError("group diagnostics do not match reward selection")
        if diagnostics.task_ids.numel() != group_count:
            raise ValueError("group task diagnostics do not match reward selection")
        if len(diagnostics.source_ids) != group_count:
            raise ValueError("group source diagnostics do not match reward selection")

        candidate_ids = (
            list(range(group_count)) if candidate_ids is None else candidate_ids
        )
        if any(group_id < 0 or group_id >= group_count for group_id in candidate_ids):
            raise ValueError("group diagnostic candidate IDs are out of range")
        candidate_sources = [
            source
            for group_id in candidate_ids
            for source in diagnostics.source_ids[group_id]
        ]
        if len(set(candidate_sources)) != len(candidate_sources):
            raise ValueError("duplicate trajectory source in candidate batch")
        duplicate = self._seen_candidate_sources.intersection(candidate_sources)
        if duplicate:
            raise ValueError(
                f"duplicate trajectory source across refill: {min(duplicate)}"
            )
        self._seen_candidate_sources.update(candidate_sources)

        retained_set = set(retained_ids)
        overflow_set = set(overflow_ids)
        for group_id in candidate_ids:
            success_count = int(diagnostics.success_counts[group_id].item())
            self._group_success_histogram[success_count] += 1
            task_id = str(int(diagnostics.task_ids[group_id].item()))
            task_partition = self._task_histogram.setdefault(
                task_id, self._new_partition(self.group_size)
            )
            group_sources = diagnostics.source_ids[group_id]
            attempt = str(group_sources[0][1])
            attempt_partition = self._attempt_histogram.setdefault(
                attempt, self._new_partition(self.group_size)
            )
            attempt_tasks = attempt_partition.setdefault("task_histogram", {})
            attempt_task_partition = attempt_tasks.setdefault(
                task_id, self._new_partition(self.group_size)
            )
            values = {
                "success_count": success_count,
                "eligible": bool(selection.eligible[group_id].item()),
                "rejected_low": bool(selection.rejected_low[group_id].item()),
                "rejected_high": bool(selection.rejected_high[group_id].item()),
                "retained": group_id in retained_set,
                "overflow": group_id in overflow_set,
            }
            self._update_partition(task_partition, **values)
            self._update_partition(attempt_partition, **values)
            self._update_partition(attempt_task_partition, **values)
            if group_id in retained_set:
                self._retained_sources.extend(group_sources)

    def status(self) -> dict[str, Any]:
        status: dict[str, Any] = {
            "candidate_groups": self._candidate_groups,
            "eligible_groups": self._eligible_groups,
            "rejected_low_groups": self._rejected_low_groups,
            "rejected_high_groups": self._rejected_high_groups,
            "retained_groups": self._retained_groups,
            "overflow_groups": self._overflow_groups,
            "complete": self.complete,
        }
        if self._diagnostics_mode:
            status.update(
                {
                    "group_success_histogram": {
                        str(k): value
                        for k, value in enumerate(self._group_success_histogram)
                    },
                    "groups_all_zero": self._group_success_histogram[0],
                    "groups_all_positive": self._group_success_histogram[
                        self.group_size
                    ],
                    "groups_mixed": sum(
                        self._group_success_histogram[1 : self.group_size]
                    ),
                    "unique_candidate_trajectories": len(self._seen_candidate_sources),
                    "unique_retained_trajectories": len(set(self._retained_sources)),
                    "retained_source_ids": [
                        list(source) for source in self._retained_sources
                    ],
                    "task_histogram": self._task_histogram,
                    "attempt_histogram": self._attempt_histogram,
                }
            )
        if self._completion_group is not None:
            status["completion_group"] = self._completion_group
        return status

    def split(self, num_shards: int) -> list[dict[str, Any]]:
        if not self.complete or self.batch is None:
            raise ValueError("node refill pool is not complete")
        if num_shards <= 0 or self.target_groups % num_shards:
            raise ValueError("target groups must be divisible by the number of shards")

        groups_per_shard = self.target_groups // num_shards
        trajectories_per_shard = groups_per_shard * self.group_size
        batch_size = self.target_groups * self.group_size
        shards = []
        for shard_id in range(num_shards):
            start = shard_id * trajectories_per_shard
            indices = torch.arange(start, start + trajectories_per_shard)
            shards.append(_index_nested_trajectory_dim(self.batch, indices, batch_size))
        return shards
