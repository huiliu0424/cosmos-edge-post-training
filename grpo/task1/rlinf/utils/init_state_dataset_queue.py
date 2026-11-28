from __future__ import annotations

import copy
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class InitStateQueueEntry:
    task_id: int
    init_state_id: int
    shuffle_round: int

    def global_reset_state_id(self, states_per_task: int) -> int:
        return self.task_id * states_per_task + self.init_state_id


class SeededInitStateDatasetQueue:
    """Persistent shuffled-epoch queue over a fixed task/init-state dataset."""

    SCHEMA_VERSION = 2

    def __init__(
        self,
        *,
        num_tasks: int,
        states_per_task: int,
        seed: int,
        active_task_ids: Iterable[int] | None = None,
    ) -> None:
        for name, value in (
            ("num_tasks", num_tasks),
            ("states_per_task", states_per_task),
            ("seed", seed),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
        if num_tasks <= 0 or states_per_task <= 0 or seed < 0:
            raise ValueError(
                "num_tasks and states_per_task must be positive and seed nonnegative"
            )

        self.num_tasks = num_tasks
        self.states_per_task = states_per_task
        self.seed = seed
        if active_task_ids is None:
            normalized_task_ids = tuple(range(num_tasks))
        else:
            if isinstance(active_task_ids, (str, bytes)):
                raise TypeError("active_task_ids must be an iterable of integers")
            try:
                normalized_task_ids = tuple(active_task_ids)
            except TypeError as error:
                raise TypeError(
                    "active_task_ids must be an iterable of integers"
                ) from error
            if not normalized_task_ids:
                raise ValueError("active_task_ids must not be empty")
            if any(
                isinstance(task_id, bool) or not isinstance(task_id, int)
                for task_id in normalized_task_ids
            ):
                raise TypeError("active_task_ids must contain integers")
            if len(set(normalized_task_ids)) != len(normalized_task_ids):
                raise ValueError("active_task_ids must not contain duplicates")
            if any(
                not 0 <= task_id < num_tasks for task_id in normalized_task_ids
            ):
                raise ValueError("active_task_ids contains an out-of-range task ID")
        self.active_task_ids = normalized_task_ids
        self._rng = np.random.default_rng(seed)
        self._shuffle_round = 0
        self._queue: deque[InitStateQueueEntry] = deque()
        self._append_shuffled_round()

    @property
    def dataset_size(self) -> int:
        return len(self.active_task_ids) * self.states_per_task

    @property
    def shuffle_round(self) -> int:
        return self._shuffle_round

    @property
    def remaining(self) -> int:
        return len(self._queue)

    def _append_shuffled_round(
        self, *, defer_global_ids: set[int] | None = None
    ) -> None:
        if self._queue:
            raise RuntimeError(
                "a new shuffle round may only be added to an empty queue"
            )
        global_ids = np.concatenate(
            [
                np.arange(
                    task_id * self.states_per_task,
                    (task_id + 1) * self.states_per_task,
                    dtype=np.int64,
                )
                for task_id in self.active_task_ids
            ]
        )
        self._rng.shuffle(global_ids)
        if defer_global_ids:
            keep = np.asarray(
                [int(value) not in defer_global_ids for value in global_ids],
                dtype=bool,
            )
            global_ids = np.concatenate((global_ids[keep], global_ids[~keep]))
        self._shuffle_round += 1
        self._queue.extend(
            InitStateQueueEntry(
                task_id=int(global_id) // self.states_per_task,
                init_state_id=int(global_id) % self.states_per_task,
                shuffle_round=self._shuffle_round,
            )
            for global_id in global_ids
        )

    def take(self, count: int) -> tuple[InitStateQueueEntry, ...]:
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("queue take count must be a positive integer")
        selected = []
        while len(selected) < count:
            if not self._queue:
                self._append_shuffled_round()
            take_now = min(count - len(selected), len(self._queue))
            selected.extend(self._queue.popleft() for _ in range(take_now))
        return tuple(selected)

    def take_unique(self, count: int) -> tuple[InitStateQueueEntry, ...]:
        """Take one FIFO batch while deferring duplicate state identities."""
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("queue take count must be a positive integer")
        if count > self.dataset_size:
            raise ValueError("unique queue take cannot exceed the dataset size")

        selected = []
        selected_ids = set()
        while len(selected) < count:
            if not self._queue:
                self._append_shuffled_round(defer_global_ids=selected_ids)
            entry = self._queue.popleft()
            global_id = entry.global_reset_state_id(self.states_per_task)
            if global_id in selected_ids:
                raise RuntimeError("unique queue construction produced a duplicate")
            selected.append(entry)
            selected_ids.add(global_id)
        return tuple(selected)

    def put_front(self, entries: Iterable[InitStateQueueEntry]) -> None:
        normalized = tuple(entries)
        for entry in normalized:
            self._validate_entry(entry)
        self._queue.extendleft(reversed(normalized))

    def entries(self) -> tuple[InitStateQueueEntry, ...]:
        return tuple(self._queue)

    def _validate_entry(self, entry: InitStateQueueEntry) -> None:
        if not isinstance(entry, InitStateQueueEntry):
            raise TypeError("queue entries must be InitStateQueueEntry values")
        if not 0 <= entry.task_id < self.num_tasks:
            raise ValueError(f"queue task_id is out of range: {entry.task_id}")
        if entry.task_id not in self.active_task_ids:
            raise ValueError(f"queue task_id is not active: {entry.task_id}")
        if not 0 <= entry.init_state_id < self.states_per_task:
            raise ValueError(
                f"queue init_state_id is out of range: {entry.init_state_id}"
            )
        if not 1 <= entry.shuffle_round <= self._shuffle_round:
            raise ValueError(
                f"queue shuffle_round is out of range: {entry.shuffle_round}"
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.SCHEMA_VERSION,
            "num_tasks": self.num_tasks,
            "states_per_task": self.states_per_task,
            "seed": self.seed,
            "active_task_ids": list(self.active_task_ids),
            "shuffle_round": self._shuffle_round,
            "queue": [asdict(entry) for entry in self._queue],
            "rng_state": copy.deepcopy(self._rng.bit_generator.state),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise TypeError("queue checkpoint must be a dictionary")
        schema_version = state.get("schema_version")
        required = {
            "schema_version",
            "num_tasks",
            "states_per_task",
            "seed",
            "shuffle_round",
            "queue",
            "rng_state",
        }
        if schema_version == self.SCHEMA_VERSION:
            required.add("active_task_ids")
        if set(state) != required:
            raise ValueError(
                "queue checkpoint fields do not match the current schema: "
                f"{sorted(state)}"
            )
        if type(schema_version) is not int or schema_version not in {
            1,
            self.SCHEMA_VERSION,
        }:
            raise ValueError("unsupported init-state queue checkpoint schema")
        if schema_version == 1:
            if self.active_task_ids != tuple(range(self.num_tasks)):
                raise ValueError(
                    "legacy init-state queue checkpoints require all tasks active"
                )
        else:
            checkpoint_task_ids = state["active_task_ids"]
            if not isinstance(checkpoint_task_ids, list) or any(
                isinstance(task_id, bool) or not isinstance(task_id, int)
                for task_id in checkpoint_task_ids
            ):
                raise ValueError(
                    "queue checkpoint active_task_ids must be a list of integers"
                )
            if tuple(checkpoint_task_ids) != self.active_task_ids:
                raise ValueError(
                    "queue checkpoint active_task_ids do not match the configured tasks"
                )
        for field, expected in (
            ("num_tasks", self.num_tasks),
            ("states_per_task", self.states_per_task),
            ("seed", self.seed),
        ):
            if state[field] != expected:
                raise ValueError(
                    f"queue checkpoint {field}={state[field]!r}, expected {expected!r}"
                )
        shuffle_round = state["shuffle_round"]
        if (
            isinstance(shuffle_round, bool)
            or not isinstance(shuffle_round, int)
            or shuffle_round < 1
        ):
            raise ValueError("queue checkpoint has an invalid shuffle_round")

        raw_queue = state["queue"]
        if not isinstance(raw_queue, list):
            raise ValueError("queue checkpoint queue must be a list")
        entries = []
        for raw_entry in raw_queue:
            if not isinstance(raw_entry, dict) or set(raw_entry) != {
                "task_id",
                "init_state_id",
                "shuffle_round",
            }:
                raise ValueError("queue checkpoint contains a malformed entry")
            try:
                entry = InitStateQueueEntry(**raw_entry)
            except TypeError as error:
                raise ValueError(
                    "queue checkpoint contains a malformed entry"
                ) from error
            entries.append(entry)

        rng = np.random.default_rng()
        try:
            rng.bit_generator.state = copy.deepcopy(state["rng_state"])
        except (TypeError, ValueError) as error:
            raise ValueError("queue checkpoint has an invalid RNG state") from error

        self._shuffle_round = shuffle_round
        self._queue = deque()
        for entry in entries:
            self._validate_entry(entry)
            self._queue.append(entry)
        self._rng = rng
