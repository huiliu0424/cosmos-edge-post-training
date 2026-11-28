"""Episode-level binary reward-model metrics."""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence


def _safe_div(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _validate_threshold(threshold: float) -> None:
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be finite and in [0, 1], got {threshold}")


def _validate_labels_scores(
    labels: Sequence[int], scores: Sequence[float]
) -> None:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels and scores must be non-empty and have equal length")
    if any(label not in {0, 1} for label in labels):
        raise ValueError("binary labels must be 0 or 1")
    if any(not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in scores):
        raise ValueError("probability scores must be finite and in [0, 1]")


def binary_metrics(
    labels: Sequence[int], scores: Sequence[float], *, threshold: float = 0.5
) -> dict[str, float | int]:
    """Return both-class F1 so class imbalance cannot hide failure errors."""

    _validate_threshold(threshold)
    _validate_labels_scores(labels, scores)
    predictions = [int(score >= threshold) for score in scores]
    tp = sum(prediction == 1 and label == 1 for prediction, label in zip(predictions, labels, strict=False))
    tn = sum(prediction == 0 and label == 0 for prediction, label in zip(predictions, labels, strict=False))
    fp = sum(prediction == 1 and label == 0 for prediction, label in zip(predictions, labels, strict=False))
    fn = sum(prediction == 0 and label == 1 for prediction, label in zip(predictions, labels, strict=False))
    success_precision = _safe_div(tp, tp + fp)
    success_recall = _safe_div(tp, tp + fn)
    failure_precision = _safe_div(tn, tn + fn)
    failure_recall = _safe_div(tn, tn + fp)
    success_f1 = _safe_div(2 * success_precision * success_recall, success_precision + success_recall)
    failure_f1 = _safe_div(2 * failure_precision * failure_recall, failure_precision + failure_recall)
    return {
        "threshold": float(threshold),
        "count": len(labels),
        "accuracy": _safe_div(tp + tn, len(labels)),
        "macro_f1": (success_f1 + failure_f1) / 2,
        "success_f1": success_f1,
        "failure_f1": failure_f1,
        "success_precision": success_precision,
        "success_recall": success_recall,
        "failure_precision": failure_precision,
        "failure_recall": failure_recall,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def metrics_with_tasks(
    rows: Sequence[dict[str, int | float]], *, threshold: float = 0.5
) -> dict[str, object]:
    """Compute overall and per-task episode metrics."""

    overall = binary_metrics(
        [int(row["label"]) for row in rows],
        [float(row["score"]) for row in rows],
        threshold=threshold,
    )
    by_task: dict[int, list[dict[str, int | float]]] = defaultdict(list)
    for row in rows:
        by_task[int(row["task_id"])].append(row)
    per_task = {
        str(task_id): binary_metrics(
            [int(row["label"]) for row in task_rows],
            [float(row["score"]) for row in task_rows],
            threshold=threshold,
        )
        for task_id, task_rows in sorted(by_task.items())
    }
    return {"overall": overall, "per_task": per_task}


def running_top_k_mean_rows(
    rows: Sequence[dict[str, int | float]],
    *,
    top_k: int,
) -> tuple[
    list[dict[str, int | float]],
    list[dict[str, int | float]],
]:
    """Build an online running-top-k trace and its final episode scores."""

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    grouped: dict[int, list[dict[str, int | float]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["episode_index"])].append(row)
    if not grouped:
        raise ValueError("window rows must be non-empty")

    trace: list[dict[str, int | float]] = []
    episodes: list[dict[str, int | float]] = []
    for episode_index, episode_rows in sorted(grouped.items()):
        episode_rows.sort(key=lambda row: int(row["end_exclusive"]))
        if len(episode_rows) < top_k:
            raise ValueError(
                f"episode {episode_index} has fewer than top_k={top_k} windows"
            )
        labels = {int(row["label"]) for row in episode_rows}
        tasks = {int(row["task_id"]) for row in episode_rows}
        first_successes = {
            int(row["first_success_exclusive"]) for row in episode_rows
        }
        if len(labels) != 1 or len(tasks) != 1 or len(first_successes) != 1:
            raise ValueError("inconsistent episode metadata in window rows")
        top_scores: list[float] = []
        final_row: dict[str, int | float] | None = None
        for row in episode_rows:
            score = float(row["score"])
            _validate_labels_scores([int(row["label"])], [score])
            top_scores.append(score)
            top_scores.sort(reverse=True)
            del top_scores[top_k:]
            if len(top_scores) < top_k:
                continue
            aggregate_score = sum(top_scores) / top_k
            final_row = {
                **row,
                "raw_window_score": score,
                "score": aggregate_score,
                "episode_aggregator": "running_top_k_mean",
                "episode_aggregator_k": top_k,
            }
            trace.append(final_row)
        assert final_row is not None
        episodes.append(
            {
                "episode_index": episode_index,
                "task_id": int(final_row["task_id"]),
                "label": int(final_row["label"]),
                "score": float(final_row["score"]),
                "best_end_exclusive": int(final_row["end_exclusive"]),
                "episode_aggregator": "running_top_k_mean",
                "episode_aggregator_k": top_k,
            }
        )
    return episodes, trace


def best_episode_macro_f1_threshold(
    rows: Sequence[dict[str, int | float]],
) -> dict[str, object]:
    """Select the exact episode threshold with the best tuned-set macro-F1."""

    labels = [int(row["label"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    _validate_labels_scores(labels, scores)
    candidates = sorted({0.0, 1.0, *scores})
    selected = max(
        (binary_metrics(labels, scores, threshold=value) for value in candidates),
        key=lambda metrics: (
            float(metrics["macro_f1"]),
            float(metrics["failure_f1"]),
            float(metrics["accuracy"]),
            float(metrics["threshold"]),
        ),
    )
    return {
        "selection": (
            "exact_tuned_set_max_episode_macro_f1_"
            "ties_failure_f1_accuracy_higher_threshold"
        ),
        "candidate_count": len(candidates),
        "metrics": selected,
    }


def sparse_reward_metrics(
    rows: Sequence[dict[str, int | float]],
    *,
    threshold: float,
    reward_delivery_stride: int = 1,
) -> dict[str, object]:
    """Measure first-fire correctness at the actual reward-delivery boundary."""

    _validate_threshold(threshold)
    if (
        not isinstance(reward_delivery_stride, int)
        or isinstance(reward_delivery_stride, bool)
        or reward_delivery_stride <= 0
    ):
        raise ValueError("reward_delivery_stride must be a positive integer")
    _validate_labels_scores(
        [int(row["label"]) for row in rows],
        [float(row["score"]) for row in rows],
    )

    grouped: dict[int, list[dict[str, int | float]]] = defaultdict(list)
    for row in rows:
        grouped[int(row["episode_index"])].append(row)
    correct_events = 0
    false_events = 0
    success_episodes = 0
    premature_success_episodes = 0
    failure_trigger_episodes = 0
    missed_success_episodes = 0
    delays: list[int] = []
    for episode_rows in grouped.values():
        episode_rows.sort(key=lambda row: int(row["end_exclusive"]))
        labels = {int(row["label"]) for row in episode_rows}
        first_successes = {
            int(row["first_success_exclusive"]) for row in episode_rows
        }
        if len(labels) != 1 or len(first_successes) != 1:
            raise ValueError("inconsistent episode metadata in window rows")
        label = labels.pop()
        first_success = first_successes.pop()
        fires = [
            int(row["end_exclusive"])
            for row in episode_rows
            if float(row["score"]) >= threshold
        ]
        first_fire = min(fires) if fires else None
        delivered_fire = (
            None
            if first_fire is None
            else (
                (first_fire + reward_delivery_stride - 1)
                // reward_delivery_stride
                * reward_delivery_stride
            )
        )
        if label == 1:
            success_episodes += 1
            if first_success < 0:
                raise ValueError("successful episode has no first success")
            if delivered_fire is None:
                missed_success_episodes += 1
            elif delivered_fire < first_success:
                premature_success_episodes += 1
                false_events += 1
            else:
                correct_events += 1
                delays.append(delivered_fire - first_success)
        elif delivered_fire is not None:
            failure_trigger_episodes += 1
            false_events += 1
    precision = _safe_div(correct_events, correct_events + false_events)
    recall = _safe_div(correct_events, success_episodes)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    window_metrics = binary_metrics(
        [int(row["window_label"]) for row in rows],
        [float(row["score"]) for row in rows],
        threshold=threshold,
    )
    return {
        "threshold": float(threshold),
        "reward_delivery_stride": reward_delivery_stride,
        "reward_events": correct_events + false_events,
        "correct_reward_events": correct_events,
        "false_reward_events": false_events,
        "sparse_precision": precision,
        "sparse_recall": recall,
        "sparse_f1": f1,
        "success_episodes": success_episodes,
        "premature_success_episodes": premature_success_episodes,
        "failure_trigger_episodes": failure_trigger_episodes,
        "missed_success_episodes": missed_success_episodes,
        "first_fire_delay_frames_mean": (
            float(statistics.mean(delays)) if delays else None
        ),
        "first_fire_delay_frames_median": (
            float(statistics.median(delays)) if delays else None
        ),
        "window_metrics": window_metrics,
    }


def sparse_reward_metrics_with_tasks(
    rows: Sequence[dict[str, int | float]],
    *,
    threshold: float,
    reward_delivery_stride: int = 1,
) -> dict[str, object]:
    """Return overall and per-task temporal sparse-reward diagnostics."""

    by_task: dict[int, list[dict[str, int | float]]] = defaultdict(list)
    for row in rows:
        by_task[int(row["task_id"])].append(row)
    return {
        "overall": sparse_reward_metrics(
            rows,
            threshold=threshold,
            reward_delivery_stride=reward_delivery_stride,
        ),
        "per_task": {
            str(task_id): sparse_reward_metrics(
                task_rows,
                threshold=threshold,
                reward_delivery_stride=reward_delivery_stride,
            )
            for task_id, task_rows in sorted(by_task.items())
        },
    }


def best_sparse_f1_threshold(
    rows: Sequence[dict[str, int | float]],
    *,
    reward_delivery_stride: int = 1,
) -> dict[str, object]:
    """Select the exact threshold maximizing first-fire sparse reward F1."""

    if (
        not isinstance(reward_delivery_stride, int)
        or isinstance(reward_delivery_stride, bool)
        or reward_delivery_stride <= 0
    ):
        raise ValueError("reward_delivery_stride must be a positive integer")
    _validate_labels_scores(
        [int(row["label"]) for row in rows],
        [float(row["score"]) for row in rows],
    )
    episode_rows = aggregate_window_scores(rows)
    metadata: dict[int, tuple[int, int]] = {}
    for row in rows:
        episode_index = int(row["episode_index"])
        value = (int(row["label"]), int(row["first_success_exclusive"]))
        if episode_index in metadata and metadata[episode_index] != value:
            raise ValueError("inconsistent episode metadata in window rows")
        metadata[episode_index] = value
        if value[0] == 1 and value[1] < 0:
            raise ValueError("successful episode has no first success")

    def event_kind(episode_index: int, first_fire: int | None) -> str:
        label, first_success = metadata[episode_index]
        if first_fire is None:
            return "miss" if label == 1 else "none"
        delivered_fire = (
            (first_fire + reward_delivery_stride - 1)
            // reward_delivery_stride
            * reward_delivery_stride
        )
        if label == 0 or delivered_fire < first_success:
            return "false"
        return "correct"

    success_count = sum(label == 1 for label, _ in metadata.values())
    correct_events = 0
    false_events = 0
    first_fires: dict[int, int] = {}
    best_key: tuple[float, float, float, float, float] | None = None
    best_threshold: float | None = None
    episode_labels = [int(row["label"]) for row in episode_rows]
    episode_scores = [float(row["score"]) for row in episode_rows]

    def consider(threshold: float) -> None:
        nonlocal best_key, best_threshold
        precision = _safe_div(correct_events, correct_events + false_events)
        recall = _safe_div(correct_events, success_count)
        sparse_f1 = _safe_div(2 * precision * recall, precision + recall)
        episode_metrics = binary_metrics(
            episode_labels,
            episode_scores,
            threshold=threshold,
        )
        key = (
            sparse_f1,
            precision,
            float(episode_metrics["macro_f1"]),
            float(episode_metrics["failure_f1"]),
            threshold,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold

    ordered_rows = sorted(
        rows,
        key=lambda row: float(row["score"]),
        reverse=True,
    )
    if float(ordered_rows[0]["score"]) < 1.0:
        consider(1.0)
    cursor = 0
    while cursor < len(ordered_rows):
        threshold = float(ordered_rows[cursor]["score"])
        end = cursor + 1
        while (
            end < len(ordered_rows)
            and float(ordered_rows[end]["score"]) == threshold
        ):
            end += 1
        changed: dict[int, int] = {}
        for row in ordered_rows[cursor:end]:
            episode_index = int(row["episode_index"])
            window_end = int(row["end_exclusive"])
            changed[episode_index] = min(
                window_end,
                changed.get(episode_index, window_end),
            )
        for episode_index, new_end in changed.items():
            old_fire = first_fires.get(episode_index)
            old_kind = event_kind(episode_index, old_fire)
            first_fires[episode_index] = (
                new_end if old_fire is None else min(old_fire, new_end)
            )
            new_kind = event_kind(episode_index, first_fires[episode_index])
            if old_kind == "correct":
                correct_events -= 1
            elif old_kind == "false":
                false_events -= 1
            if new_kind == "correct":
                correct_events += 1
            elif new_kind == "false":
                false_events += 1
        consider(threshold)
        cursor = end
    if float(ordered_rows[-1]["score"]) > 0.0:
        consider(0.0)

    assert best_threshold is not None
    selected = sparse_reward_metrics(
        rows,
        threshold=best_threshold,
        reward_delivery_stride=reward_delivery_stride,
    )
    selected["episode_metrics"] = metrics_with_tasks(
        episode_rows,
        threshold=best_threshold,
    )
    return {
        "selection": (
            "exact_tuned_set_max_first_fire_sparse_f1_"
            "ties_sparse_precision_episode_macro_f1_failure_f1_higher_threshold"
        ),
        "candidate_count": len(
            {0.0, 1.0, *(float(row["score"]) for row in rows)}
        ),
        "metrics": selected,
    }


def conservative_sparse_threshold(
    rows: Sequence[dict[str, int | float]],
    *,
    minimum_precision: float = 0.95,
    minimum_correct_events: int = 20,
    reward_delivery_stride: int = 1,
) -> dict[str, object]:
    """Maximize sparse recall subject to empirical precision and support floors."""

    if not 0.0 < minimum_precision <= 1.0:
        raise ValueError("minimum_precision must be in (0, 1]")
    if minimum_correct_events <= 0:
        raise ValueError("minimum_correct_events must be positive")

    if (
        not isinstance(reward_delivery_stride, int)
        or isinstance(reward_delivery_stride, bool)
        or reward_delivery_stride <= 0
    ):
        raise ValueError("reward_delivery_stride must be a positive integer")
    labels = [int(row["label"]) for row in rows]
    scores = [float(row["score"]) for row in rows]
    _validate_labels_scores(labels, scores)
    episode_rows = aggregate_window_scores(rows)
    metadata: dict[int, tuple[int, int]] = {}
    for row in rows:
        episode_index = int(row["episode_index"])
        value = (int(row["label"]), int(row["first_success_exclusive"]))
        if episode_index in metadata and metadata[episode_index] != value:
            raise ValueError("inconsistent episode metadata in window rows")
        metadata[episode_index] = value
        if value[0] == 1 and value[1] < 0:
            raise ValueError("successful episode has no first success")

    def event_kind(episode_index: int, first_fire: int | None) -> str:
        label, first_success = metadata[episode_index]
        if first_fire is None:
            return "miss" if label == 1 else "none"
        delivered_fire = (
            (first_fire + reward_delivery_stride - 1)
            // reward_delivery_stride
            * reward_delivery_stride
        )
        if label == 0 or delivered_fire < first_success:
            return "false"
        return "correct"

    success_count = sum(label == 1 for label, _ in metadata.values())
    correct_events = 0
    false_events = 0
    first_fires: dict[int, int] = {}
    best_key: tuple[float, float, float] | None = None
    best_threshold: float | None = None
    ordered_rows = sorted(
        rows,
        key=lambda row: float(row["score"]),
        reverse=True,
    )
    cursor = 0
    while cursor < len(ordered_rows):
        threshold = float(ordered_rows[cursor]["score"])
        end = cursor + 1
        while (
            end < len(ordered_rows)
            and float(ordered_rows[end]["score"]) == threshold
        ):
            end += 1
        changed: dict[int, int] = {}
        for row in ordered_rows[cursor:end]:
            episode_index = int(row["episode_index"])
            window_end = int(row["end_exclusive"])
            changed[episode_index] = min(
                window_end,
                changed.get(episode_index, window_end),
            )
        for episode_index, new_end in changed.items():
            old_fire = first_fires.get(episode_index)
            old_kind = event_kind(episode_index, old_fire)
            first_fires[episode_index] = (
                new_end if old_fire is None else min(old_fire, new_end)
            )
            new_kind = event_kind(episode_index, first_fires[episode_index])
            if old_kind == "correct":
                correct_events -= 1
            elif old_kind == "false":
                false_events -= 1
            if new_kind == "correct":
                correct_events += 1
            elif new_kind == "false":
                false_events += 1

        precision = _safe_div(
            correct_events,
            correct_events + false_events,
        )
        if (
            precision >= minimum_precision
            and correct_events >= minimum_correct_events
        ):
            episode_metrics = binary_metrics(
                [int(row["label"]) for row in episode_rows],
                [float(row["score"]) for row in episode_rows],
                threshold=threshold,
            )
            key = (
                _safe_div(correct_events, success_count),
                float(episode_metrics["macro_f1"]),
                threshold,
            )
            if best_key is None or key > best_key:
                best_key = key
                best_threshold = threshold
        cursor = end

    if best_threshold is None:
        raise ValueError(
            "no threshold reaches empirical sparse first-fire precision "
            f"{minimum_precision} with at least {minimum_correct_events} correct events"
        )
    selected = sparse_reward_metrics(
        rows,
        threshold=best_threshold,
        reward_delivery_stride=reward_delivery_stride,
    )
    selected["episode_metrics"] = metrics_with_tasks(
        episode_rows,
        threshold=best_threshold,
    )
    return selected


def aggregate_window_scores(rows: Iterable[dict[str, int | float]]) -> list[dict[str, int | float]]:
    """Reduce window scores to one max probability per episode."""

    episodes: dict[int, dict[str, int | float]] = {}
    seen_ends: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        episode_index = int(row["episode_index"])
        score = float(row["score"])
        label = int(row["label"])
        if label not in {0, 1}:
            raise ValueError("binary labels must be 0 or 1")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("probability scores must be finite and in [0, 1]")
        end_exclusive = int(row["end_exclusive"])
        if end_exclusive in seen_ends[episode_index]:
            raise ValueError(
                f"duplicate window end {end_exclusive} for episode {episode_index}"
            )
        seen_ends[episode_index].add(end_exclusive)
        if episode_index in episodes:
            existing = episodes[episode_index]
            if (
                int(existing["task_id"]) != int(row["task_id"])
                or int(existing["label"]) != int(row["label"])
            ):
                raise ValueError(
                    f"inconsistent task/label metadata for episode {episode_index}"
                )
        if episode_index not in episodes or score > float(episodes[episode_index]["score"]):
            episodes[episode_index] = {
                "episode_index": episode_index,
                "task_id": int(row["task_id"]),
                "label": int(row["label"]),
                "score": score,
                "best_end_exclusive": end_exclusive,
            }
    return [episodes[index] for index in sorted(episodes)]
