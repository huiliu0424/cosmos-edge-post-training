"""Threshold-frozen diagnostic aggregations for cached frozen500 RM scores.

This script never selects a threshold or an aggregation.  It reconstructs raw
window scores from the already-published online top-2 trace, evaluates a fixed
set of predeclared terminal/rolling rules at the quarantined deployment
threshold, and reports discrimination/calibration diagnostics only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


DEPLOYMENT_THRESHOLD = 0.8878651559352875


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (
        json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def _write_exclusive(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, value: Any) -> None:
    _write_exclusive(path, _json_bytes(value))


def _quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "min": float(array.min()),
        "q10": float(np.quantile(array, 0.10)),
        "q25": float(np.quantile(array, 0.25)),
        "median": float(np.quantile(array, 0.50)),
        "mean": float(array.mean()),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
        "max": float(array.max()),
        "std": float(array.std()),
    }


def _binary_metrics(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    y_pred = (y_score >= DEPLOYMENT_THRESHOLD).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    accuracy = float((y_true == y_pred).mean())
    return {
        "threshold": DEPLOYMENT_THRESHOLD,
        "count": len(labels),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "success_precision": float(precision[1]),
        "success_recall": float(recall[1]),
        "success_f1": float(f1[1]),
        "failure_precision": float(precision[0]),
        "failure_recall": float(recall[0]),
        "failure_f1": float(f1[0]),
        "macro_f1": float(f1.mean()),
        "micro_f1": accuracy,
        "weighted_f1": float(np.average(f1, weights=support)),
        "auroc": (
            float(roc_auc_score(y_true, y_score))
            if len(set(labels)) == 2
            else None
        ),
        "auprc": (
            float(average_precision_score(y_true, y_score))
            if len(set(labels)) == 2
            else None
        ),
        "score_distribution": {
            "failure": _quantiles(
                [score for label, score in zip(labels, scores) if label == 0]
            ),
            "success": _quantiles(
                [score for label, score in zip(labels, scores) if label == 1]
            ),
        },
    }


def _top_k_mean(scores: Sequence[float], k: int) -> float:
    return statistics.fmean(sorted(scores, reverse=True)[:k])


def _last_k_mean(scores: Sequence[float], k: int) -> float:
    return statistics.fmean(scores[-min(k, len(scores)) :])


def _rolling_k_of_m_score(scores: Sequence[float], *, k: int, m: int) -> float:
    if not 1 <= k <= m:
        raise ValueError("rolling k-of-m requires 1 <= k <= m")
    if len(scores) < m:
        return sorted(scores, reverse=True)[min(k, len(scores)) - 1]
    candidates = []
    for offset in range(0, len(scores) - m + 1):
        window = sorted(scores[offset : offset + m], reverse=True)
        candidates.append(window[k - 1])
    return max(candidates)


def _ema_values(scores: Sequence[float], alpha: float) -> list[float]:
    if not scores:
        return []
    values = [float(scores[0])]
    for score in scores[1:]:
        values.append(alpha * float(score) + (1.0 - alpha) * values[-1])
    return values


def _consecutive_score(scores: Sequence[float], count: int) -> float:
    if len(scores) < count:
        return min(scores)
    return max(
        min(scores[offset : offset + count])
        for offset in range(0, len(scores) - count + 1)
    )


def _reconstruct(trace_path: Path) -> list[dict[str, Any]]:
    payload = json.loads(trace_path.read_text())
    by_episode: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in payload["rows"]:
        by_episode[int(row["episode_index"])].append(row)
    episodes: list[dict[str, Any]] = []
    for episode_index in sorted(by_episode):
        rows = sorted(by_episode[episode_index], key=lambda row: int(row["end_exclusive"]))
        if len(rows) < 1 or int(rows[0]["end_exclusive"]) != 68:
            raise ValueError(f"episode {episode_index}: top-2 trace prefix changed")
        second = float(rows[0]["raw_window_score"])
        first = 2.0 * float(rows[0]["score"]) - second
        scores = [first] + [float(row["raw_window_score"]) for row in rows]
        ends = [64] + [int(row["end_exclusive"]) for row in rows]
        expected = list(range(64, int(rows[-1]["end_exclusive"]) + 1, 4))
        if not expected or expected[-1] != int(rows[-1]["end_exclusive"]):
            expected.append(int(rows[-1]["end_exclusive"]))
        if ends != expected:
            raise ValueError(f"episode {episode_index}: window schedule changed")
        if abs(_top_k_mean(scores, 2) - float(rows[-1]["score"])) > 1e-12:
            raise ValueError(f"episode {episode_index}: top-2 reconstruction mismatch")
        episodes.append(
            {
                "episode_index": episode_index,
                "task_id": int(rows[0]["task_id"]),
                "label": int(rows[0]["label"]),
                "first_success_exclusive": int(rows[0]["first_success_exclusive"]),
                "ends": ends,
                "raw_scores": scores,
            }
        )
    if len(episodes) != 500:
        raise ValueError(f"expected 500 episodes, got {len(episodes)}")
    return episodes


def _aggregators() -> dict[str, Callable[[Sequence[float]], float]]:
    return {
        "last_window": lambda scores: float(scores[-1]),
        "terminal_window": lambda scores: float(scores[-1]),
        "terminal_last4_mean": lambda scores: _last_k_mean(scores, 4),
        "lifetime_top2": lambda scores: _top_k_mean(scores, 2),
        "rolling_2_of_3_latched": lambda scores: _rolling_k_of_m_score(
            scores, k=2, m=3
        ),
        "rolling_3_of_5_latched": lambda scores: _rolling_k_of_m_score(
            scores, k=3, m=5
        ),
        "ema_alpha_0.2_final": lambda scores: _ema_values(scores, 0.2)[-1],
        "ema_alpha_0.2_latched": lambda scores: max(_ema_values(scores, 0.2)),
        "ema_alpha_0.5_final": lambda scores: _ema_values(scores, 0.5)[-1],
        "ema_alpha_0.5_latched": lambda scores: max(_ema_values(scores, 0.5)),
        "consecutive_2_latched": lambda scores: _consecutive_score(scores, 2),
        "consecutive_3_latched": lambda scores: _consecutive_score(scores, 3),
    }


def _trigger_metrics(
    episodes: Sequence[Mapping[str, Any]],
    *,
    method: str,
) -> dict[str, Any]:
    trigger_rows = []
    for episode in episodes:
        scores = list(episode["raw_scores"])
        if method.startswith("ema_alpha_"):
            alpha = 0.2 if "0.2" in method else 0.5
            online = _ema_values(scores, alpha)
        elif method == "rolling_2_of_3_latched":
            online = [
                (
                    _rolling_k_of_m_score(scores[: index + 1], k=2, m=3)
                    if index >= 1
                    else -math.inf
                )
                for index in range(len(scores))
            ]
        elif method == "rolling_3_of_5_latched":
            online = [
                (
                    _rolling_k_of_m_score(scores[: index + 1], k=3, m=5)
                    if index >= 2
                    else -math.inf
                )
                for index in range(len(scores))
            ]
        elif method == "consecutive_2_latched":
            online = [
                (
                    _consecutive_score(scores[: index + 1], 2)
                    if index >= 1
                    else -math.inf
                )
                for index in range(len(scores))
            ]
        elif method == "consecutive_3_latched":
            online = [
                (
                    _consecutive_score(scores[: index + 1], 3)
                    if index >= 2
                    else -math.inf
                )
                for index in range(len(scores))
            ]
        elif method == "lifetime_top2":
            online = [
                _top_k_mean(scores[: index + 1], min(2, index + 1))
                for index in range(len(scores))
            ]
        else:
            raise ValueError(f"no online trigger semantics for {method}")
        trigger_index = next(
            (
                index
                for index, value in enumerate(online)
                if value >= DEPLOYMENT_THRESHOLD
            ),
            None,
        )
        trigger_end = (
            int(episode["ends"][trigger_index]) if trigger_index is not None else None
        )
        first_success = int(episode["first_success_exclusive"])
        label = int(episode["label"])
        premature = bool(
            trigger_end is not None
            and (label == 0 or trigger_end < first_success)
        )
        trigger_rows.append(
            {
                "episode_index": int(episode["episode_index"]),
                "task_id": int(episode["task_id"]),
                "label": label,
                "first_success_exclusive": first_success,
                "trigger_end_exclusive": trigger_end,
                "premature": premature,
            }
        )
    triggered = [row for row in trigger_rows if row["trigger_end_exclusive"] is not None]
    premature = [row for row in trigger_rows if row["premature"]]
    success_rows = [row for row in trigger_rows if row["label"] == 1]
    successful_triggers = [
        row
        for row in success_rows
        if row["trigger_end_exclusive"] is not None and not row["premature"]
    ]
    delays = [
        int(row["trigger_end_exclusive"]) - int(row["first_success_exclusive"])
        for row in successful_triggers
    ]
    return {
        "method": method,
        "threshold": DEPLOYMENT_THRESHOLD,
        "episodes": len(trigger_rows),
        "triggered_episodes": len(triggered),
        "premature_trigger_episodes": len(premature),
        "premature_trigger_rate": len(premature) / len(trigger_rows),
        "success_episodes": len(success_rows),
        "success_episodes_triggered_at_or_after_success": len(successful_triggers),
        "success_recall_at_or_after_success": len(successful_triggers)
        / len(success_rows),
        "post_success_trigger_delay_frames": _quantiles(
            [float(value) for value in delays]
        ),
        "per_task": {
            str(task_id): {
                "episodes": len(task_rows),
                "premature_trigger_episodes": sum(row["premature"] for row in task_rows),
                "triggered_episodes": sum(
                    row["trigger_end_exclusive"] is not None for row in task_rows
                ),
            }
            for task_id in range(10)
            for task_rows in [
                [row for row in trigger_rows if row["task_id"] == task_id]
            ]
        },
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--online-trace", type=Path, required=True)
    parser.add_argument("--episode-scores", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    episodes = _reconstruct(args.online_trace)
    published_episode_scores = json.loads(args.episode_scores.read_text())["episodes"]
    published_by_episode = {
        int(row["episode_index"]): row for row in published_episode_scores
    }
    for episode in episodes:
        published = published_by_episode[int(episode["episode_index"])]
        if abs(
            _top_k_mean(episode["raw_scores"], 2) - float(published["score"])
        ) > 1e-12:
            raise ValueError("reconstructed top-2 differs from episode_scores.json")
    labels = [
        json.loads(line) for line in args.labels.read_text().splitlines() if line
    ]
    label_by_episode = {int(row["episode_index"]): row for row in labels}
    for episode in episodes:
        expected = label_by_episode[int(episode["episode_index"])]
        if (
            int(episode["task_id"]) != int(expected["task_id"])
            or int(episode["label"]) != int(bool(expected["is_success"]))
            or int(episode["first_success_exclusive"])
            != (
                int(expected["first_success_frame"]) + 1
                if expected["is_success"]
                else -1
            )
        ):
            raise ValueError("cached score identity differs from frozen label manifest")

    aggregators = _aggregators()
    method_scores = {
        method: [function(episode["raw_scores"]) for episode in episodes]
        for method, function in aggregators.items()
    }
    labels_binary = [int(episode["label"]) for episode in episodes]
    overall = {
        method: _binary_metrics(labels_binary, scores)
        for method, scores in method_scores.items()
    }
    per_task: dict[str, dict[str, Any]] = {}
    csv_rows: list[dict[str, Any]] = []
    for task_id in range(10):
        indices = [
            index
            for index, episode in enumerate(episodes)
            if int(episode["task_id"]) == task_id
        ]
        task_labels = [labels_binary[index] for index in indices]
        per_task[str(task_id)] = {}
        for method, scores in method_scores.items():
            metrics = _binary_metrics(
                task_labels, [scores[index] for index in indices]
            )
            per_task[str(task_id)][method] = metrics
            csv_rows.append(
                {
                    "task_id": task_id,
                    "method": method,
                    **{
                        key: metrics[key]
                        for key in (
                            "count",
                            "tp",
                            "fp",
                            "tn",
                            "fn",
                            "success_precision",
                            "success_recall",
                            "success_f1",
                            "failure_f1",
                            "macro_f1",
                            "micro_f1",
                            "weighted_f1",
                            "auroc",
                            "auprc",
                        )
                    },
                }
            )
    online_methods = [
        "lifetime_top2",
        "rolling_2_of_3_latched",
        "rolling_3_of_5_latched",
        "ema_alpha_0.2_latched",
        "ema_alpha_0.5_latched",
        "consecutive_2_latched",
        "consecutive_3_latched",
    ]
    premature = {
        method: _trigger_metrics(episodes, method=method)
        for method in online_methods
    }

    episode_rows = []
    for index, episode in enumerate(episodes):
        episode_rows.append(
            {
                "episode_index": int(episode["episode_index"]),
                "task_id": int(episode["task_id"]),
                "label": int(episode["label"]),
                "first_success_exclusive": int(
                    episode["first_success_exclusive"]
                ),
                "window_count": len(episode["raw_scores"]),
                "aggregated_scores": {
                    method: float(scores[index])
                    for method, scores in method_scores.items()
                },
            }
        )
    episode_path = args.output_dir / "frozen500_aggregation_diagnostic.jsonl"
    _write_exclusive(
        episode_path, b"".join(_json_bytes(row) for row in episode_rows)
    )
    csv_path = args.output_dir / "frozen500_per_task_score_diagnostics.csv"
    if csv_path.exists():
        raise FileExistsError(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{csv_path.name}.", suffix=".tmp", dir=csv_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, csv_path)
    finally:
        temporary.unlink(missing_ok=True)
    premature_path = args.output_dir / "premature_trigger_metrics.json"
    _write_json(
        premature_path,
        {
            "schema_version": 1,
            "status": "diagnostic_only_no_selection",
            "threshold": DEPLOYMENT_THRESHOLD,
            "methods": premature,
        },
    )
    summary = {
        "schema_version": 1,
        "status": "diagnostic_only_no_test_tuning",
        "threshold": {
            "value": DEPLOYMENT_THRESHOLD,
            "source": "quarantined_deployment_checkpoint_fixed",
            "selected_on_frozen500": False,
        },
        "episode_count": len(episodes),
        "window_count": sum(len(episode["raw_scores"]) for episode in episodes),
        "important_alignment_fact": (
            "For frozen500 success episodes, terminal/last windows contain the "
            "pre-action observation paired with post-action success metadata; no "
            "visible post-success image is present."
        ),
        "overall": overall,
        "per_task": per_task,
        "inputs": {
            "online_trace": {
                "path": str(args.online_trace.resolve()),
                "sha256": _sha256(args.online_trace),
            },
            "episode_scores": {
                "path": str(args.episode_scores.resolve()),
                "sha256": _sha256(args.episode_scores),
            },
            "labels": {
                "path": str(args.labels.resolve()),
                "sha256": _sha256(args.labels),
            },
        },
        "outputs": {
            "episode_aggregations": {
                "path": str(episode_path.resolve()),
                "sha256": _sha256(episode_path),
            },
            "per_task_csv": {
                "path": str(csv_path.resolve()),
                "sha256": _sha256(csv_path),
            },
            "premature_trigger_metrics": {
                "path": str(premature_path.resolve()),
                "sha256": _sha256(premature_path),
            },
        },
    }
    _write_json(args.output_dir / "frozen500_diagnostic.json", summary)
    print(
        json.dumps(
            {
                method: {
                    "macro_f1": metrics["macro_f1"],
                    "success_recall": metrics["success_recall"],
                    "auroc": metrics["auroc"],
                    "auprc": metrics["auprc"],
                }
                for method, metrics in overall.items()
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
