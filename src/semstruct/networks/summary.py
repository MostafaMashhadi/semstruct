"""Topic-level values and bootstrap intervals for the ICN runs.

Every ranking metric is computed over the 50 topics of one run. A confidence
interval resamples the topics with replacement. A paired comparison resamples
the topics once and scores both runs on the same resample.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from semstruct.paths import icn_dir, icn_run_name

BOOTSTRAP_SAMPLES = 10000
SEED = 42
TIMING_PARTS = ("index_ms", "model_ms", "other_ms", "tuple_set_ms", "join_ms")
TIME_RUNS = ("", "rep1", "rep2")


def run_dir(root: Path, dataset: str, order: str, k: int, variant: str = "", tag: str = "") -> Path:
    return icn_dir(dataset, root) / icn_run_name(order, k, variant, tag)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def topic_rows(results: dict) -> list[dict]:
    """One row per topic of a run, in topic order."""
    rows = []
    for query in results["queries"]:
        labels = [1 if answer["relevant"] else 0 for answer in query["answers"]]
        relevant = sum(labels)
        judged = int(query.get("judged", 0))
        first = next((rank for rank, label in enumerate(labels, start=1) if label), None)
        rows.append(
            {
                "topic_id": str(query["topic_id"]),
                "top1": 1 if labels and labels[0] == 1 else 0,
                "mrr": 1.0 / first if first else 0.0,
                "map": _average_precision(labels),
                "recall": relevant / judged if judged else 0.0,
                "relevant": relevant,
                "judged": judged,
                "returned": len(labels),
                "networks_scored": int(query["networks_scored"]),
                "networks_evaluated": int(query["networks_evaluated"]),
                "stop_reason": query.get("stop_reason", ""),
                **{part: float(query.get(part, 0.0)) for part in TIMING_PARTS},
                "query_ms": float(query.get("query_ms", 0.0)),
            }
        )
    rows.sort(key=lambda row: int(row["topic_id"]))
    return rows


def _average_precision(labels: list[int]) -> float:
    relevant = sum(labels)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, label in enumerate(labels, start=1):
        if label:
            hits += 1
            total += hits / rank
    return total / relevant


def values(rows: list[dict], metric: str) -> np.ndarray:
    return np.asarray([float(row[metric]) for row in rows], dtype=float)


def _resamples(count: int, samples: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.integers(0, count, size=(samples, count))


def bootstrap_interval(scores: np.ndarray, samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> dict:
    """Mean of a per-topic metric and its 95% bootstrap interval."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return {"mean": 0.0, "low": 0.0, "high": 0.0, "topics": 0}
    means = scores[_resamples(scores.size, samples, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"mean": float(scores.mean()), "low": float(low), "high": float(high), "topics": int(scores.size)}


def paired_difference(left: np.ndarray, right: np.ndarray, samples: int = BOOTSTRAP_SAMPLES, seed: int = SEED) -> dict:
    """Interval of mean(left) - mean(right) over the same topics.

    `better` and `worse` count the topics where the left value is above or
    below the right one.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError("paired runs must cover the same topics")
    if left.size == 0:
        return {"difference": 0.0, "low": 0.0, "high": 0.0, "better": 0, "worse": 0, "topics": 0}
    drawn = _resamples(left.size, samples, seed)
    differences = left[drawn].mean(axis=1) - right[drawn].mean(axis=1)
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "difference": float((left - right).mean()),
        "low": float(low),
        "high": float(high),
        "better": int((left > right).sum()),
        "worse": int((left < right).sum()),
        "topics": int(left.size),
    }


def _rows_of(root: Path, dataset: str, run: tuple) -> list[dict]:
    """Topic rows of one run. A run is (order, k) or (order, k, variant)."""
    variant = run[2] if len(run) > 2 else ""
    results = load_json(run_dir(root, dataset, run[0], run[1], variant) / "results.json")
    if not results:
        raise FileNotFoundError(f"No results for {dataset} {run}")
    return topic_rows(results)


def comparison(root: Path, dataset: str, left: tuple, right: tuple, metrics: tuple = ("top1", "mrr", "recall")) -> dict:
    """Paired intervals of two runs. Each run is (order, k) or (order, k, variant)."""
    left_rows = _rows_of(root, dataset, left)
    right_rows = _rows_of(root, dataset, right)
    if [row["topic_id"] for row in left_rows] != [row["topic_id"] for row in right_rows]:
        raise ValueError("the two runs do not cover the same topics")
    return {metric: paired_difference(values(left_rows, metric), values(right_rows, metric)) for metric in metrics}


def timing(root: Path, dataset: str, order: str, k: int, variant: str = "", tags: tuple = TIME_RUNS) -> dict:
    """Mean and standard deviation of each time part over the repeated runs.

    The means per run are averaged, so every run carries the same weight.
    """
    per_part: dict[str, list[float]] = {part: [] for part in (*TIMING_PARTS, "sql_ms", "query_ms")}
    networks = []
    used = []
    ranking = []
    for tag in tags:
        results = load_json(run_dir(root, dataset, order, k, variant, tag) / "results.json")
        if not results or not results["queries"]:
            continue
        rows = topic_rows(results)
        used.append(tag or "run")
        ranking.append((values(rows, "top1").sum(), round(float(values(rows, "mrr").mean()), 6)))
        for part in TIMING_PARTS:
            per_part[part].append(float(values(rows, part).mean()))
        per_part["sql_ms"].append(float(values(rows, "tuple_set_ms").mean() + values(rows, "join_ms").mean()))
        per_part["query_ms"].append(float(values(rows, "query_ms").mean()))
        networks.append(
            (sum(row["networks_scored"] for row in rows), sum(row["networks_evaluated"] for row in rows))
        )
    summary: dict = {"runs": len(used)}
    for part, numbers in per_part.items():
        summary[part] = {
            "mean": float(np.mean(numbers)) if numbers else 0.0,
            "sd": float(np.std(numbers, ddof=1)) if len(numbers) > 1 else 0.0,
        }
    summary["ranking_agrees"] = len(set(ranking)) <= 1
    if networks:
        summary["networks_scored"] = networks[0][0]
        summary["networks_evaluated"] = int(round(np.mean([item[1] for item in networks])))
    summary["cn_share"] = (
        summary["networks_evaluated"] / summary["networks_scored"] if networks and summary["networks_scored"] else 0.0
    )
    return summary


def load_networks(root: Path, dataset: str, order: str, k: int, variant: str = "") -> list[dict]:
    """Every network of a run with its row count, plus the evaluated ones in order."""
    document = load_json(run_dir(root, dataset, order, k, variant) / "networks.json")
    traces = load_json(run_dir(root, dataset, order, k, variant) / "trace.json")
    if not document or not traces:
        return []
    order_of = {item["topic_id"]: item for item in traces["topics"]}
    topics = []
    for item in document["topics"]:
        trace = order_of.get(item["topic_id"], {})
        topics.append({**item, "stop_reason": trace.get("stop_reason", ""), "trace": trace.get("evaluated", [])})
    return topics
