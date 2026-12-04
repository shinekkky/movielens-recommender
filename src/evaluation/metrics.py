"""Offline ranking metrics for top-K recall evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class UserMetrics:
    """Per-user metric values for one K."""

    user_id: int
    k: int
    n_relevant: int
    n_recommended: int
    hits: int
    recall: float | None
    precision: float | None
    ndcg: float | None
    hit_rate: float | None


def dedupe_recommended(recommended: Sequence[int]) -> list[int]:
    """Deduplicate a recommendation list, keeping the best (first) occurrence."""
    seen: set[int] = set()
    ordered: list[int] = []
    for item in recommended:
        item_id = int(item)
        if item_id not in seen:
            seen.add(item_id)
            ordered.append(item_id)
    return ordered


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float | None:
    """Fraction of relevant items retrieved within the top-K list."""
    if not relevant:
        return None
    if k < 1:
        raise ValueError("k must be positive")
    top = set(dedupe_recommended(recommended)[:k])
    return len(top & relevant) / len(relevant)


def precision_at_k(
    recommended: Sequence[int], relevant: set[int], k: int
) -> float | None:
    """Fraction of the top-K slots filled with relevant items (denominator = K)."""
    if not relevant:
        return None
    if k < 1:
        raise ValueError("k must be positive")
    top = dedupe_recommended(recommended)[:k]
    return len(set(top) & relevant) / k


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float | None:
    """Binary-relevance NDCG@K with ideal DCG from |relevant| (capped at K)."""
    if not relevant:
        return None
    if k < 1:
        raise ValueError("k must be positive")
    top = dedupe_recommended(recommended)[:k]
    dcg = sum(
        1.0 / np.log2(position + 2)
        for position, item in enumerate(top)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(position + 2) for position in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(
    recommended: Sequence[int], relevant: set[int], k: int
) -> float | None:
    """1.0 when at least one relevant item appears within the top-K list."""
    if not relevant:
        return None
    if k < 1:
        raise ValueError("k must be positive")
    top = set(dedupe_recommended(recommended)[:k])
    return 1.0 if top & relevant else 0.0


def coverage_at_k(distinct_recommended: int, universe_size: int) -> float | None:
    """Distinct recommended items divided by the candidate universe size."""
    if universe_size <= 0:
        return None
    if distinct_recommended < 0:
        raise ValueError("distinct_recommended must be non-negative")
    return distinct_recommended / universe_size


def user_metrics(
    user_id: int,
    recommended: Sequence[int],
    relevant: set[int],
    k: int,
) -> UserMetrics:
    """Compute all ranking metrics for one user at one K."""
    deduped = dedupe_recommended(recommended)[:k]
    hits = len(set(deduped) & relevant) if relevant else 0
    return UserMetrics(
        user_id=user_id,
        k=k,
        n_relevant=len(relevant),
        n_recommended=len(deduped),
        hits=hits,
        recall=recall_at_k(recommended, relevant, k),
        precision=precision_at_k(recommended, relevant, k),
        ndcg=ndcg_at_k(recommended, relevant, k),
        hit_rate=hit_rate_at_k(recommended, relevant, k),
    )


def average_metrics(metrics: list[UserMetrics]) -> dict[str, Any]:
    """Average metric values over evaluated users (None values excluded)."""
    if not metrics:
        return {
            "evaluated_users": 0,
            "recall": None,
            "precision": None,
            "ndcg": None,
            "hit_rate": None,
            "mean_hits": None,
        }
    values = {
        name: [
            getattr(metric, name)
            for metric in metrics
            if getattr(metric, name) is not None
        ]
        for name in ("recall", "precision", "ndcg", "hit_rate")
    }
    return {
        "evaluated_users": len(metrics),
        "recall": float(np.mean(values["recall"])) if values["recall"] else None,
        "precision": float(np.mean(values["precision"]))
        if values["precision"]
        else None,
        "ndcg": float(np.mean(values["ndcg"])) if values["ndcg"] else None,
        "hit_rate": float(np.mean(values["hit_rate"])) if values["hit_rate"] else None,
        "mean_hits": float(np.mean([metric.hits for metric in metrics])),
    }
