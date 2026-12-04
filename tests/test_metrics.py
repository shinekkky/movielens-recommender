"""Offline metric unit tests with hand-computed values."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    average_metrics,
    coverage_at_k,
    dedupe_recommended,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    user_metrics,
)


def test_dedupe_keeps_best_rank() -> None:
    assert dedupe_recommended([10, 20, 10, 30]) == [10, 20, 30]
    assert dedupe_recommended([]) == []


def test_recall_at_k_hand_values() -> None:
    relevant = {10, 20, 30}

    assert recall_at_k([10, 40, 20], relevant, 2) == pytest.approx(1 / 3)
    assert recall_at_k([10, 20, 40], relevant, 2) == pytest.approx(2 / 3)
    assert recall_at_k([40, 50], relevant, 2) == 0.0
    assert recall_at_k([10, 20, 30, 40], relevant, 3) == pytest.approx(1.0)


def test_recall_only_counts_top_k() -> None:
    relevant = {30}

    assert recall_at_k([30], relevant, 1) == 1.0
    assert recall_at_k([10, 30], relevant, 1) == 0.0


def test_precision_denominator_is_k() -> None:
    relevant = {10}

    assert precision_at_k([10, 20], relevant, 2) == pytest.approx(0.5)
    assert precision_at_k([10], relevant, 2) == pytest.approx(0.5)
    assert precision_at_k([10, 10, 20, 20, 30], relevant, 5) == pytest.approx(0.2)


def test_precision_short_list_uses_k() -> None:
    relevant = {10, 20}

    assert precision_at_k([10], relevant, 3) == pytest.approx(1 / 3)


def test_ndcg_perfect_ranking_is_one() -> None:
    relevant = {10, 20}

    assert ndcg_at_k([10, 20, 30], relevant, 2) == pytest.approx(1.0)


def test_ndcg_hand_value() -> None:
    relevant = {20}

    value = ndcg_at_k([10, 20], relevant, 2)

    assert value == pytest.approx(1 / np.log2(3))


def test_ndcg_ideal_capped_at_k() -> None:
    relevant = {10, 20, 30, 40}

    value = ndcg_at_k([10, 20], relevant, 2)

    assert value == pytest.approx(1.0)


def test_hit_rate() -> None:
    relevant = {20}

    assert hit_rate_at_k([10, 20], relevant, 2) == 1.0
    assert hit_rate_at_k([10, 30], relevant, 2) == 0.0


def test_empty_relevant_returns_none() -> None:
    for metric in (recall_at_k, precision_at_k, ndcg_at_k, hit_rate_at_k):
        assert metric([10], set(), 1) is None


def test_empty_recommendations_are_zero() -> None:
    relevant = {10}

    assert recall_at_k([], relevant, 5) == 0.0
    assert precision_at_k([], relevant, 5) == 0.0
    assert ndcg_at_k([], relevant, 5) == 0.0
    assert hit_rate_at_k([], relevant, 5) == 0.0


def test_invalid_k_rejected() -> None:
    relevant = {10}

    for metric in (recall_at_k, precision_at_k, ndcg_at_k, hit_rate_at_k):
        with pytest.raises(ValueError, match="k must be positive"):
            metric([10], relevant, 0)


def test_coverage() -> None:
    assert coverage_at_k(35, 350) == pytest.approx(0.1)
    assert coverage_at_k(0, 350) == 0.0
    assert coverage_at_k(5, 0) is None
    with pytest.raises(ValueError):
        coverage_at_k(-1, 10)


def test_user_metrics_bundle() -> None:
    metrics = user_metrics(1, [10, 20, 30], {20, 30}, 2)

    assert metrics.user_id == 1
    assert metrics.k == 2
    assert metrics.n_relevant == 2
    assert metrics.n_recommended == 2
    assert metrics.hits == 1
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.hit_rate == 1.0


def test_user_metrics_empty_relevant() -> None:
    metrics = user_metrics(1, [10], set(), 1)

    assert metrics.hits == 0
    assert metrics.recall is None
    assert metrics.precision is None
    assert metrics.ndcg is None
    assert metrics.hit_rate is None


def test_average_metrics_multi_user() -> None:
    first = user_metrics(1, [10, 20], {10}, 2)
    second = user_metrics(2, [30, 40], {20}, 2)
    averaged = average_metrics([first, second])

    assert averaged["evaluated_users"] == 2
    assert averaged["recall"] == pytest.approx(0.5)
    assert averaged["precision"] == pytest.approx(0.25)
    assert averaged["hit_rate"] == pytest.approx(0.5)
    assert averaged["mean_hits"] == pytest.approx(0.5)


def test_average_metrics_empty() -> None:
    averaged = average_metrics([])

    assert averaged["evaluated_users"] == 0
    assert averaged["recall"] is None


def test_average_metrics_skips_none_values() -> None:
    metrics = [
        user_metrics(1, [10], {10}, 1),
        user_metrics(2, [10], set(), 1),
    ]

    averaged = average_metrics(metrics)

    assert averaged["evaluated_users"] == 2
    assert averaged["recall"] == pytest.approx(1.0)
