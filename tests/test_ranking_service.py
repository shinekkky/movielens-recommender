"""Unified ranking service tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.base import RankerError
from src.ranking.feature_schema import FEATURE_NAMES, FEATURE_VERSION
from src.ranking.lr_ranker import LRRanker
from src.ranking.service import RankingService


def _feature_frame(rows: int = 120) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        rng.normal(size=(rows, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )
    labels = pd.Series(
        ((frame["popular_score"] + frame["item_cf_score"]) > 0).astype(int)
    )
    return frame, labels


def _candidate_frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    rows = []
    for movie_id in (30, 10, 40, 30):
        row = {"movie_id": movie_id, "user_id": 1, "recall_sources": "popular|item_cf"}
        for feature in FEATURE_NAMES:
            row[feature] = float(rng.normal())
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def service(small_recall_dataset) -> RankingService:
    features, labels = _feature_frame()
    ranker = LRRanker(
        feature_version=FEATURE_VERSION,
        random_seed=42,
        C=1.0,
    ).fit(features, labels)
    return RankingService(ranker, small_recall_dataset, max_top_k=100)


def test_rank_returns_top_k_sorted_and_unique(service) -> None:
    candidates = _candidate_frame()

    recommendations = service.rank(1, candidates, top_k=2)

    assert len(recommendations) <= 2
    assert len({item.movie_id for item in recommendations}) == len(recommendations)
    assert [item.rank for item in recommendations] == list(
        range(1, len(recommendations) + 1)
    )
    assert [item.score for item in recommendations] == sorted(
        [item.score for item in recommendations], reverse=True
    )
    assert all(item.algorithm == "lr" for item in recommendations)


def test_rank_filters_train_seen(service) -> None:
    candidates = _candidate_frame()
    recommendations = service.rank(1, candidates, top_k=10)

    assert all(item.movie_id not in {10, 20, 40} for item in recommendations)


def test_rank_empty_candidates(service) -> None:
    assert service.rank(1, pd.DataFrame(), top_k=10) == []


def test_rank_unknown_user(service) -> None:
    assert service.rank(999, _candidate_frame(), top_k=10) == []


def test_rank_batch_returns_each_user(service) -> None:
    candidates = _candidate_frame()
    candidates = pd.concat(
        [candidates, candidates.assign(user_id=2)],
        ignore_index=True,
    )

    results = service.rank_batch(candidates, top_k=2)

    assert set(results) == {1, 2}
    assert all(len(items) <= 2 for items in results.values())


def test_rank_invalid_top_k(service) -> None:
    with pytest.raises(RankerError, match="top_k"):
        service.rank(1, _candidate_frame(), top_k=0)
    with pytest.raises(RankerError, match="top_k"):
        service.rank(1, _candidate_frame(), top_k=101)


def test_rank_handles_missing_feature_column(service) -> None:
    candidates = _candidate_frame().drop(columns=["als_score"])

    recommendations = service.rank(1, candidates, top_k=2)

    assert recommendations


def test_rank_batch_requires_user_id(service) -> None:
    with pytest.raises(RankerError, match="user_id"):
        service.rank_batch(_candidate_frame().drop(columns=["user_id"]))


def test_rank_metadata_preserves_source_info(service) -> None:
    recommendations = service.rank(1, _candidate_frame(), top_k=3)

    for item in recommendations:
        assert item.metadata["ranker"] == "lr"
        assert item.metadata["model_version"] == "lr-v1"
        assert item.metadata["recall_sources"] == ["popular", "item_cf"]


def test_switch_ranker(service, small_recall_dataset) -> None:
    first = service.rank(1, _candidate_frame(), top_k=2)
    features, labels = _feature_frame()
    second = LRRanker(
        feature_version=FEATURE_VERSION,
        random_seed=123,
        C=0.5,
    ).fit(features, labels)
    service.set_ranker(second)
    after = service.rank(1, _candidate_frame(), top_k=2)

    assert service.ranker is second
    assert [item.rank for item in after] == list(range(1, len(after) + 1))
    assert first is not after


def test_predict_scores_empty(service) -> None:
    assert service.predict_scores(pd.DataFrame()).shape == (0,)


def test_feature_columns_contract(service) -> None:
    assert service.feature_columns() == FEATURE_NAMES
