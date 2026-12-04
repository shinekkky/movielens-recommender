"""Unified recommendation interface and parameter-boundary tests."""

from __future__ import annotations

import pytest

from src.recall.base import (
    BaseRecommender,
    Recommendation,
    RecommendationError,
    RecommendationOutcome,
)
from src.recall.popular import PopularRecommender


def test_recommendation_payload() -> None:
    recommendation = Recommendation(
        user_id=1,
        movie_id=10,
        score=2.5,
        rank=1,
        algorithm="popular",
        metadata={"positive_users": 2},
    )

    assert recommendation.to_dict() == {
        "user_id": 1,
        "movie_id": 10,
        "score": 2.5,
        "rank": 1,
        "algorithm": "popular",
        "metadata": {"positive_users": 2},
    }


def test_outcome_payload() -> None:
    recommendation = Recommendation(1, 10, 1.0, 1, "popular")
    outcome = RecommendationOutcome((recommendation,), 2, 0, 3.0, None)

    payload = outcome.to_dict()

    assert payload["recommendations"][0]["movie_id"] == 10
    assert payload["candidate_count"] == 2
    assert payload["reason"] is None


def test_recommend_wrapper_matches_details(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset, default_top_k=2)

    direct = model.recommend(1, top_k=1)
    detailed = model.recommend_with_details(1, top_k=1)

    assert direct == list(detailed.recommendations)
    assert direct[0].rank == 1
    assert direct[0].algorithm == "popular"


def test_unknown_user_returns_empty_reason(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset)

    outcome = model.recommend_with_details(999, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "unknown_user"
    assert outcome.runtime_ms >= 0


def test_user_without_train_history_returns_empty(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset)

    outcome = model.recommend_with_details(4, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_train_history"


def test_exclude_seen_changes_candidates(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset)

    seen_filtered = model.recommend(1, top_k=5, exclude_seen=True)
    include_seen = model.recommend(1, top_k=5, exclude_seen=False)

    assert {item.movie_id for item in seen_filtered} == {30}
    assert {item.movie_id for item in include_seen} == {10, 20, 30}


def test_default_top_k_is_used(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset, default_top_k=2)

    assert len(model.recommend(1)) == 1


@pytest.mark.parametrize("top_k", [0, -1, 101, True, "5"])
def test_invalid_top_k_is_rejected(small_recall_dataset, top_k) -> None:
    model = PopularRecommender(small_recall_dataset, max_top_k=100)

    with pytest.raises(RecommendationError, match="top_k"):
        model.recommend(1, top_k=top_k)


def test_invalid_user_id_is_rejected(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset)

    with pytest.raises(RecommendationError, match="user_id"):
        model.recommend("not-an-id")  # type: ignore[arg-type]


def test_invalid_model_defaults_are_rejected(small_recall_dataset) -> None:
    with pytest.raises(RecommendationError, match="top_k"):
        PopularRecommender(small_recall_dataset, default_top_k=200, max_top_k=100)


def test_base_recommender_cannot_be_instantiated(small_recall_dataset) -> None:
    with pytest.raises(TypeError):
        BaseRecommender(small_recall_dataset)  # type: ignore[abstract]
