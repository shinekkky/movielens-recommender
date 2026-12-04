"""Tests for recommendation items and results (Batch 6.1)."""

from __future__ import annotations

import json
import math

import pytest

from src.recall.base import Recommendation
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
    ResultValidationError,
)
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus


def make_item(**overrides: object) -> RecommendationItem:
    values: dict[str, object] = {
        "movie_id": 10,
        "final_rank": 1,
    }
    values.update(overrides)
    return RecommendationItem(**values)  # type: ignore[arg-type]


def make_trace(stage: str = "recall") -> StageTrace:
    return StageTrace(stage_name=stage, status=TraceStatus.SUCCESS)


def make_result(**overrides: object) -> RecommendationResult:
    values: dict[str, object] = {
        "user_id": 1,
        "recommended_items": (make_item(),),
        "strategy_name": "unit-strategy",
    }
    values.update(overrides)
    return RecommendationResult(**values)  # type: ignore[arg-type]


def test_recall_contribution_normal_construction() -> None:
    contribution = RecallContribution(source="popular", rank=3, score=0.75)

    assert contribution.source is RecallSource.POPULAR
    assert contribution.rank == 3
    assert contribution.score == 0.75
    assert contribution.to_dict() == {
        "source": "popular",
        "rank": 3,
        "score": 0.75,
    }


def test_recall_contribution_allows_unknown_rank_and_score() -> None:
    contribution = RecallContribution(source=RecallSource.ITEM_CF)

    assert contribution.rank is None
    assert contribution.score is None


@pytest.mark.parametrize("rank", [0, -1])
def test_recall_contribution_rejects_invalid_rank(rank: int) -> None:
    with pytest.raises(ResultValidationError, match="rank must be >= 1"):
        RecallContribution(source="popular", rank=rank)


@pytest.mark.parametrize("score", [math.nan, math.inf, -math.inf])
def test_recall_contribution_rejects_non_finite_score(score: float) -> None:
    with pytest.raises(ResultValidationError, match="must be finite"):
        RecallContribution(source="popular", score=score)


def test_recall_contribution_rejects_unknown_source() -> None:
    with pytest.raises(ResultValidationError, match="(?i)recall source"):
        RecallContribution(source="matrix_factorization")


def test_item_keeps_multiple_recall_sources() -> None:
    item = make_item(
        recall_contributions=(
            RecallContribution(source="popular", rank=1, score=0.9),
            RecallContribution(source="item_cf", rank=5, score=0.4),
        )
    )

    assert item.recall_sources == (RecallSource.POPULAR, RecallSource.ITEM_CF)
    assert item.recall_source is None
    assert item.recall_rank == 1
    assert item.recall_score == 0.9
    assert [entry.source.value for entry in item.recall_contributions] == [
        "popular",
        "item_cf",
    ]


def test_item_single_source_is_exposed() -> None:
    item = make_item(
        recall_contributions=(RecallContribution(source="user_cf", rank=2, score=1.5),)
    )

    assert item.recall_source is RecallSource.USER_CF
    assert item.recall_rank == 2
    assert item.recall_score == 1.5


def test_item_does_not_fabricate_missing_scores() -> None:
    item = make_item()

    assert item.ranking_score is None
    assert item.reranking_score is None
    assert item.recall_rank is None
    assert item.recall_score is None


@pytest.mark.parametrize("rank", [0, -2])
def test_item_rejects_invalid_final_rank(rank: int) -> None:
    with pytest.raises(ResultValidationError, match="final_rank must be >= 1"):
        make_item(final_rank=rank)


@pytest.mark.parametrize("movie_id", [True, "10", 1.5])
def test_item_rejects_non_integer_movie_id(movie_id: object) -> None:
    with pytest.raises(ResultValidationError, match="movie_id"):
        make_item(movie_id=movie_id)


def test_item_rejects_duplicate_contributions() -> None:
    with pytest.raises(ResultValidationError, match="Duplicate recall contribution"):
        make_item(
            recall_contributions=(
                RecallContribution(source="popular", rank=1),
                RecallContribution(source="popular", rank=2),
            )
        )


def test_item_metadata_cannot_override_core_fields() -> None:
    with pytest.raises(ResultValidationError, match="must not override"):
        make_item(metadata={"final_rank": 1})


def test_item_from_recall_recommendation() -> None:
    recommendation = Recommendation(
        user_id=1,
        movie_id=42,
        score=0.8,
        rank=2,
        algorithm="popular",
        metadata={"model_version": "train-positive-users-v1"},
    )

    item = RecommendationItem.from_recommendation(recommendation)

    assert item.movie_id == 42
    assert item.final_rank == 2
    assert item.recall_source is RecallSource.POPULAR
    assert item.recall_rank == 2
    assert item.recall_score == 0.8
    assert item.ranking_score is None
    assert item.metadata == {"model_version": "train-positive-users-v1"}


def test_item_from_fusion_recommendation_does_not_invent_source() -> None:
    recommendation = Recommendation(
        user_id=1,
        movie_id=42,
        score=0.8,
        rank=1,
        algorithm="weighted_fusion",
    )

    item = RecommendationItem.from_recommendation(recommendation)

    assert item.recall_sources == ()
    assert item.recall_rank is None


def test_result_normal_construction() -> None:
    result = make_result(
        recommended_items=(
            make_item(movie_id=10),
            make_item(movie_id=20, final_rank=2),
        ),
        recall_sources=("popular", "item_cf"),
        ranking_model="lr",
        filtering_statistics={"seen_removed": 4, "deduplicated": 1},
        execution_trace=(make_trace(),),
        model_versions={"popular": "train-positive-users-v1"},
        experiment_id="exp-001",
        request_top_k=10,
    )

    assert result.user_id == 1
    assert [item.movie_id for item in result.recommended_items] == [10, 20]
    assert result.recall_sources == (RecallSource.POPULAR, RecallSource.ITEM_CF)
    assert result.ranking_model == "lr"
    assert result.reranking_method is None
    assert result.fallback_used is False
    assert result.fallback_reason is None


def test_result_to_dict_is_json_serializable() -> None:
    result = make_result(
        recall_sources=("popular",),
        execution_trace=(make_trace(),),
        model_versions={"popular": "v1"},
    )

    payload = result.to_dict()

    assert payload["recall_sources"] == ["popular"]
    assert payload["execution_trace"][0]["status"] == "success"
    assert json.loads(json.dumps(payload)) == payload


def test_result_allows_empty_items_with_trace() -> None:
    result = make_result(recommended_items=(), execution_trace=(make_trace(),))

    assert result.recommended_items == ()


def test_result_allows_empty_items_with_fallback_reason() -> None:
    result = make_result(
        recommended_items=(),
        fallback_used=True,
        fallback_reason="no_candidates",
    )

    assert result.fallback_reason == "no_candidates"


def test_result_rejects_empty_items_without_explanation() -> None:
    with pytest.raises(ResultValidationError, match="empty result"):
        make_result(recommended_items=())


def test_result_rejects_duplicate_movie_ids() -> None:
    with pytest.raises(ResultValidationError, match="duplicate movie_id"):
        make_result(
            recommended_items=(make_item(movie_id=10), make_item(movie_id=10)),
        )


def test_result_rejects_items_exceeding_request_top_k() -> None:
    with pytest.raises(ResultValidationError, match="exceeding"):
        make_result(
            recommended_items=(
                make_item(movie_id=10, final_rank=1),
                make_item(movie_id=20, final_rank=2),
            ),
            request_top_k=1,
        )


def test_result_allows_item_count_equal_to_top_k() -> None:
    result = make_result(
        recommended_items=(make_item(movie_id=10),),
        request_top_k=1,
    )

    assert len(result.recommended_items) == 1


def test_result_fallback_flag_requires_reason() -> None:
    with pytest.raises(ResultValidationError, match="requires a fallback_reason"):
        make_result(fallback_used=True)


def test_result_fallback_reason_requires_flag() -> None:
    with pytest.raises(ResultValidationError, match="only allowed"):
        make_result(fallback_reason="no_candidates")


def test_result_unused_models_stay_none() -> None:
    result = make_result()

    assert result.ranking_model is None
    assert result.reranking_method is None


@pytest.mark.parametrize("name", ["", "   "])
def test_result_requires_strategy_name(name: str) -> None:
    with pytest.raises(ResultValidationError, match="strategy_name"):
        make_result(strategy_name=name)


def test_result_rejects_negative_filtering_statistics() -> None:
    with pytest.raises(ResultValidationError, match="non-negative"):
        make_result(filtering_statistics={"seen_removed": -1})


def test_result_rejects_blank_model_versions() -> None:
    with pytest.raises(ResultValidationError, match="model_versions"):
        make_result(model_versions={"popular": ""})


def test_result_rejects_non_item_entries() -> None:
    with pytest.raises(ResultValidationError, match="RecommendationItem"):
        make_result(recommended_items=({"movie_id": 1},))


def test_result_rejects_duplicate_recall_sources() -> None:
    with pytest.raises(ResultValidationError, match="Duplicate"):
        make_result(recall_sources=("popular", "popular"))
