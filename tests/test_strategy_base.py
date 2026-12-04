"""Tests for the base recommendation strategy interface (Batch 6.1)."""

from __future__ import annotations

import pytest

from src.strategy.base import BaseRecommendationStrategy
from src.strategy.context import RecommendationContext
from src.strategy.result import RecommendationResult
from src.strategy.trace import StageTrace, TraceStatus


def make_context() -> RecommendationContext:
    return RecommendationContext(
        user_id=1,
        user_history_count=20,
        user_positive_history_count=10,
        candidate_count=50,
        request_top_k=5,
        available_recall_sources=("popular",),
    )


def test_base_strategy_cannot_be_instantiated() -> None:
    with pytest.raises(TypeError):
        BaseRecommendationStrategy()  # type: ignore[abstract]


def test_subclass_without_recommend_cannot_be_instantiated() -> None:
    class IncompleteStrategy(BaseRecommendationStrategy):
        strategy_name = "incomplete"

    with pytest.raises(TypeError):
        IncompleteStrategy()  # type: ignore[abstract]


def test_minimal_strategy_returns_unified_result() -> None:
    class EmptyStrategy(BaseRecommendationStrategy):
        strategy_name = "empty"

        def recommend(self, context: RecommendationContext) -> RecommendationResult:
            trace = StageTrace(stage_name="strategy", status=TraceStatus.SKIPPED)
            return RecommendationResult(
                user_id=context.user_id,
                recommended_items=(),
                strategy_name=self.strategy_name,
                recall_sources=context.available_recall_sources,
                execution_trace=(trace,),
                request_top_k=context.request_top_k,
            )

    context = make_context()
    result = EmptyStrategy().recommend(context)

    assert isinstance(result, RecommendationResult)
    assert result.user_id == context.user_id
    assert result.strategy_name == "empty"
    assert result.recommended_items == ()
    assert result.execution_trace[0].status is TraceStatus.SKIPPED
