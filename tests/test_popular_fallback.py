"""Tests for the Train-only popular fallback strategy (Batch 6.2.2)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.recall.data import RecallDataset, dataset_from_frames
from src.recall.popular import PopularRecommender
from src.strategy.base import BaseRecommendationStrategy
from src.strategy.config import StrategyConfig
from src.strategy.context import RecommendationContext
from src.strategy.fallback import (
    RECOVERABLE_EXCEPTIONS,
    FallbackConfig,
    FallbackConfigError,
    FallbackError,
    FallbackReason,
    PopularFallbackStrategy,
    RecoverableRecallError,
)
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
)
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus
from src.strategy.user_state import UserStateClassifier
from src.utils.config import Config, load_config

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def make_popular(dataset: RecallDataset) -> PopularRecommender:
    return PopularRecommender(dataset, default_top_k=10, max_top_k=100)


def make_context(
    *,
    user_id: int = 1,
    history: int = 0,
    positive: int = 0,
    request_top_k: int = 20,
    activity_level: str | None = None,
    experiment_id: str | None = None,
) -> RecommendationContext:
    return RecommendationContext(
        user_id=user_id,
        user_history_count=history,
        user_positive_history_count=positive,
        candidate_count=0,
        request_top_k=request_top_k,
        available_recall_sources=(RecallSource.POPULAR,),
        user_activity_level=activity_level,
        experiment_id=experiment_id,
    )


def make_item(movie_id: int, rank: int) -> RecommendationItem:
    return RecommendationItem(
        movie_id=movie_id,
        final_rank=rank,
        recall_contributions=(
            RecallContribution(source=RecallSource.ITEM_CF, rank=rank, score=0.9),
        ),
    )


class StubStrategy(BaseRecommendationStrategy):
    """Minimal personalized upstream used to exercise pass-through paths."""

    strategy_name = "stub_personalized"

    def __init__(
        self,
        movie_ids: tuple[int, ...] = (),
        *,
        error: BaseException | None = None,
    ) -> None:
        self.movie_ids = movie_ids
        self.error = error

    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        if self.error is not None:
            raise self.error
        items = tuple(
            make_item(movie_id, rank)
            for rank, movie_id in enumerate(self.movie_ids, start=1)
        )
        trace = StageTrace(stage_name="personalized_recall", status=TraceStatus.SUCCESS)
        return RecommendationResult(
            user_id=context.user_id,
            recommended_items=items,
            strategy_name=self.strategy_name,
            recall_sources=(RecallSource.ITEM_CF,),
            execution_trace=(trace,),
            request_top_k=context.request_top_k,
        )


def empty_popular_dataset() -> RecallDataset:
    """Two users/items with no Train positive feedback at all."""
    return dataset_from_frames(
        user_mapping=IdMapping("user", "test", (1, 2)),
        movie_mapping=IdMapping("movie", "test", (10, 20)),
        interaction=csr_matrix((2, 2), dtype=np.float32),
        positive=csr_matrix((2, 2), dtype=np.float32),
    )


def movie_ids(result: RecommendationResult) -> list[int]:
    return [item.movie_id for item in result.recommended_items]


# --------------------------------------------------------------------------- #
# FallbackConfig
# --------------------------------------------------------------------------- #


def test_config_defaults_match_documented_values() -> None:
    config = FallbackConfig()

    assert config.enabled is True
    assert config.strategy == "popular"
    assert config.top_k == 20
    assert config.exclude_seen is True


@pytest.mark.parametrize("top_k", [0, -1, True, "20", 2.5, None])
def test_config_rejects_invalid_top_k(top_k: object) -> None:
    with pytest.raises(FallbackConfigError, match="top_k"):
        FallbackConfig(top_k=top_k)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["enabled", "exclude_seen"])
@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_config_boolean_fields_are_strict(field: str, value: object) -> None:
    with pytest.raises(FallbackConfigError, match=f"{field} must be a boolean"):
        FallbackConfig(**{field: value})  # type: ignore[arg-type]


@pytest.mark.parametrize("strategy", ["item_cf", "POPULAR", "", None, 1])
def test_config_rejects_unsupported_strategy(strategy: object) -> None:
    with pytest.raises(FallbackConfigError, match="strategy"):
        FallbackConfig(strategy=strategy)  # type: ignore[arg-type]


def test_config_from_mapping_reads_values() -> None:
    config = FallbackConfig.from_mapping(
        {"enabled": False, "strategy": "popular", "top_k": 5, "exclude_seen": False}
    )

    assert config.enabled is False
    assert config.top_k == 5
    assert config.exclude_seen is False


def test_config_from_mapping_rejects_unknown_fields() -> None:
    with pytest.raises(FallbackConfigError, match="Unknown fallback config fields"):
        FallbackConfig.from_mapping({"mmr_lambda": 0.5})


def test_config_from_mapping_rejects_non_mapping() -> None:
    with pytest.raises(FallbackConfigError, match="must be a mapping"):
        FallbackConfig.from_mapping([("top_k", 20)])  # type: ignore[arg-type]


def test_config_from_config_reads_fallback_section() -> None:
    base = Config({"fallback": {"enabled": False, "top_k": 7}})

    config = FallbackConfig.from_config(base)

    assert config.enabled is False
    assert config.top_k == 7


def test_config_from_config_without_section_uses_defaults() -> None:
    assert FallbackConfig.from_config(Config({})) == FallbackConfig()


def test_config_from_config_rejects_non_mapping_section() -> None:
    with pytest.raises(FallbackConfigError, match="must be a mapping"):
        FallbackConfig.from_config({"fallback": "invalid"})


def test_config_from_config_rejects_non_mapping_base() -> None:
    with pytest.raises(FallbackConfigError, match="base config must be a mapping"):
        FallbackConfig.from_config(["fallback"])  # type: ignore[arg-type]


def test_config_to_dict_is_json_serializable() -> None:
    payload = FallbackConfig(top_k=12).to_dict()

    assert payload == {
        "enabled": True,
        "strategy": "popular",
        "top_k": 12,
        "exclude_seen": True,
    }
    assert json.loads(json.dumps(payload)) == payload


def test_strategy_yaml_loads_fallback_section() -> None:
    config = FallbackConfig.from_config(load_config("configs/strategy.yaml"))

    assert config == FallbackConfig(
        enabled=True, strategy="popular", top_k=20, exclude_seen=True
    )


def test_strategy_config_loading_is_unchanged() -> None:
    """Batch 6.1 strategy config keeps working after adding the fallback block."""
    assert StrategyConfig.from_config(Config({})) == StrategyConfig()


# --------------------------------------------------------------------------- #
# A. User-state behaviour
# --------------------------------------------------------------------------- #


def test_cold_start_user_uses_popular_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.COLD_START_USER
    assert movie_ids(result) == [10, 20, 30]


def test_low_activity_without_positive_history_uses_direct_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=1, history=5, positive=0))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.NO_POSITIVE_HISTORY
    # User 1 already saw movies 10, 20 and 40.
    assert movie_ids(result) == [30]


def test_low_activity_with_positive_history_preserves_personalization(
    small_recall_dataset: RecallDataset,
) -> None:
    upstream = StubStrategy((99, 98))
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=upstream
    )

    result = strategy.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.strategy_name == "stub_personalized"
    assert movie_ids(result) == [99, 98]
    assert result.fallback_used is False
    assert result.fallback_reason is None
    trace = result.execution_trace[-1]
    assert trace.stage_name == "popular_fallback"
    assert trace.status is TraceStatus.SKIPPED
    assert trace.metadata["decision"] == "personalized_preserved"


def test_low_activity_with_positive_history_falls_back_on_empty_recall(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy(())
    )

    result = strategy.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.EMPTY_RECALL
    assert movie_ids(result) == [30]


def test_normal_activity_user_is_not_overridden(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy((99,))
    )

    result = strategy.recommend(make_context(user_id=1, history=100, positive=50))

    assert result.strategy_name == "stub_personalized"
    assert movie_ids(result) == [99]
    assert result.fallback_used is False


def test_normal_activity_empty_recall_stays_empty(
    small_recall_dataset: RecallDataset,
) -> None:
    """Normal users keep the personalized path; empty recall is not overridden."""
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy(())
    )

    result = strategy.recommend(make_context(user_id=1, history=100, positive=50))

    assert result.recommended_items == ()
    assert result.fallback_used is False
    assert result.execution_trace[-1].metadata["decision"] == ("personalized_preserved")


def test_direct_fallback_reason_matches_recommend_decision(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    assert (
        strategy.direct_fallback_reason(make_context(history=0, positive=0))
        is FallbackReason.COLD_START_USER
    )
    assert (
        strategy.direct_fallback_reason(make_context(history=5, positive=0))
        is FallbackReason.NO_POSITIVE_HISTORY
    )
    assert strategy.direct_fallback_reason(make_context(history=10, positive=5)) is None
    assert (
        strategy.direct_fallback_reason(make_context(history=100, positive=50)) is None
    )


def test_context_activity_level_overrides_count_derivation(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy((99,))
    )

    result = strategy.recommend(
        make_context(
            user_id=1,
            history=0,
            positive=0,
            activity_level=UserStateClassifier().classify(30, 20).value,
        )
    )

    assert movie_ids(result) == [99]
    assert result.fallback_used is False


def test_invalid_activity_level_is_rejected(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    with pytest.raises(FallbackError, match="Unknown user_activity_level"):
        strategy.recommend(make_context(activity_level="exploded"))


# --------------------------------------------------------------------------- #
# B. Filtering and result correctness
# --------------------------------------------------------------------------- #


def test_seen_movies_are_excluded(small_recall_dataset: RecallDataset) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=1, history=3, positive=0))

    assert not set(movie_ids(result)) & {10, 20, 40}
    assert result.filtering_statistics["seen_removed"] == 2


def test_duplicate_popular_candidates_are_removed(
    small_recall_dataset: RecallDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    popular = make_popular(small_recall_dataset)
    monkeypatch.setattr(
        popular,
        "top_items",
        lambda top_k: [(10, 5.0), (10, 4.0), (20, 3.0)],
    )
    strategy = PopularFallbackStrategy(popular)

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert movie_ids(result) == [10, 20]
    assert result.filtering_statistics["duplicate_removed"] == 1


def test_invalid_movie_ids_are_removed(
    small_recall_dataset: RecallDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    popular = make_popular(small_recall_dataset)
    monkeypatch.setattr(
        popular,
        "top_items",
        lambda top_k: [(999, 9.0), (10, 5.0)],
    )
    strategy = PopularFallbackStrategy(popular)

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert movie_ids(result) == [10]
    assert result.filtering_statistics["invalid_removed"] == 1
    assert all(movie_id in {10, 20, 30, 40} for movie_id in movie_ids(result))


def test_short_popular_pool_returns_fewer_results() -> None:
    strategy = PopularFallbackStrategy(make_popular(empty_popular_dataset()))

    result = strategy.recommend(make_context(user_id=1, history=0, positive=0))

    assert result.recommended_items == ()
    assert result.fallback_used is True
    assert result.filtering_statistics["candidate_pool"] == 0


def test_empty_user_history_still_returns_popular(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert movie_ids(result) == [10, 20, 30]


def test_output_is_capped_by_configured_top_k(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), config=FallbackConfig(top_k=2)
    )

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert movie_ids(result) == [10, 20]
    assert len(result.recommended_items) == 2


def test_output_is_capped_by_request_top_k(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(
        make_context(user_id=4, history=0, positive=0, request_top_k=1)
    )

    assert movie_ids(result) == [10]
    assert result.request_top_k == 1


def test_results_preserve_popularity_order(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert movie_ids(result) == [10, 20, 30]
    assert [item.final_rank for item in result.recommended_items] == [1, 2, 3]


# --------------------------------------------------------------------------- #
# C. Train-only data boundary
# --------------------------------------------------------------------------- #


def test_popularity_comes_from_train_positive_matrix(
    small_recall_dataset: RecallDataset,
) -> None:
    dataset = small_recall_dataset
    assert set(dataset.user_history["split"]) == {"train"}

    expected_counts = np.bincount(
        dataset.train_positive_matrix.indices, minlength=dataset.n_items
    )
    top_items = make_popular(dataset).top_items(10)

    assert [movie_id for movie_id, _ in top_items] == [10, 20, 30]
    assert [score for _, score in top_items] == [
        float(expected_counts[dataset.movie_index(movie_id)])  # type: ignore[arg-type]
        for movie_id, _ in top_items
    ]


def test_interaction_only_movies_are_not_treated_as_popular(
    small_recall_dataset: RecallDataset,
) -> None:
    """Movie 40 has a Train interaction but zero positive feedback."""
    dataset = small_recall_dataset

    assert dataset.interaction_counts[dataset.movie_index(40)] == 1  # type: ignore[index]
    assert dataset.positive_counts[dataset.movie_index(40)] == 0  # type: ignore[index]
    assert 40 not in {movie_id for movie_id, _ in make_popular(dataset).top_items(10)}


def test_user_state_does_not_change_train_popularity(
    small_recall_dataset: RecallDataset,
) -> None:
    popular = make_popular(small_recall_dataset)
    strategy = PopularFallbackStrategy(popular, upstream=StubStrategy((99,)))
    before = popular.top_items(10)

    strategy.recommend(make_context(user_id=4, history=0, positive=0))
    strategy.recommend(make_context(user_id=1, history=5, positive=0))
    strategy.recommend(make_context(user_id=1, history=100, positive=50))

    assert popular.top_items(10) == before


def test_history_contains_only_train_rows(
    small_recall_dataset: RecallDataset,
) -> None:
    dataset = small_recall_dataset

    assert len(dataset.user_history) == 7
    assert dataset.user_history["split"].eq("train").all()
    assert "validation" not in set(dataset.user_history["split"])
    assert "test" not in set(dataset.user_history["split"])


# --------------------------------------------------------------------------- #
# D. Exceptions
# --------------------------------------------------------------------------- #


def test_empty_popular_list_is_reported_honestly() -> None:
    strategy = PopularFallbackStrategy(make_popular(empty_popular_dataset()))

    result = strategy.recommend(make_context(user_id=1, history=0, positive=0))

    assert result.recommended_items == ()
    assert result.fallback_used is True
    trace = result.execution_trace[0]
    assert trace.status is TraceStatus.DEGRADED
    assert trace.output_count == 0


def test_popular_backend_error_propagates(
    small_recall_dataset: RecallDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    popular = make_popular(small_recall_dataset)

    def boom(top_k: int) -> list[tuple[int, float]]:
        raise RuntimeError("popular backend unavailable")

    monkeypatch.setattr(popular, "top_items", boom)
    strategy = PopularFallbackStrategy(popular)

    with pytest.raises(RuntimeError, match="popular backend unavailable"):
        strategy.recommend(make_context(user_id=4, history=0, positive=0))


def test_recoverable_recall_failure_uses_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    error = RecoverableRecallError("personalized recall timed out")
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy(error=error)
    )

    result = strategy.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.RECALL_FAILURE
    assert movie_ids(result) == [30]
    trace = result.execution_trace[0]
    assert trace.status is TraceStatus.DEGRADED
    assert trace.error_type == "RecoverableRecallError"
    assert "timed out" in (trace.error_message or "")


def test_timeout_is_treated_as_recoverable(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset),
        upstream=StubStrategy(error=TimeoutError("upstream timeout")),
    )

    result = strategy.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.fallback_reason == FallbackReason.RECALL_FAILURE
    assert TimeoutError in RECOVERABLE_EXCEPTIONS


def test_unexpected_recall_error_is_not_swallowed(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset),
        upstream=StubStrategy(error=ValueError("corrupt feature schema")),
    )

    with pytest.raises(ValueError, match="corrupt feature schema"):
        strategy.recommend(make_context(user_id=1, history=10, positive=5))


def test_missing_upstream_for_positive_history_is_an_error(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    with pytest.raises(FallbackError, match="upstream BaseRecommendationStrategy"):
        strategy.recommend(make_context(user_id=1, history=10, positive=5))


def test_missing_upstream_for_normal_user_is_an_error(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    with pytest.raises(FallbackError, match="upstream BaseRecommendationStrategy"):
        strategy.recommend(make_context(user_id=1, history=100, positive=50))


def test_top_k_above_recommender_max_is_rejected(
    small_recall_dataset: RecallDataset,
) -> None:
    with pytest.raises(FallbackConfigError, match="max_top_k"):
        PopularFallbackStrategy(
            make_popular(small_recall_dataset), config=FallbackConfig(top_k=101)
        )


@pytest.mark.parametrize("config", [None, "invalid", {"top_k": 20}])
def test_constructor_rejects_invalid_config_objects(
    small_recall_dataset: RecallDataset, config: object
) -> None:
    if config is None:
        PopularFallbackStrategy(make_popular(small_recall_dataset))
        return
    with pytest.raises(FallbackError, match="config must be a FallbackConfig"):
        PopularFallbackStrategy(
            make_popular(small_recall_dataset),
            config=config,  # type: ignore[arg-type]
        )


def test_constructor_rejects_invalid_upstream(
    small_recall_dataset: RecallDataset,
) -> None:
    with pytest.raises(FallbackError, match="upstream"):
        PopularFallbackStrategy(
            make_popular(small_recall_dataset),
            upstream=object(),  # type: ignore[arg-type]
        )


def test_constructor_rejects_invalid_classifier(
    small_recall_dataset: RecallDataset,
) -> None:
    with pytest.raises(FallbackError, match="user_state_classifier"):
        PopularFallbackStrategy(
            make_popular(small_recall_dataset),
            user_state_classifier=object(),  # type: ignore[arg-type]
        )


def test_disabled_fallback_records_skipped_decision(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset),
        config=FallbackConfig(enabled=False),
    )

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.recommended_items == ()
    assert result.fallback_used is False
    assert result.recall_sources == ()
    trace = result.execution_trace[0]
    assert trace.status is TraceStatus.SKIPPED
    assert trace.metadata["decision"] == "fallback_disabled"
    assert trace.metadata["would_be_reason"] == FallbackReason.COLD_START_USER


def test_disabled_fallback_does_not_swallow_recall_failure(
    small_recall_dataset: RecallDataset,
) -> None:
    error = RecoverableRecallError("personalized recall timed out")
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset),
        config=FallbackConfig(enabled=False),
        upstream=StubStrategy(error=error),
    )

    with pytest.raises(RecoverableRecallError, match="timed out"):
        strategy.recommend(make_context(user_id=1, history=10, positive=5))


# --------------------------------------------------------------------------- #
# E. Result and trace contracts
# --------------------------------------------------------------------------- #


def test_fallback_result_marks_source_and_reason(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.COLD_START_USER
    assert result.recall_sources == (RecallSource.POPULAR,)
    assert result.model_versions == {"popular": "train-positive-users-v1"}
    assert all(
        item.recall_source is RecallSource.POPULAR for item in result.recommended_items
    )


def test_trace_records_fallback_execution(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))
    trace = result.execution_trace[0]

    assert trace.stage_name == "popular_fallback"
    assert trace.status is TraceStatus.SUCCESS
    assert trace.input_count == 3
    assert trace.output_count == 3
    assert trace.metadata["fallback_used"] is True
    assert trace.metadata["fallback_reason"] == "cold_start_user"
    assert trace.metadata["recall_source"] == "popular"
    assert trace.metadata["user_state"] == "cold_start"
    assert trace.metadata["request_top_k"] == 20
    assert trace.metadata["effective_top_k"] == 20


def test_trace_output_count_matches_items_for_direct_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=1, history=5, positive=0))

    assert result.execution_trace[0].output_count == len(result.recommended_items)


def test_trace_output_count_matches_items_for_empty_recall(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(
        make_popular(small_recall_dataset), upstream=StubStrategy(())
    )

    result = strategy.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.execution_trace[0].output_count == len(result.recommended_items)
    assert result.execution_trace[0].metadata["fallback_reason"] == "empty_recall"


def test_no_personalized_scores_are_fabricated(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    result = strategy.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.ranking_model is None
    assert result.reranking_method is None
    for item in result.recommended_items:
        assert item.ranking_score is None
        assert item.reranking_score is None
        # Popularity score (Train positive users) is exposed as a recall score,
        # never converted into a personalized ranking probability.
        assert item.recall_score == 2.0
        assert item.metadata["score_source"] == "train_positive_users"
        assert item.metadata["fallback"] is True
        assert item.metadata["fallback_reason"] == "cold_start_user"


def test_result_to_dict_is_json_serializable(
    small_recall_dataset: RecallDataset,
) -> None:
    strategy = PopularFallbackStrategy(make_popular(small_recall_dataset))

    payload = strategy.recommend(
        make_context(user_id=4, history=0, positive=0)
    ).to_dict()

    assert payload["fallback_used"] is True
    assert payload["fallback_reason"] == "cold_start_user"
    assert payload["recall_sources"] == ["popular"]
    assert payload["execution_trace"][0]["metadata"]["recall_source"] == "popular"
    assert json.loads(json.dumps(payload)) == payload
