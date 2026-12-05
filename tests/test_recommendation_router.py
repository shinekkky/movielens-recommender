"""Tests for the recommendation router (Batch 6.2.3)."""

from __future__ import annotations

import json

import pytest

from src.recall.data import RecallDataset
from src.recall.popular import PopularRecommender
from src.strategy.base import BaseRecommendationStrategy
from src.strategy.context import RecommendationContext
from src.strategy.fallback import (
    FallbackConfig,
    FallbackReason,
    PopularFallbackStrategy,
    RecoverableRecallError,
)
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
)
from src.strategy.router import (
    RecommendationRouter,
    Route,
    RouterConfig,
    RouterConfigError,
    RouterError,
    RouteStatisticsRecorder,
)
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus
from src.strategy.user_state import UserState, UserStateClassifier, UserStateConfig
from src.utils.config import Config, load_config

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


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


class StubPersonalized(BaseRecommendationStrategy):
    """Counting personalized upstream used to exercise router paths."""

    strategy_name = "stub_personalized"

    def __init__(
        self,
        movie_ids: tuple[int, ...] = (99, 98),
        *,
        error: BaseException | None = None,
        model_versions: dict[str, str] | None = None,
    ) -> None:
        self.movie_ids = movie_ids
        self.error = error
        self.model_versions = model_versions or {"item_cf": "stub-v1"}
        self.calls: list[RecommendationContext] = []
        self.last_result: RecommendationResult | None = None

    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        self.calls.append(context)
        if self.error is not None:
            raise self.error
        items = tuple(
            make_item(movie_id, rank)
            for rank, movie_id in enumerate(self.movie_ids, start=1)
        )
        result = RecommendationResult(
            user_id=context.user_id,
            recommended_items=items,
            strategy_name=self.strategy_name,
            recall_sources=(RecallSource.ITEM_CF,),
            model_versions=dict(self.model_versions),
            execution_trace=(
                StageTrace(
                    stage_name="stub_personalized",
                    status=TraceStatus.SUCCESS,
                    output_count=len(items),
                ),
            ),
            experiment_id=context.experiment_id,
            request_top_k=context.request_top_k,
        )
        self.last_result = result
        return result


class CountingFallback(PopularFallbackStrategy):
    """Fallback that counts how many times the router invoked it."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self.calls = 0

    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        self.calls += 1
        return super().recommend(context)


def stage_names(result: RecommendationResult) -> list[str]:
    return [trace.stage_name for trace in result.execution_trace]


def make_router(
    dataset: RecallDataset,
    personalized: StubPersonalized | None = None,
    *,
    fallback_config: FallbackConfig | None = None,
    router_config: RouterConfig | None = None,
    classifier: UserStateClassifier | None = None,
    stats: RouteStatisticsRecorder | None = None,
) -> tuple[RecommendationRouter, StubPersonalized, CountingFallback]:
    personalized = personalized or StubPersonalized()
    popular = PopularRecommender(dataset, default_top_k=10, max_top_k=100)
    fallback = CountingFallback(popular, config=fallback_config, upstream=personalized)
    router = RecommendationRouter(
        personalized,
        fallback,
        config=router_config,
        user_state_classifier=classifier,
        stats=stats,
    )
    return router, personalized, fallback


def movie_ids(result: RecommendationResult) -> list[int]:
    return [item.movie_id for item in result.recommended_items]


# --------------------------------------------------------------------------- #
# RouterConfig
# --------------------------------------------------------------------------- #


def test_router_config_default_matches_documented_value() -> None:
    assert RouterConfig().max_request_top_k == 100


def test_router_config_allows_none_to_disable_check() -> None:
    assert RouterConfig(max_request_top_k=None).max_request_top_k is None


@pytest.mark.parametrize("value", [0, -1, True, "100", 2.5])
def test_router_config_rejects_invalid_max_top_k(value: object) -> None:
    with pytest.raises(RouterConfigError, match="max_request_top_k"):
        RouterConfig(max_request_top_k=value)  # type: ignore[arg-type]


def test_router_config_from_mapping_rejects_unknown_fields() -> None:
    with pytest.raises(RouterConfigError, match="Unknown router config fields"):
        RouterConfig.from_mapping({"route_order": ["x"]})


def test_router_config_from_mapping_rejects_non_mapping() -> None:
    with pytest.raises(RouterConfigError, match="must be a mapping"):
        RouterConfig.from_mapping([("max_request_top_k", 10)])  # type: ignore[arg-type]


def test_router_config_from_config_reads_router_section() -> None:
    config = RouterConfig.from_config(Config({"router": {"max_request_top_k": 5}}))

    assert config.max_request_top_k == 5


def test_router_config_from_config_without_section_uses_defaults() -> None:
    assert RouterConfig.from_config(Config({})) == RouterConfig()


def test_router_config_from_config_rejects_non_mapping_section() -> None:
    with pytest.raises(RouterConfigError, match="must be a mapping"):
        RouterConfig.from_config({"router": "invalid"})


def test_router_config_to_dict_is_json_serializable() -> None:
    payload = RouterConfig().to_dict()

    assert payload == {"max_request_top_k": 100}
    assert json.loads(json.dumps(payload)) == payload


def test_strategy_yaml_loads_router_section() -> None:
    config = RouterConfig.from_config(load_config("configs/strategy.yaml"))

    assert config.max_request_top_k == 100


def test_fallback_and_user_state_yaml_sections_still_load() -> None:
    from src.strategy.fallback import FallbackConfig as FC
    from src.strategy.user_state import UserStateConfig as USC

    raw = load_config("configs/strategy.yaml")

    assert USC.from_config(raw) == USC()
    assert FC.from_config(raw) == FC()


# --------------------------------------------------------------------------- #
# Wiring validation
# --------------------------------------------------------------------------- #


def test_router_rejects_non_strategy_personalized(
    small_recall_dataset: RecallDataset,
) -> None:
    popular = PopularRecommender(small_recall_dataset)
    fallback = PopularFallbackStrategy(popular)

    with pytest.raises(RouterConfigError, match="personalized must be"):
        RecommendationRouter(object(), fallback)  # type: ignore[arg-type]


def test_router_rejects_non_fallback_object(
    small_recall_dataset: RecallDataset,
) -> None:
    with pytest.raises(RouterConfigError, match="fallback must be"):
        RecommendationRouter(StubPersonalized(), object())  # type: ignore[arg-type]


def test_router_rejects_fallback_without_upstream(
    small_recall_dataset: RecallDataset,
) -> None:
    popular = PopularRecommender(small_recall_dataset)
    fallback = PopularFallbackStrategy(popular)
    personalized = StubPersonalized()

    with pytest.raises(RouterConfigError, match="fallback.upstream"):
        RecommendationRouter(personalized, fallback)


def test_router_rejects_mismatched_fallback_upstream(
    small_recall_dataset: RecallDataset,
) -> None:
    popular = PopularRecommender(small_recall_dataset)
    fallback = PopularFallbackStrategy(popular, upstream=StubPersonalized())
    personalized = StubPersonalized()

    with pytest.raises(RouterConfigError, match="same personalized strategy"):
        RecommendationRouter(personalized, fallback)


def test_router_rejects_mismatched_classifier_thresholds(
    small_recall_dataset: RecallDataset,
) -> None:
    popular = PopularRecommender(small_recall_dataset)
    personalized = StubPersonalized()
    fallback = PopularFallbackStrategy(popular, upstream=personalized)
    strict = UserStateClassifier(UserStateConfig(low_activity_max_history=5))

    with pytest.raises(RouterConfigError, match="thresholds must match"):
        RecommendationRouter(personalized, fallback, user_state_classifier=strict)


def test_router_accepts_matching_classifier_thresholds(
    small_recall_dataset: RecallDataset,
) -> None:
    classifier = UserStateClassifier(UserStateConfig(low_activity_max_history=5))
    popular = PopularRecommender(small_recall_dataset)
    personalized = StubPersonalized()
    fallback = PopularFallbackStrategy(
        popular, upstream=personalized, user_state_classifier=classifier
    )

    router = RecommendationRouter(
        personalized, fallback, user_state_classifier=classifier
    )

    assert router.user_state_classifier is classifier


def test_router_rejects_invalid_config_object(
    small_recall_dataset: RecallDataset,
) -> None:
    _, _, fallback = make_router(small_recall_dataset)

    with pytest.raises(RouterConfigError, match="config must be a RouterConfig"):
        RecommendationRouter(
            StubPersonalized(),
            fallback,
            config={"max_request_top_k": 1},  # type: ignore[arg-type]
        )


def test_router_is_a_valid_strategy(small_recall_dataset: RecallDataset) -> None:
    router, _, _ = make_router(small_recall_dataset)

    assert isinstance(router, BaseRecommendationStrategy)
    assert router.strategy_name == "recommendation_router"


# --------------------------------------------------------------------------- #
# Routing table
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("history", "positive", "expected"),
    [
        (0, 0, Route.DIRECT_FALLBACK),
        (5, 0, Route.DIRECT_FALLBACK),
        (10, 5, Route.PERSONALIZED_WITH_FALLBACK),
        (100, 50, Route.PERSONALIZED),
    ],
)
def test_route_for_matches_routing_table(
    small_recall_dataset: RecallDataset,
    history: int,
    positive: int,
    expected: Route,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    assert router.route_for(make_context(history=history, positive=positive)) is (
        expected
    )


def test_route_uses_context_activity_level_when_present(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)
    context = make_context(
        history=0,
        positive=0,
        activity_level=UserState.NORMAL_ACTIVITY.value,
    )

    assert router.route_for(context) is Route.PERSONALIZED


def test_resolve_state_matches_classifier_without_reading_data(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)
    classifier = UserStateClassifier()

    for history, positive in [(0, 0), (5, 0), (10, 5), (100, 50)]:
        context = make_context(history=history, positive=positive)
        assert router.resolve_state(context) is classifier.classify(history, positive)


def test_unknown_activity_level_is_rejected(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    with pytest.raises(RouterError, match="Unknown user_activity_level"):
        router.recommend(make_context(activity_level="exploded"))


def test_request_top_k_above_router_max_is_rejected(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    with pytest.raises(RouterError, match="max_request_top_k"):
        router.recommend(make_context(request_top_k=101))


def test_request_top_k_check_can_be_disabled(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(
        small_recall_dataset, router_config=RouterConfig(max_request_top_k=None)
    )

    result = router.recommend(make_context(request_top_k=150))

    assert result.request_top_k == 150


# --------------------------------------------------------------------------- #
# Route execution: COLD_START / LOW_ACTIVITY without positives
# --------------------------------------------------------------------------- #


def test_cold_start_routes_to_popular_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    router, personalized, fallback = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.COLD_START_USER
    assert result.recall_sources == (RecallSource.POPULAR,)
    assert movie_ids(result) == [10, 20, 30]
    assert personalized.calls == []
    assert fallback.calls == 1


def test_cold_start_simulation_excludes_dataset_seen_items(
    small_recall_dataset: RecallDataset,
) -> None:
    """User 1 has Train history; the isolated cold-start context still filters it."""
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=0, positive=0))

    assert movie_ids(result) == [30]
    assert result.filtering_statistics["seen_removed"] == 2


def test_low_activity_without_positive_routes_to_popular_fallback(
    small_recall_dataset: RecallDataset,
) -> None:
    router, personalized, fallback = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=5, positive=0))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.NO_POSITIVE_HISTORY
    assert movie_ids(result) == [30]
    assert personalized.calls == []
    assert fallback.calls == 1


# --------------------------------------------------------------------------- #
# Route execution: LOW_ACTIVITY with positives
# --------------------------------------------------------------------------- #


def test_low_activity_with_positives_preserves_personalization(
    small_recall_dataset: RecallDataset,
) -> None:
    router, personalized, fallback = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.strategy_name == "stub_personalized"
    assert movie_ids(result) == [99, 98]
    assert result.fallback_used is False
    assert result.model_versions == {"item_cf": "stub-v1"}
    assert len(personalized.calls) == 1
    assert fallback.calls == 1


def test_low_activity_empty_recall_falls_back_once(
    small_recall_dataset: RecallDataset,
) -> None:
    personalized = StubPersonalized(movie_ids=())
    router, personalized, fallback = make_router(small_recall_dataset, personalized)

    result = router.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.EMPTY_RECALL
    assert movie_ids(result) == [30]
    # Personalized recall and popular fallback each ran exactly once.
    assert len(personalized.calls) == 1
    assert fallback.calls == 1


def test_low_activity_recoverable_failure_falls_back(
    small_recall_dataset: RecallDataset,
) -> None:
    error = RecoverableRecallError("personalized recall timed out")
    personalized = StubPersonalized(error=error)
    router, personalized, _fallback = make_router(small_recall_dataset, personalized)

    result = router.recommend(make_context(user_id=1, history=10, positive=5))

    assert result.fallback_used is True
    assert result.fallback_reason == FallbackReason.RECALL_FAILURE
    assert movie_ids(result) == [30]
    assert len(personalized.calls) == 1
    failed = [
        trace
        for trace in result.execution_trace
        if trace.stage_name == "personalized_recall"
        and trace.status is TraceStatus.FAILED
    ]
    assert len(failed) == 1
    assert failed[0].error_type == "RecoverableRecallError"
    assert "timed out" in (failed[0].error_message or "")


# --------------------------------------------------------------------------- #
# Route execution: NORMAL_ACTIVITY
# --------------------------------------------------------------------------- #


def test_normal_activity_preserves_personalization(
    small_recall_dataset: RecallDataset,
) -> None:
    router, personalized, fallback = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=100, positive=50))

    assert result.strategy_name == "stub_personalized"
    assert movie_ids(result) == [99, 98]
    assert result.fallback_used is False
    assert len(personalized.calls) == 1
    assert fallback.calls == 0


def test_normal_activity_empty_recall_is_preserved(
    small_recall_dataset: RecallDataset,
) -> None:
    personalized = StubPersonalized(movie_ids=())
    router, personalized, fallback = make_router(small_recall_dataset, personalized)

    result = router.recommend(make_context(user_id=1, history=100, positive=50))

    assert result.recommended_items == ()
    assert result.fallback_used is False
    assert fallback.calls == 0


def test_normal_activity_unrecoverable_error_propagates(
    small_recall_dataset: RecallDataset,
) -> None:
    personalized = StubPersonalized(error=ValueError("corrupt feature schema"))
    router, _, _ = make_router(small_recall_dataset, personalized)

    with pytest.raises(ValueError, match="corrupt feature schema") as excinfo:
        router.recommend(make_context(user_id=1, history=100, positive=50))

    traces = excinfo.value.router_traces
    assert [trace.stage_name for trace in traces] == [
        "user_state_classification",
        "strategy_selection",
        "personalized_recall",
    ]
    assert traces[-1].status is TraceStatus.FAILED
    assert traces[-1].error_type == "ValueError"


def test_normal_activity_recoverable_error_also_propagates(
    small_recall_dataset: RecallDataset,
) -> None:
    personalized = StubPersonalized(error=TimeoutError("upstream timeout"))
    router, _, _ = make_router(small_recall_dataset, personalized)

    with pytest.raises(TimeoutError, match="upstream timeout") as excinfo:
        router.recommend(make_context(user_id=1, history=100, positive=50))

    assert excinfo.value.router_traces[-1].error_type == "TimeoutError"


def test_popular_backend_failure_propagates_with_trace(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, fallback = make_router(small_recall_dataset)
    popular = fallback.popular_recommender

    def boom(top_k: int) -> list[tuple[int, float]]:
        raise RuntimeError("popular backend unavailable")

    popular.top_items = boom  # type: ignore[method-assign]

    with pytest.raises(RuntimeError, match="popular backend unavailable") as excinfo:
        router.recommend(make_context(user_id=4, history=0, positive=0))

    traces = excinfo.value.router_traces
    assert traces[-1].stage_name == "fallback_execution"
    assert traces[-1].status is TraceStatus.FAILED
    assert traces[-1].error_type == "RuntimeError"


# --------------------------------------------------------------------------- #
# Trace structure
# --------------------------------------------------------------------------- #


def test_direct_fallback_trace_stage_order(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))

    assert stage_names(result) == [
        "user_state_classification",
        "strategy_selection",
        "personalized_recall",
        "popular_fallback",
        "fallback_decision",
        "final_result",
    ]
    assert result.execution_trace[2].status is TraceStatus.SKIPPED
    assert result.execution_trace[3].metadata["fallback_reason"] == "cold_start_user"
    assert result.execution_trace[4].status is TraceStatus.SUCCESS
    assert result.execution_trace[4].metadata["decision"] == "fallback_executed"


def test_personalized_with_fallback_preserved_trace_order(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=10, positive=5))

    assert stage_names(result) == [
        "user_state_classification",
        "strategy_selection",
        "stub_personalized",
        "popular_fallback",
        "personalized_recall",
        "fallback_decision",
        "final_result",
    ]
    assert result.execution_trace[-3].status is TraceStatus.SUCCESS
    assert result.execution_trace[-2].status is TraceStatus.SKIPPED
    assert result.execution_trace[-2].metadata["decision"] == "personalized_preserved"


def test_empty_recall_trace_statuses(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset, StubPersonalized(movie_ids=()))

    result = router.recommend(make_context(user_id=1, history=10, positive=5))

    by_stage = {trace.stage_name: trace for trace in result.execution_trace}
    assert by_stage["personalized_recall"].status is TraceStatus.DEGRADED
    assert by_stage["personalized_recall"].metadata["outcome"] == "empty_recall"
    # The fallback trace marks the degraded recall->popular path itself.
    assert by_stage["popular_fallback"].status is TraceStatus.DEGRADED
    assert by_stage["fallback_decision"].status is TraceStatus.SUCCESS
    assert by_stage["final_result"].status is TraceStatus.SUCCESS


def test_normal_activity_trace_order_and_decision(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=1, history=100, positive=50))

    assert stage_names(result) == [
        "user_state_classification",
        "strategy_selection",
        "stub_personalized",
        "personalized_recall",
        "fallback_decision",
        "final_result",
    ]
    decision = result.execution_trace[-2]
    assert decision.status is TraceStatus.SKIPPED
    assert decision.metadata["decision"] == "not_applicable"


def test_trace_timestamps_are_non_decreasing(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))

    stamps = [trace.started_at for trace in result.execution_trace]
    assert all(stamp is not None for stamp in stamps)
    assert stamps == sorted(stamps)


def test_classification_trace_records_state_and_source(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))
    trace = result.execution_trace[0]

    assert trace.metadata["user_state"] == "cold_start"
    assert trace.metadata["source"] == "classifier"
    assert trace.metadata["user_history_count"] == 0


def test_final_result_trace_matches_output(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))
    final = result.execution_trace[-1]

    assert final.stage_name == "final_result"
    assert final.output_count == len(result.recommended_items)
    assert final.metadata["fallback_used"] is True
    assert final.metadata["producing_strategy"] == "popular_fallback"


def test_result_to_dict_is_json_serializable(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    payload = router.recommend(make_context(user_id=4, history=0, positive=0)).to_dict()

    assert payload["fallback_used"] is True
    assert payload["execution_trace"][0]["stage_name"] == "user_state_classification"
    assert json.loads(json.dumps(payload)) == payload


# --------------------------------------------------------------------------- #
# Result consistency
# --------------------------------------------------------------------------- #


def test_top_k_limit_is_enforced(small_recall_dataset: RecallDataset) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(
        make_context(user_id=4, history=0, positive=0, request_top_k=2)
    )

    assert len(result.recommended_items) == 2
    assert result.request_top_k == 2


def test_misbehaving_personalized_top_k_is_surfaced(
    small_recall_dataset: RecallDataset,
) -> None:
    """A strategy ignoring request_top_k must fail loudly, not silently pass."""
    router, _, _ = make_router(small_recall_dataset)
    oversized = RecommendationResult(
        user_id=1,
        recommended_items=(make_item(1, 1), make_item(2, 2), make_item(3, 3)),
        strategy_name="greedy",
        recall_sources=(RecallSource.ITEM_CF,),
    )

    def broken(context: RecommendationContext) -> RecommendationResult:
        return oversized

    router.personalized.recommend = broken  # type: ignore[method-assign]

    with pytest.raises(Exception, match="exceeding"):
        router.recommend(
            make_context(user_id=1, history=100, positive=50, request_top_k=1)
        )


def test_no_personalized_scores_are_fabricated(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(make_context(user_id=4, history=0, positive=0))

    for item in result.recommended_items:
        assert item.ranking_score is None
        assert item.reranking_score is None
        assert item.recall_source is RecallSource.POPULAR


def test_context_is_not_modified_by_routing(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(small_recall_dataset)
    context = make_context(user_id=4, history=0, positive=0, experiment_id="exp-9")

    router.recommend(context)

    assert context.user_id == 4
    assert context.user_history_count == 0
    assert context.user_positive_history_count == 0
    assert context.request_top_k == 20
    assert context.user_activity_level is None
    assert context.experiment_id == "exp-9"


def test_upstream_result_object_is_not_mutated(
    small_recall_dataset: RecallDataset,
) -> None:
    personalized = StubPersonalized()
    router, personalized, _ = make_router(small_recall_dataset, personalized)
    context = make_context(user_id=1, history=10, positive=5)

    router.recommend(context)

    # The result object the stub returned keeps exactly its own trace; the
    # router attaches its orchestration trail via an immutable copy.
    assert personalized.last_result is not None
    assert stage_names(personalized.last_result) == ["stub_personalized"]


def test_experiment_id_is_propagated(small_recall_dataset: RecallDataset) -> None:
    router, _, _ = make_router(small_recall_dataset)

    result = router.recommend(
        make_context(user_id=4, history=0, positive=0, experiment_id="exp-42")
    )

    assert result.experiment_id == "exp-42"


def test_disabled_fallback_yields_empty_result_with_traces(
    small_recall_dataset: RecallDataset,
) -> None:
    router, _, _ = make_router(
        small_recall_dataset, fallback_config=FallbackConfig(enabled=False)
    )

    result = router.recommend(make_context(user_id=4, history=0, positive=0))

    assert result.recommended_items == ()
    assert result.fallback_used is False
    by_stage = {trace.stage_name: trace for trace in result.execution_trace}
    assert by_stage["fallback_decision"].status is TraceStatus.SKIPPED
    assert by_stage["fallback_decision"].metadata["decision"] == "fallback_disabled"
    assert by_stage["final_result"].status is TraceStatus.DEGRADED


# --------------------------------------------------------------------------- #
# RouteStatisticsRecorder
# --------------------------------------------------------------------------- #


def test_recorder_rejects_invalid_catalog_size() -> None:
    with pytest.raises(RouterConfigError, match="catalog_size"):
        RouteStatisticsRecorder(catalog_size=0)


def test_recorder_rejects_invalid_state() -> None:
    recorder = RouteStatisticsRecorder()

    with pytest.raises(RouterError, match="Unknown user state"):
        recorder.record("exploded", make_context(), _dummy_result())


def _dummy_result() -> RecommendationResult:
    popular_item = RecommendationItem(
        movie_id=10,
        final_rank=1,
        recall_contributions=(
            RecallContribution(source=RecallSource.POPULAR, rank=1, score=2.0),
        ),
    )
    return RecommendationResult(
        user_id=1,
        recommended_items=(popular_item,),
        strategy_name="popular_fallback",
        recall_sources=(RecallSource.POPULAR,),
        fallback_used=True,
        fallback_reason="cold_start_user",
    )


def test_recorder_rejects_invalid_inputs() -> None:
    recorder = RouteStatisticsRecorder()

    with pytest.raises(RouterError, match="context must be"):
        recorder.record(UserState.COLD_START, object(), _dummy_result())  # type: ignore[arg-type]
    with pytest.raises(RouterError, match="result must be"):
        recorder.record(UserState.COLD_START, make_context(), object())  # type: ignore[arg-type]


def test_router_statistics_cover_all_states(
    small_recall_dataset: RecallDataset,
) -> None:
    stats = RouteStatisticsRecorder(catalog_size=4)
    router, _, _ = make_router(small_recall_dataset, stats=stats)

    # Cold start: same user twice -> users=1, requests=2.
    router.recommend(make_context(user_id=4, history=0, positive=0))
    router.recommend(make_context(user_id=4, history=0, positive=0))
    # Low activity without positives.
    router.recommend(make_context(user_id=1, history=5, positive=0))
    # Low activity with positives (personalized preserved, 2 items).
    router.recommend(make_context(user_id=1, history=10, positive=5))
    # Normal activity (personalized preserved, 2 items).
    router.recommend(make_context(user_id=2, history=100, positive=50))

    summary = stats.summary()

    assert summary["kind"] == "offline_simulation"
    assert summary["requests_total"] == 5
    assert summary["users_total"] == 3

    cold = summary["per_state"]["cold_start"]
    assert cold["users"] == 1
    assert cold["requests"] == 2
    assert cold["fallback_triggered"] == 2
    assert cold["personalized_usage_rate"] == 0.0
    assert cold["fallback_rate"] == 1.0
    assert cold["items_returned"] == 6

    low = summary["per_state"]["low_activity"]
    assert low["requests"] == 2
    assert low["personalized_used"] == 1
    assert low["fallback_triggered"] == 1
    assert low["personalized_usage_rate"] == 0.5
    assert low["items_returned"] == 3

    normal = summary["per_state"]["normal_activity"]
    assert normal["requests"] == 1
    assert normal["personalized_used"] == 1
    assert normal["fallback_rate"] == 0.0
    assert normal["items_returned"] == 2

    assert summary["popular"]["distinct_movie_ids"] == 3
    assert summary["popular"]["catalog_size"] == 4
    assert summary["popular"]["coverage"] == 0.75
    assert summary["result_size_distribution"] == {"1": 1, "2": 2, "3": 2}


def test_summary_is_json_serializable(small_recall_dataset: RecallDataset) -> None:
    stats = RouteStatisticsRecorder()
    router, _, _ = make_router(small_recall_dataset, stats=stats)

    router.recommend(make_context(user_id=4, history=0, positive=0))
    payload = stats.summary()

    assert json.loads(json.dumps(payload)) == payload


def test_failed_requests_are_not_recorded(
    small_recall_dataset: RecallDataset,
) -> None:
    stats = RouteStatisticsRecorder()
    router, _, _ = make_router(
        small_recall_dataset, StubPersonalized(error=ValueError("boom")), stats=stats
    )

    with pytest.raises(ValueError, match="boom"):
        router.recommend(make_context(user_id=1, history=100, positive=50))

    assert stats.summary()["requests_total"] == 0


def test_recorder_without_catalog_reports_no_coverage() -> None:
    recorder = RouteStatisticsRecorder()

    recorder.record(
        UserState.COLD_START,
        make_context(user_id=4),
        _dummy_result(),
    )
    summary = recorder.summary()

    assert summary["popular"]["coverage"] is None
    assert summary["popular"]["distinct_movie_ids"] == 1
