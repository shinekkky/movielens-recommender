"""Tests for the offline router evaluation pipeline (Batch 6.2.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.evaluation.metrics import recall_at_k
from src.evaluation.router_pipeline import (
    PIPELINE_ARTIFACTS,
    SCHEME_FUSION,
    SCHEME_POPULAR,
    SCHEME_ROUTER,
    PipelineError,
    WindowFusionStrategy,
    aggregate_evaluations,
    build_window_schemes,
    compute_request_states,
    evaluate_window,
    scheme_metrics_frame,
    scheme_state_metrics_frame,
)
from src.recall.data import RecallDataset, dataset_from_frames
from src.strategy.user_state import UserState, UserStateClassifier, UserStateConfig
from src.utils.config import load_config

# --------------------------------------------------------------------------- #
# Synthetic window data
# --------------------------------------------------------------------------- #

USER_IDS = (1, 2, 3, 4)
MOVIE_IDS = (10, 20, 30, 40)


def make_history_frame() -> pd.DataFrame:
    """Two users with pre-cutoff history, two with none."""
    return pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3],
            "movie_id": [10, 20, 40, 10, 30, 20],
            "rating": [5, 4, 2, 5, 4, 4],
            "timestamp": [1, 2, 3, 1, 2, 1],
        }
    )


def make_window_dataset(history: pd.DataFrame | None = None) -> RecallDataset:
    """Full-mapping dataset whose matrices reflect the given history only."""
    history = make_history_frame() if history is None else history
    interaction_rows: list[int] = []
    interaction_cols: list[int] = []
    positive_rows: list[int] = []
    positive_cols: list[int] = []
    user_index = {user: index for index, user in enumerate(USER_IDS)}
    movie_index = {movie: index for index, movie in enumerate(MOVIE_IDS)}
    for row in history.itertuples(index=False):
        interaction_rows.append(user_index[int(row.user_id)])
        interaction_cols.append(movie_index[int(row.movie_id)])
        if int(row.rating) >= 4:
            positive_rows.append(user_index[int(row.user_id)])
            positive_cols.append(movie_index[int(row.movie_id)])
    shape = (len(USER_IDS), len(MOVIE_IDS))
    interaction = csr_matrix(
        (
            np.ones(len(interaction_rows), dtype=np.float32),
            (interaction_rows, interaction_cols),
        ),
        shape=shape,
    )
    positive = csr_matrix(
        (np.ones(len(positive_rows), dtype=np.float32), (positive_rows, positive_cols)),
        shape=shape,
    )
    return dataset_from_frames(
        user_mapping=IdMapping("user", "test", USER_IDS),
        movie_mapping=IdMapping("movie", "test", MOVIE_IDS),
        interaction=interaction,
        positive=positive,
        user_history=history.assign(split="train"),
        movies=pd.DataFrame({"movie_id": list(MOVIE_IDS)}),
    )


def make_relevant() -> dict[int, set[int]]:
    """Validation positives: strictly future, used as labels only."""
    return {
        1: {30, 40},
        2: {20, 40},
        3: {10, 40},
        4: {10, 20},
    }


def make_states(
    dataset: RecallDataset,
    classifier: UserStateClassifier | None = None,
    user_ids: tuple[int, ...] | None = USER_IDS,
):
    classifier = classifier or UserStateClassifier()
    frame = dataset.user_history[["user_id", "rating"]]
    return compute_request_states(
        frame, positive_threshold=4, classifier=classifier, user_ids=user_ids
    )


def build_test_schemes(dataset: RecallDataset):
    base_config = load_config()
    strategy_config = load_config("configs/strategy.yaml")
    # ALS is exercised in the real experiment; unit tests keep the scheme set
    # training-free for speed and determinism.
    return build_window_schemes(
        dataset,
        base_config,
        strategy_config,
        sources=("popular", "item_cf", "user_cf"),
    )


# --------------------------------------------------------------------------- #
# PIPELINE_ARTIFACTS boundary
# --------------------------------------------------------------------------- #


def test_pipeline_artifacts_exclude_test_data() -> None:
    basenames = {name.lower() for name in PIPELINE_ARTIFACTS}

    assert "train.parquet" in basenames
    assert "validation.parquet" in basenames
    assert not any(name.startswith("test") for name in basenames)
    assert not any("test" in name for name in basenames)


# --------------------------------------------------------------------------- #
# Request-time state identification
# --------------------------------------------------------------------------- #


def test_request_states_use_pre_cutoff_history_only() -> None:
    dataset = make_window_dataset()
    states = make_states(dataset)

    # From make_history_frame: user 1 has 3 interactions (2 positives),
    # user 2 has 2 (2 positives), user 3 has 1 (1 positive), user 4 none.
    assert states[1].history_count == 3
    assert states[1].positive_count == 2
    assert states[1].state is UserState.LOW_ACTIVITY  # 3 <= low_activity_max_history
    assert states[2].history_count == 2
    assert states[4].history_count == 0
    assert states[4].state is UserState.COLD_START


def test_states_follow_classifier_thresholds() -> None:
    dataset = make_window_dataset()
    # With max_history=1, user 2 (2 interactions, 2 positives) becomes normal.
    classifier = UserStateClassifier(UserStateConfig(low_activity_max_history=1))
    states = make_states(dataset, classifier)

    assert states[2].state is UserState.NORMAL_ACTIVITY
    default_states = make_states(dataset, UserStateClassifier())

    assert default_states[2].state is UserState.LOW_ACTIVITY


def test_validation_labels_do_not_affect_user_states() -> None:
    dataset = make_window_dataset()
    states = make_states(dataset)

    # User 4 has zero Train history but a large Validation positive set; the
    # labels must not turn it into a personalized user.
    assert states[4].state is UserState.COLD_START
    assert make_relevant()[4] == {10, 20}

    # Recomputing with a differently labelled validation frame changes nothing:
    # compute_request_states has no validation input at all.
    same = make_states(dataset)
    assert same == states


def test_request_states_reject_frames_without_ratings() -> None:
    with pytest.raises(PipelineError, match="missing columns"):
        compute_request_states(
            pd.DataFrame({"user_id": [1]}),
            positive_threshold=4,
            classifier=UserStateClassifier(),
        )


# --------------------------------------------------------------------------- #
# Scheme construction and routing paths
# --------------------------------------------------------------------------- #


def test_build_window_schemes_returns_three_schemes() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)

    assert set(schemes) == {SCHEME_POPULAR, SCHEME_FUSION, SCHEME_ROUTER}
    assert schemes[SCHEME_POPULAR].kind == "popular_baseline"
    assert schemes[SCHEME_FUSION].kind == "personalized_fusion"
    assert schemes[SCHEME_ROUTER].kind == "router"
    assert schemes[SCHEME_ROUTER].strategy is not None


def test_router_scheme_calls_the_real_router() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    from src.strategy.router import RecommendationRouter

    assert isinstance(schemes[SCHEME_ROUTER].strategy, RecommendationRouter)


def test_cold_start_router_output_equals_popular_baseline() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    cold_user = 4
    assert states[cold_user].state is UserState.COLD_START
    baseline = schemes[SCHEME_POPULAR].recommend(cold_user, 20, 0, 0)
    routed = schemes[SCHEME_ROUTER].recommend(cold_user, 20, 0, 0)

    assert routed == baseline == [10, 20, 30]


def test_low_activity_without_positives_routes_to_popular() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    # User 3: 1 interaction, 1 positive -> with default thresholds this is
    # LOW_ACTIVITY with positive history, so it routes personalized. Build a
    # no-positive variant by hand instead.
    history = pd.DataFrame(
        {
            "user_id": [3, 3, 1],
            "movie_id": [20, 40, 10],
            "rating": [2, 3, 5],
            "timestamp": [1, 2, 1],
        }
    )
    dataset = make_window_dataset(history)
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    assert states[3].positive_count == 0
    assert states[3].state is UserState.LOW_ACTIVITY
    routed = schemes[SCHEME_ROUTER].recommend(3, 20, states[3].history_count, 0)
    baseline = schemes[SCHEME_POPULAR].recommend(3, 20, states[3].history_count, 0)

    assert routed == baseline


def test_normal_activity_user_keeps_personalized_output() -> None:
    # Give user 4 enough Train history to be normal activity, seeing only
    # items 10 and 20 so the personalized path still has new items.
    history = make_history_frame()
    extra = pd.DataFrame(
        {
            "user_id": [4] * 25,
            "movie_id": [10, 20] * 12 + [10],
            "rating": [5, 4] * 12 + [4],
            "timestamp": list(range(25)),
        }
    )
    history = pd.concat([history, extra], ignore_index=True)
    dataset = make_window_dataset(history)
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    assert states[4].state is UserState.NORMAL_ACTIVITY
    router = schemes[SCHEME_ROUTER].strategy
    from src.strategy.context import RecommendationContext

    result = router.recommend(
        RecommendationContext(
            user_id=4,
            user_history_count=states[4].history_count,
            user_positive_history_count=states[4].positive_count,
            candidate_count=0,
            request_top_k=20,
            available_recall_sources=("popular",),
            user_activity_level=UserState.NORMAL_ACTIVITY.value,
        )
    )

    # Normal-activity users are never overridden by popular fallback.
    assert result.strategy_name == "window_fusion"
    assert result.fallback_used is False
    assert len(result.recommended_items) > 0
    routed = schemes[SCHEME_ROUTER].recommend(
        4, 20, states[4].history_count, states[4].positive_count
    )
    assert routed == [item.movie_id for item in result.recommended_items]


def test_validation_labels_do_not_affect_popularity() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)

    # Popularity comes from the window positive matrix only; Validation sets
    # are passed to the evaluator afterwards and cannot change the lists.
    assert schemes[SCHEME_POPULAR].recommend(4, 20, 0, 0) == [10, 20, 30]
    assert dataset.positive_counts[dataset.movie_index(40)] == 0  # type: ignore[index]


# --------------------------------------------------------------------------- #
# Window evaluation
# --------------------------------------------------------------------------- #


def test_evaluate_window_keeps_empty_results_in_sample() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    # User 2 has seen every catalog item; the personalized scheme cannot
    # recommend anything, but user 4's personalized scheme is popular for the
    # router path. Force an empty baseline by a user who saw everything.
    history = pd.DataFrame(
        {
            "user_id": [2, 2, 2, 2, 4],
            "movie_id": [10, 20, 30, 40, 10],
            "rating": [5, 4, 4, 5, 4],
            "timestamp": [1, 2, 3, 4, 1],
        }
    )
    dataset = make_window_dataset(history)
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)
    relevant = {2: {10}, 4: {20}}

    evaluation = evaluate_window(
        window_id="w0",
        window_dataset=dataset,
        schemes=schemes,
        states=states,
        relevant=relevant,
        users=[2, 4],
        k_list=(10, 20),
        request_top_k=20,
    )

    baseline = evaluation.accounting[SCHEME_POPULAR]
    assert baseline["requests"] == 2
    assert baseline["empty_results"] == 1  # user 2 saw everything
    # The empty-result user is still evaluated with zero metrics, not dropped.
    user_rows = [
        row
        for row in evaluation.rows
        if row["scheme"] == SCHEME_POPULAR and row["user_id"] == 2
    ]
    assert len(user_rows) == 2  # one row per k
    assert all(row["recall"] == 0.0 for row in user_rows)
    assert recall_at_k([], {10}, 10) == 0.0


def test_evaluate_window_metrics_and_coverage() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)
    relevant = make_relevant()

    evaluation = evaluate_window(
        window_id="w0",
        window_dataset=dataset,
        schemes=schemes,
        states=states,
        relevant=relevant,
        users=[1, 2, 3, 4],
        k_list=(10, 20),
        request_top_k=20,
    )

    assert evaluation.universe_size == 3  # items 10, 20, 30 have Train positives
    frame = scheme_metrics_frame(evaluation)
    popular_rows = [row for row in frame if row["scheme"] == SCHEME_POPULAR]
    assert {row["k"] for row in popular_rows} == {10, 20}
    for row in popular_rows:
        # Popular list [10, 20, 30]; every user has one relevant item in it.
        assert 0.0 < row["recall"] <= 1.0
        assert row["coverage"] == row["distinct_items"] / 3

    state_frame = scheme_state_metrics_frame(evaluation)
    router_cold = [
        row
        for row in state_frame
        if row["scheme"] == SCHEME_ROUTER and row["state"] == UserState.COLD_START.value
    ]
    assert router_cold  # user 4 is cold start in every scheme


def test_evaluate_window_rejects_unknown_users() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    with pytest.raises(PipelineError, match="relevant sets"):
        evaluate_window(
            window_id="w0",
            window_dataset=dataset,
            schemes=schemes,
            states=states,
            relevant=make_relevant(),
            users=[99],
            k_list=(10,),
            request_top_k=10,
        )
    with pytest.raises(PipelineError, match="request-time states"):
        evaluate_window(
            window_id="w0",
            window_dataset=dataset,
            schemes=schemes,
            states={},
            relevant=make_relevant(),
            users=[1],
            k_list=(10,),
            request_top_k=10,
        )


def test_evaluate_window_requires_top_k_covering_k_list() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    with pytest.raises(PipelineError, match="must cover"):
        evaluate_window(
            window_id="w0",
            window_dataset=dataset,
            schemes=schemes,
            states=states,
            relevant=make_relevant(),
            users=[1],
            k_list=(10, 20),
            request_top_k=10,
        )


# --------------------------------------------------------------------------- #
# Multi-window aggregation and statistics
# --------------------------------------------------------------------------- #


def run_two_windows() -> tuple[list, dict]:
    relevant = make_relevant()
    evaluations = []
    for window_id in ("global_q0.10", "global_q0.20"):
        # Each window gets its own schemes (and therefore its own router and
        # statistics recorder), exactly like the real per-window pipeline.
        dataset = make_window_dataset()
        schemes = build_test_schemes(dataset)
        states = make_states(dataset)
        evaluations.append(
            evaluate_window(
                window_id=window_id,
                window_dataset=dataset,
                schemes=schemes,
                states=states,
                relevant=relevant,
                users=[1, 2, 3, 4],
                k_list=(10, 20),
                request_top_k=20,
            )
        )
    aggregate = aggregate_evaluations(evaluations, full_universe_size=4)
    return evaluations, aggregate


def test_aggregate_sums_requests_and_preserves_windows() -> None:
    windows, aggregate = run_two_windows()

    for scheme in (SCHEME_POPULAR, SCHEME_FUSION, SCHEME_ROUTER):
        assert aggregate["overall"][scheme]["requests"] == 8  # 2 windows x 4 users
        assert aggregate["overall"][scheme]["users"] == 4
        for evaluation in windows:
            assert evaluation.accounting[scheme]["requests"] == 4
    assert aggregate["overall"][SCHEME_ROUTER]["pooled_coverage_at_k"]["10"] <= 1.0


def test_aggregate_distinguishes_users_requests_items() -> None:
    _windows, aggregate = run_two_windows()

    router = aggregate["overall"][SCHEME_ROUTER]
    assert router["users"] == 4
    assert router["requests"] == 8
    assert router["items_returned"] > router["requests"]


def test_route_summary_merges_windows_and_counts_reasons() -> None:
    _windows, aggregate = run_two_windows()

    summary = aggregate["route_summary"]
    assert summary is not None
    assert summary["kind"] == "offline_simulation"
    assert summary["requests_total"] == 8
    # Only user 4 (zero Train history at the synthetic cutoff) is cold start;
    # users 1-3 have positive history and take the personalized path.
    assert summary["routes"]["direct_fallback"] == 2
    assert summary["routes"]["personalized_with_fallback"] == 6
    assert summary["fallback_reasons"] == {"cold_start_user": 2}
    cold = summary["per_state"]["cold_start"]
    assert cold["requests"] == 2
    assert cold["fallback_rate"] == 1.0
    low = summary["per_state"]["low_activity"]
    assert low["requests"] == 6
    assert low["fallback_rate"] == 0.0


def test_route_summary_per_window_is_recorded() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)

    evaluation = evaluate_window(
        window_id="w0",
        window_dataset=dataset,
        schemes=schemes,
        states=states,
        relevant=make_relevant(),
        users=[1, 2, 3, 4],
        k_list=(10,),
        request_top_k=10,
    )

    assert evaluation.route_summary is not None
    assert evaluation.route_summary["requests_total"] == 4


def test_aggregate_rejects_mismatched_windows() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    states = make_states(dataset)
    relevant = make_relevant()

    window_one = evaluate_window(
        window_id="w0",
        window_dataset=dataset,
        schemes=schemes,
        states=states,
        relevant=relevant,
        users=[1],
        k_list=(10,),
        request_top_k=10,
    )
    window_two = evaluate_window(
        window_id="w1",
        window_dataset=dataset,
        schemes={"only_popular": schemes[SCHEME_POPULAR]},
        states=states,
        relevant=relevant,
        users=[1],
        k_list=(10,),
        request_top_k=10,
    )

    with pytest.raises(PipelineError, match="same k_list and scheme set"):
        aggregate_evaluations([window_one, window_two], full_universe_size=4)


def test_aggregate_requires_windows() -> None:
    with pytest.raises(PipelineError, match="at least one window"):
        aggregate_evaluations([], full_universe_size=4)


def test_pipeline_evaluation_is_reproducible() -> None:
    first_windows, first = run_two_windows()
    second_windows, second = run_two_windows()

    for left, right in zip(first_windows, second_windows, strict=True):
        left_rows = [row for row in left.rows]
        right_rows = [row for row in right.rows]
        assert left_rows == right_rows
    assert first["overall"] == second["overall"]
    assert (
        first["route_summary"]["fallback_reasons"]
        == (second["route_summary"]["fallback_reasons"])
    )


def test_window_fusion_strategy_reports_sources_and_versions() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)
    fusion = schemes[SCHEME_FUSION].strategy

    assert isinstance(fusion, WindowFusionStrategy)
    assert set(fusion.sources) == {"popular", "item_cf", "user_cf"}
    assert all(
        version.startswith("window-") for version in fusion.model_versions.values()
    )

    from src.strategy.context import RecommendationContext

    result = fusion.recommend(
        RecommendationContext(
            user_id=1,
            user_history_count=3,
            user_positive_history_count=2,
            candidate_count=0,
            request_top_k=10,
            available_recall_sources=("popular",),
        )
    )

    assert result.strategy_name == "window_fusion"
    assert all(item.ranking_score is None for item in result.recommended_items)
    assert result.execution_trace[0].metadata["model"] == "rrf_fusion"


def test_window_fusion_rejects_invalid_sources() -> None:
    dataset = make_window_dataset()

    with pytest.raises(PipelineError, match="BaseRecommender instances"):
        WindowFusionStrategy(
            dataset,
            {"popular": object()},  # type: ignore[dict-item]
            rrf_constant=60.0,
            per_source_candidates=10,
        )


def test_scheme_dataclass_exposes_uniform_interface() -> None:
    dataset = make_window_dataset()
    schemes = build_test_schemes(dataset)

    for scheme in schemes.values():
        assert callable(scheme.recommend)
        assert isinstance(scheme.model_versions, dict)
        ids = scheme.recommend(1, 5, 3, 2)
        assert isinstance(ids, list)
        assert all(isinstance(movie_id, int) for movie_id in ids)
