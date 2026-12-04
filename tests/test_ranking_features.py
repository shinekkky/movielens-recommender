"""Feature schema, snapshot statistics, and leakage-boundary tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.feature_builder import FeatureBuilder
from src.ranking.feature_schema import (
    FEATURE_NAMES,
    FEATURE_VERSION,
    validate_feature_frame,
)
from src.ranking.features import FeatureContext, FeatureContextError


@pytest.fixture
def feature_context(small_recall_dataset) -> FeatureContext:
    return FeatureContext.from_history(
        history=small_recall_dataset.user_history,
        interaction_matrix=small_recall_dataset.train_interaction_matrix,
        positive_matrix=small_recall_dataset.train_positive_matrix,
        user_mapping=small_recall_dataset.user_mapping,
        movie_mapping=small_recall_dataset.movie_mapping,
        prediction_time=2,
        recent_window_days=30,
        user_activity_edges=(10, 50),
        item_smoothing=1.0,
        feature_version=FEATURE_VERSION,
    )


def _candidate(user_id=1, movie_id=30, **overrides) -> pd.DataFrame:
    row = {
        "user_id": user_id,
        "movie_id": movie_id,
        "candidate_id": f"{user_id}:{movie_id}",
        "recall_source_count": 1,
        "popular_rank": 1,
        "popular_score": 10.0,
        "item_cf_rank": np.nan,
        "item_cf_score": np.nan,
        "user_cf_rank": np.nan,
        "user_cf_score": np.nan,
        "als_rank": np.nan,
        "als_score": np.nan,
        "weighted_fusion_score": 0.2,
        "weighted_fusion_rank": 1,
        "rrf_fusion_score": 0.01,
        "rrf_fusion_rank": 1,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_feature_order_and_version_are_fixed(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(_candidate())

    assert list(features.columns) == list(FEATURE_NAMES)
    assert feature_context.feature_version == FEATURE_VERSION
    validate_feature_frame(list(features.columns))


def test_feature_frame_rejects_label_fields() -> None:
    with pytest.raises(ValueError, match="schema|Label"):
        validate_feature_frame([*FEATURE_NAMES, "label"])


def test_user_features_use_only_pre_cutoff_history(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(_candidate(user_id=1, movie_id=30))
    row = features.iloc[0]

    # User 1 has three interactions at timestamps 1, 2, 3; cutoff=2 keeps two.
    assert row["user_history_count"] == 2
    assert row["user_positive_count"] == 2
    assert row["user_positive_ratio"] == pytest.approx(1.0)
    assert row["user_avg_rating"] == pytest.approx((5 + 4) / 2)
    assert row["user_history_recency_days"] == pytest.approx(0.0)
    assert row["user_activity_level"] == 0


def test_item_features_use_only_pre_cutoff_history(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(_candidate(user_id=1, movie_id=30))
    row = features.iloc[0]

    assert row["item_history_count"] == 2
    assert row["item_positive_count"] == 2
    assert row["item_in_history"] == 1
    assert row["item_positive_ratio"] == pytest.approx(3 / 4)
    assert row["item_avg_rating"] == pytest.approx(4.5)
    assert np.isfinite(row["item_popularity_rank"])


def test_future_item_is_excluded_from_snapshot(feature_context) -> None:
    # Movie 40 only exists at timestamp 3 for user 1, after cutoff=2.
    features = FeatureBuilder(feature_context).build(_candidate(user_id=1, movie_id=40))
    row = features.iloc[0]

    assert row["item_history_count"] == 0
    assert row["item_positive_count"] == 0
    assert row["item_in_history"] == 0
    assert np.isnan(row["item_avg_rating"])
    assert np.isnan(row["item_popularity_rank"])
    assert row["item_positive_ratio"] == pytest.approx(0.5)


def test_future_events_do_not_change_earlier_features(small_recall_dataset) -> None:
    base_history = small_recall_dataset.user_history.copy()
    future = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": [30, 10],
            "rating": [1, 1],
            "timestamp": [100_000, 100_001],
            "is_positive": [False, False],
            "split": ["train", "train"],
        }
    )
    with_future = pd.concat([base_history, future], ignore_index=True)

    def build(history: pd.DataFrame) -> pd.DataFrame:
        context = FeatureContext.from_history(
            history=history,
            interaction_matrix=small_recall_dataset.train_interaction_matrix,
            positive_matrix=small_recall_dataset.train_positive_matrix,
            user_mapping=small_recall_dataset.user_mapping,
            movie_mapping=small_recall_dataset.movie_mapping,
            prediction_time=2,
            recent_window_days=30,
            user_activity_edges=(10, 50),
            item_smoothing=1.0,
            feature_version=FEATURE_VERSION,
        )
        return FeatureBuilder(context).build(_candidate(user_id=1, movie_id=30))

    pd.testing.assert_frame_equal(build(base_history), build(with_future))


def test_missing_source_values_are_nan_with_presence_flags(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(_candidate())
    row = features.iloc[0]

    assert row["popular_present"] == 1
    assert row["item_cf_present"] == 0
    assert np.isnan(row["item_cf_rank"])
    assert np.isnan(row["item_cf_score"])
    assert row["recall_source_count"] == 1


def test_missing_history_uses_explicit_defaults(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(
        _candidate(user_id=999, movie_id=30)
    )
    row = features.iloc[0]

    assert row["user_history_count"] == 0
    assert row["user_positive_count"] == 0
    assert row["user_positive_ratio"] == 0.0
    assert np.isnan(row["user_avg_rating"])
    assert np.isnan(row["user_history_recency_days"])


def test_empty_candidate_frame_keeps_schema(feature_context) -> None:
    features = FeatureBuilder(feature_context).build(pd.DataFrame())

    assert list(features.columns) == list(FEATURE_NAMES)
    assert len(features) == 0


def test_feature_statistics_report_missingness(feature_context) -> None:
    builder = FeatureBuilder(feature_context)
    candidates = pd.concat(
        [_candidate(), _candidate(movie_id=40)],
        ignore_index=True,
    )
    candidates["label"] = [1, 0]
    features = builder.build(candidates)
    stats = builder.statistics(features, candidates["label"])

    assert stats["feature_version"] == FEATURE_VERSION
    assert stats["row_count"] == 2
    assert stats["feature_count"] == len(FEATURE_NAMES)
    assert stats["features"]["item_cf_rank"]["missing_rate"] == 1.0
    assert "positive_mean" in stats["features"]["user_history_count"]


def test_different_cutoff_changes_recency(small_recall_dataset) -> None:
    context_late = FeatureContext.from_history(
        history=small_recall_dataset.user_history,
        interaction_matrix=small_recall_dataset.train_interaction_matrix,
        positive_matrix=small_recall_dataset.train_positive_matrix,
        user_mapping=small_recall_dataset.user_mapping,
        movie_mapping=small_recall_dataset.movie_mapping,
        prediction_time=3,
        recent_window_days=30,
        user_activity_edges=(10, 50),
        item_smoothing=1.0,
        feature_version=FEATURE_VERSION,
    )
    late = FeatureBuilder(context_late).build(_candidate(user_id=1, movie_id=30))
    early = FeatureBuilder(
        FeatureContext.from_history(
            history=small_recall_dataset.user_history,
            interaction_matrix=small_recall_dataset.train_interaction_matrix,
            positive_matrix=small_recall_dataset.train_positive_matrix,
            user_mapping=small_recall_dataset.user_mapping,
            movie_mapping=small_recall_dataset.movie_mapping,
            prediction_time=1,
            recent_window_days=30,
            user_activity_edges=(10, 50),
            item_smoothing=1.0,
            feature_version=FEATURE_VERSION,
        )
    ).build(_candidate(user_id=1, movie_id=30))

    assert late.iloc[0]["user_history_count"] > early.iloc[0]["user_history_count"]


def test_empty_history_raises(tmp_path) -> None:
    from scipy.sparse import csr_matrix

    from src.data.matrices import IdMapping

    history = pd.DataFrame(columns=["user_id", "movie_id", "rating", "timestamp"])
    with pytest.raises(FeatureContextError, match="empty"):
        FeatureContext.from_history(
            history=history,
            interaction_matrix=csr_matrix((1, 1)),
            positive_matrix=csr_matrix((1, 1)),
            user_mapping=IdMapping("user", "test", (1,)),
            movie_mapping=IdMapping("movie", "test", (10,)),
            prediction_time=10,
            recent_window_days=30,
            user_activity_edges=(10, 50),
            item_smoothing=1.0,
            feature_version=FEATURE_VERSION,
        )


def test_user_item_pair_features(feature_context) -> None:
    # Movie 10 is in user 1's history before cutoff; candidate generation would
    # normally filter it, but the feature builder must still describe it.
    features = FeatureBuilder(feature_context).build(_candidate(user_id=1, movie_id=10))
    row = features.iloc[0]

    assert row["user_item_history_count"] == 1
    assert row["user_item_seen_flag"] == 1
    assert row["user_item_mean_rating"] == pytest.approx(5.0)
    assert row["user_item_last_interaction_gap_days"] == pytest.approx(1 / 86_400)
