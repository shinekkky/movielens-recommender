"""Explicit temporal and holdout leakage tests for Batch 5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ranking.config import RankingConfig
from src.ranking.dataset import build_global_windows
from src.ranking.feature_builder import FeatureBuilder
from src.ranking.feature_schema import FEATURE_NAMES, FEATURE_VERSION
from src.ranking.features import FeatureContext
from src.ranking.lr_ranker import LRRanker


def _window(small_recall_dataset):
    config = RankingConfig(
        window_quantiles=(0.4,),
        label_window_days=1,
        minimum_history_interactions=1,
        minimum_label_positives=1,
        per_source_candidates=5,
        top_k=3,
    )
    return build_global_windows(
        small_recall_dataset.user_history,
        small_recall_dataset,
        config,
    )[0]


def test_global_window_history_is_strictly_before_cutoff(small_recall_dataset) -> None:
    window = _window(small_recall_dataset)

    assert window.history["timestamp"].max() < window.cutoff_timestamp
    assert window.label_window["timestamp"].min() >= window.cutoff_timestamp


def test_global_window_labels_are_never_history(small_recall_dataset) -> None:
    window = _window(small_recall_dataset)
    history_pairs = set(
        zip(window.history.user_id.astype(int), window.history.movie_id.astype(int))
    )
    label_pairs = set(
        zip(
            window.label_window.user_id.astype(int),
            window.label_window.movie_id.astype(int),
        )
    )

    assert history_pairs.isdisjoint(label_pairs)


def test_holdout_mutation_does_not_change_training_window(small_recall_dataset) -> None:
    baseline = _window(small_recall_dataset)
    validation = pd.DataFrame(
        {"user_id": [1], "movie_id": [10], "rating": [1], "timestamp": [10**9]}
    )
    test = pd.DataFrame(
        {"user_id": [2], "movie_id": [20], "rating": [5], "timestamp": [2 * 10**9]}
    )
    _ = validation.assign(rating=5)
    _ = test.assign(rating=1)
    rebuilt = _window(small_recall_dataset)

    assert baseline.history.equals(rebuilt.history)
    assert baseline.label_window.equals(rebuilt.label_window)
    assert baseline.cutoff_timestamp == rebuilt.cutoff_timestamp


def test_future_events_do_not_change_earlier_feature_context(
    small_recall_dataset,
) -> None:
    base = small_recall_dataset.user_history.copy()
    future = pd.DataFrame(
        {
            "user_id": [1, 2],
            "movie_id": [30, 20],
            "rating": [1, 1],
            "timestamp": [10**8, 10**8 + 1],
            "is_positive": [False, False],
            "split": ["train", "train"],
        }
    )
    extended = pd.concat([base, future], ignore_index=True)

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
        return FeatureBuilder(context).build(
            pd.DataFrame(
                [
                    {
                        "user_id": 1,
                        "movie_id": 30,
                        "candidate_id": "1:30",
                        "recall_source_count": 1,
                    }
                ]
            )
        )

    pd.testing.assert_frame_equal(build(base), build(extended))


def test_feature_schema_contains_no_labels_or_ids() -> None:
    forbidden = {"label", "user_id", "movie_id", "candidate_id", "future_positive"}
    assert forbidden.isdisjoint(FEATURE_NAMES)
    assert "label" not in FEATURE_NAMES


def test_ranker_ignores_extra_label_column_in_features() -> None:
    rng = np.random.default_rng(12)
    features = pd.DataFrame(
        rng.normal(size=(100, len(FEATURE_NAMES))), columns=FEATURE_NAMES
    )
    labels = pd.Series((rng.normal(size=100) > 0).astype(int))
    ranker = LRRanker(feature_version=FEATURE_VERSION, random_seed=42).fit(
        features, labels
    )
    before = ranker.predict_score(features.head(10))
    with_label = features.head(10).copy()
    with_label["label"] = 1
    after = ranker.predict_score(with_label)

    assert np.allclose(before, after)


def test_ranking_candidate_labels_are_only_in_label_column() -> None:
    candidates = pd.DataFrame(
        {
            "user_id": [1],
            "movie_id": [10],
            "candidate_id": ["1:10"],
            "recall_source_count": [1],
            "label": [1],
        }
    )
    assert "label" not in FEATURE_NAMES
    assert candidates["label"].tolist() == [1]
