"""End-to-end training data construction from one global window."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ranking.config import RankingConfig
from src.ranking.dataset import build_global_windows
from src.ranking.feature_schema import FEATURE_NAMES
from src.ranking.train_data import (
    build_window_training_data,
    combine_window_training_data,
)
from src.utils.config import load_config


@pytest.fixture
def window(small_recall_dataset):
    config = RankingConfig(
        window_quantiles=(0.4,),
        label_window_days=1,
        minimum_history_interactions=1,
        minimum_label_positives=1,
        per_source_candidates=5,
        top_k=3,
        negative_sampling_ratio=2.0,
    )
    return build_global_windows(
        small_recall_dataset.user_history,
        small_recall_dataset,
        config,
    )[0]


def test_window_training_data_has_label_free_features(window) -> None:
    base = load_config()
    ranking = RankingConfig(
        window_quantiles=(0.4,),
        label_window_days=1,
        minimum_history_interactions=1,
        minimum_label_positives=1,
        per_source_candidates=5,
        top_k=3,
        negative_sampling_ratio=2.0,
    )
    result = build_window_training_data(window, base, ranking)

    assert list(result.features.columns) == list(FEATURE_NAMES)
    assert "label" not in result.features.columns
    assert len(result.labels) == len(result.features)
    assert result.candidate_result.candidates["window_id"].eq(window.window_id).all()
    assert result.feature_stats["feature_version"] == ranking.feature_version


def test_window_training_data_labels_match_sampled_candidate_labels(window) -> None:
    base = load_config()
    ranking = RankingConfig(
        window_quantiles=(0.4,),
        label_window_days=1,
        minimum_history_interactions=1,
        minimum_label_positives=1,
        per_source_candidates=5,
        top_k=3,
        negative_sampling_ratio=2.0,
    )
    result = build_window_training_data(window, base, ranking)

    expected = (
        result.sampling_result.samples["label"].astype(int).reset_index(drop=True)
    )
    pd.testing.assert_series_equal(result.labels.reset_index(drop=True), expected)


def test_combine_window_training_data_groups_users(window) -> None:
    base = load_config()
    ranking = RankingConfig(
        window_quantiles=(0.4,),
        label_window_days=1,
        minimum_history_interactions=1,
        minimum_label_positives=1,
        per_source_candidates=5,
        top_k=3,
        negative_sampling_ratio=2.0,
    )
    one = build_window_training_data(window, base, ranking)
    combined = combine_window_training_data([one])

    assert len(combined.features) == len(one.features)
    assert combined.groups.tolist() == combined.metadata["user_id"].astype(int).tolist()
    assert combined.frame["label"].tolist() == combined.labels.tolist()
    assert combined.feature_stats["feature_version"] == ranking.feature_version


def test_combine_requires_data() -> None:
    with pytest.raises(ValueError, match="No window"):
        combine_window_training_data([])
