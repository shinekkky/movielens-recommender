"""Global temporal windows, boundaries, and candidate-only negative sampling."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.matrices import IdMapping, build_binary_matrix
from src.ranking.config import RankingConfig
from src.ranking.dataset import (
    RankingDataError,
    assert_window_boundary,
    build_global_windows,
)
from src.ranking.sampling import SamplingError, sample_training_candidates
from src.recall.data import dataset_from_frames

DAY = 86_400


def _train_frame() -> pd.DataFrame:
    rows = []
    movie_ids: set[int] = set()
    for user in (1, 2):
        for day in range(1, 21):
            movie_id = 100 + day
            movie_ids.add(movie_id)
            rows.append(
                {
                    "user_id": user,
                    "movie_id": movie_id,
                    "rating": 5 if day % 3 != 0 else 2,
                    "timestamp": day * DAY,
                    "is_positive": day % 3 != 0,
                    "split": "train",
                }
            )
    # A short-history user and a no-label user exercise explicit exclusions.
    rows.append(
        {
            "user_id": 3,
            "movie_id": 201,
            "rating": 5,
            "timestamp": 2 * DAY,
            "is_positive": True,
            "split": "train",
        }
    )
    movie_ids.add(201)
    for day in range(1, 6):
        movie_id = 300 + day
        movie_ids.add(movie_id)
        rows.append(
            {
                "user_id": 4,
                "movie_id": movie_id,
                "rating": 2,
                "timestamp": day * DAY,
                "is_positive": False,
                "split": "train",
            }
        )
    rows_frame = pd.DataFrame(rows)
    rows_frame.attrs["movie_ids"] = tuple(sorted(movie_ids))
    return rows_frame


def _full_dataset(train: pd.DataFrame):
    user_mapping = IdMapping("user", "test", (1, 2, 3, 4))
    movie_mapping = IdMapping(
        "movie",
        "test",
        tuple(train.attrs["movie_ids"])
        if "movie_ids" in train.attrs
        else tuple(sorted(train.movie_id.unique())),
    )
    interaction = build_binary_matrix(
        train,
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
    )
    positive = build_binary_matrix(
        train.loc[train["rating"] >= 4],
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
    )
    return dataset_from_frames(
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
        interaction=interaction,
        positive=positive,
        user_history=train,
        movies=pd.DataFrame({"movie_id": list(movie_mapping.ids)}),
    )


def _config(**overrides) -> RankingConfig:
    values = {
        "random_seed": 42,
        "feature_version": "batch5-v1",
        "top_k": 10,
        "evaluation_k": (10, 20),
        "per_source_candidates": 10,
        "window_quantiles": (0.5, 0.75),
        "label_window_days": 5,
        "minimum_history_interactions": 2,
        "minimum_label_positives": 1,
        "negative_sampling_ratio": 2.0,
    }
    values.update(overrides)
    return RankingConfig(**values)


def test_global_windows_use_global_cutoff_and_future_labels() -> None:
    train = _train_frame()
    full_dataset = _full_dataset(train)
    windows = build_global_windows(train, full_dataset, _config())

    assert len(windows) == 2
    expected_shape = (
        full_dataset.user_mapping.size,
        full_dataset.movie_mapping.size,
    )
    for window in windows:
        assert window.history["timestamp"].max() < window.cutoff_timestamp
        assert window.label_window["timestamp"].min() >= window.cutoff_timestamp
        assert window.label_window["timestamp"].max() < window.window_end_timestamp
        assert window.history_dataset.train_interaction_matrix.shape == expected_shape
        assert set(window.trainable_users).issubset({1, 2})


def test_global_cutoff_is_identical_for_all_users() -> None:
    train = _train_frame()
    window = build_global_windows(train, _full_dataset(train), _config())[0]

    for user_id in (1, 2):
        user_history = window.history.loc[window.history["user_id"] == user_id]
        assert user_history["timestamp"].max() < window.cutoff_timestamp
    # No user can leak events beyond the global cutoff into any feature snapshot.
    assert window.history["timestamp"].max() < window.cutoff_timestamp


def test_insufficient_history_and_label_users_are_excluded() -> None:
    train = _train_frame()
    window = build_global_windows(train, _full_dataset(train), _config())[0]

    assert window.excluded_users.get(3) == "insufficient_history"
    assert window.excluded_users.get(4) == "insufficient_label_positives"
    assert window.stats["excluded_reason_counts"]["insufficient_history"] >= 1


def test_window_labels_are_only_from_label_window() -> None:
    train = _train_frame()
    window = build_global_windows(train, _full_dataset(train), _config())[0]
    label_pairs = {
        (int(row.user_id), int(row.movie_id))
        for row in window.label_window.itertuples()
        if row.rating >= 4
    }
    positive_pairs = {
        (user, movie)
        for user, movies in window.label_positive.items()
        for movie in movies
    }

    assert positive_pairs <= label_pairs
    assert all(window.label_window["timestamp"] >= window.cutoff_timestamp)


def test_assert_window_boundary_rejects_future_history() -> None:
    train = _train_frame()
    window = build_global_windows(train, _full_dataset(train), _config())[0]
    bad_history = pd.concat(
        [
            window.history,
            pd.DataFrame(
                [
                    {
                        "user_id": 1,
                        "movie_id": 10,
                        "rating": 5,
                        "timestamp": window.cutoff_timestamp + 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(RankingDataError, match="history contains"):
        assert_window_boundary(
            type(window)(
                **{
                    **window.__dict__,
                    "history": bad_history,
                }
            )
        )


def test_raises_on_empty_train() -> None:
    with pytest.raises(RankingDataError, match="empty"):
        build_global_windows(
            pd.DataFrame(columns=["user_id", "movie_id", "rating", "timestamp"]),
            _full_dataset(_train_frame()),
            _config(),
        )


def test_config_validation() -> None:
    with pytest.raises(Exception, match="window_quantiles"):
        _config(window_quantiles=(0.0,)).validate()
    with pytest.raises(Exception, match="negative_sampling_ratio"):
        _config(negative_sampling_ratio=0.5).validate()
    with pytest.raises(Exception, match="label_window_days"):
        _config(label_window_days=0).validate()


def _candidate_frame() -> pd.DataFrame:
    rows = []
    for user in (1, 2, 3):
        for movie in (10, 11, 12, 13):
            rows.append(
                {
                    "user_id": user,
                    "movie_id": movie,
                    "candidate_id": f"{user}:{movie}",
                    "label": 1 if user == 1 and movie in {10, 11} else 0,
                }
            )
    return pd.DataFrame(rows)


def test_negative_sampling_uses_only_candidates_and_keeps_positives() -> None:
    candidates = _candidate_frame()
    result = sample_training_candidates(candidates, negative_ratio=1.0, random_seed=42)

    sampled_pairs = set(zip(result.samples.user_id, result.samples.movie_id))
    original_pairs = set(zip(candidates.user_id, candidates.movie_id))
    assert sampled_pairs <= original_pairs
    positives = result.samples.loc[result.samples["label"] == 1]
    assert len(positives) == 2
    assert set(positives.movie_id) == {10, 11}
    assert result.stats["positive_rows"] == 2
    assert result.stats["negative_rows"] == 2


def test_negative_sampling_skips_users_without_positive_candidates() -> None:
    candidates = _candidate_frame()
    result = sample_training_candidates(candidates, negative_ratio=2.0, random_seed=7)

    assert result.stats["users_without_positive_candidates"] == 2
    assert result.stats["skipped_reasons"] == {"no_positive_candidate": 2}
    assert set(result.samples.user_id) == {1}


def test_negative_sampling_reproducible() -> None:
    candidates = _candidate_frame()
    first = sample_training_candidates(candidates, negative_ratio=2.0, random_seed=3)
    second = sample_training_candidates(candidates, negative_ratio=2.0, random_seed=3)

    assert first.samples[["user_id", "movie_id", "label"]].equals(
        second.samples[["user_id", "movie_id", "label"]]
    )


def test_negative_sampling_empty_candidates() -> None:
    result = sample_training_candidates(
        pd.DataFrame(columns=["user_id", "movie_id", "candidate_id", "label"]),
        negative_ratio=2.0,
        random_seed=3,
    )

    assert result.samples.empty
    assert result.stats["rows_before"] == 0


def test_negative_sampling_missing_label_column() -> None:
    with pytest.raises(SamplingError, match="missing"):
        sample_training_candidates(
            pd.DataFrame({"user_id": [1], "movie_id": [10], "candidate_id": ["1:10"]}),
            negative_ratio=1.0,
            random_seed=1,
        )
