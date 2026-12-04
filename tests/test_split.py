"""Temporal split tests using both synthetic and real MovieLens data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.split import (
    InsufficientUserHistoryError,
    SplitError,
    SplitPolicy,
    build_positive_splits,
    build_user_history,
    compute_boundary_stats,
    sort_ratings,
    split_ratings,
)


def _make_ratings(
    n_users: int = 1, n_per_user: int = 20, *, tied: bool = False
) -> pd.DataFrame:
    rows = []
    for user_id in range(1, n_users + 1):
        for index in range(n_per_user):
            timestamp = (
                1_600_000_000 + (index + 1) // 2 if tied else 1_600_000_000 + index
            )
            rows.append(
                {
                    "user_id": user_id,
                    "movie_id": 100 + index,
                    "rating": 5 if index % 2 == 0 else 2,
                    "timestamp": timestamp,
                    "rated_at": pd.to_datetime(timestamp, unit="s"),
                }
            )
    return pd.DataFrame(rows)


def _policy(**overrides) -> SplitPolicy:
    values = {
        "train_ratio": 0.8,
        "validation_ratio": 0.1,
        "test_ratio": 0.1,
        "min_user_interactions": 20,
        "positive_rating_threshold": 4,
    }
    values.update(overrides)
    return SplitPolicy(**values)


def test_user_time_split_counts() -> None:
    split = split_ratings(_make_ratings(n_per_user=20), _policy())

    assert (len(split.train), len(split.validation), len(split.test)) == (16, 2, 2)
    assert split.total_records == 20


def test_multiple_users_are_split_independently() -> None:
    ratings = pd.concat(
        [_make_ratings(1, 20), _make_ratings(1, 25).assign(user_id=2)],
        ignore_index=True,
    )

    split = split_ratings(ratings, _policy())

    assert len(split.train) == 16 + 20
    assert len(split.validation) == 2 + 2
    assert len(split.test) == 2 + 3
    for name, frame in split.frames().items():
        assert set(frame["user_id"]) == {1, 2}
        assert (frame["split"] == name).all()


def test_same_timestamp_order_is_deterministic_by_movie_id() -> None:
    ratings = _make_ratings(n_per_user=20, tied=True)
    ratings = ratings.sample(frac=1.0, random_state=42).reset_index(drop=True)

    first = split_ratings(ratings, _policy())
    second = split_ratings(ratings, _policy())

    assert first.train[["movie_id", "timestamp"]].equals(
        second.train[["movie_id", "timestamp"]]
    )
    assert first.validation[["movie_id", "timestamp"]].equals(
        second.validation[["movie_id", "timestamp"]]
    )
    ordered = first.sorted_ratings
    expected = ordered.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    ).reset_index(drop=True)
    assert ordered.equals(expected)


def test_same_timestamp_boundaries_are_reported() -> None:
    split = split_ratings(_make_ratings(n_per_user=20, tied=True), _policy())

    assert split.boundary_stats["train_validation"]["tie_users"] >= 1
    assert split.boundary_stats["validation_test"]["tie_users"] >= 1
    assert "movie_id" in split.boundary_stats["interpretation"]


def test_splits_have_no_overlapping_pairs() -> None:
    split = split_ratings(_make_ratings(n_users=3, n_per_user=20), _policy())
    train_pairs = set(zip(split.train.user_id, split.train.movie_id))
    validation_pairs = set(zip(split.validation.user_id, split.validation.movie_id))
    test_pairs = set(zip(split.test.user_id, split.test.movie_id))

    assert train_pairs.isdisjoint(validation_pairs)
    assert train_pairs.isdisjoint(test_pairs)
    assert validation_pairs.isdisjoint(test_pairs)


def test_split_reconstructs_original_records() -> None:
    ratings = _make_ratings(n_users=2, n_per_user=21)
    split = split_ratings(ratings, _policy())
    combined = pd.concat(
        [split.train, split.validation, split.test], ignore_index=True
    ).drop(columns=["split"])
    combined = combined.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    ).reset_index(drop=True)
    original = ratings.sort_values(
        ["user_id", "timestamp", "movie_id"], kind="mergesort"
    ).reset_index(drop=True)

    assert combined.equals(original)
    assert len(combined) == len(ratings)


def test_every_user_appears_in_every_split() -> None:
    split = split_ratings(_make_ratings(n_users=4, n_per_user=20), _policy())

    for frame in split.frames().values():
        assert frame["user_id"].nunique() == 4


def test_positive_split_uses_threshold_only() -> None:
    split = split_ratings(_make_ratings(n_per_user=20), _policy())
    positives = build_positive_splits(split, threshold=4)

    for name, frame in positives.frames().items():
        assert (frame["rating"] >= 4).all()
        assert (frame["split"] == name).all()
    assert len(positives.train) < len(split.train)


def test_user_history_contains_train_only() -> None:
    split = split_ratings(_make_ratings(n_per_user=20), _policy())
    history = build_user_history(split.train, threshold=4)

    assert list(history.columns) == [
        "user_id",
        "movie_id",
        "rating",
        "timestamp",
        "is_positive",
        "split",
    ]
    assert len(history) == len(split.train)
    assert (history["split"] == "train").all()
    assert not set(zip(history.user_id, history.movie_id)).intersection(
        set(zip(split.test.user_id, split.test.movie_id))
    )
    assert history["is_positive"].equals(history["rating"] >= 4)


def test_sort_ratings_is_stable_and_per_user() -> None:
    ratings = pd.DataFrame(
        {
            "user_id": [2, 1, 2, 1],
            "movie_id": [9, 7, 8, 7],
            "rating": [5, 4, 3, 2],
            "timestamp": [10, 20, 10, 20],
        }
    )

    sorted_ratings = sort_ratings(ratings)

    assert sorted_ratings["user_id"].tolist() == [1, 1, 2, 2]
    assert sorted_ratings["movie_id"].tolist() == [7, 7, 8, 9]


def test_empty_input_is_rejected() -> None:
    with pytest.raises(SplitError, match="empty"):
        split_ratings(
            pd.DataFrame(columns=["user_id", "movie_id", "rating", "timestamp"])
        )


def test_missing_required_column_is_rejected() -> None:
    ratings = _make_ratings().drop(columns=["timestamp"])
    with pytest.raises(SplitError, match="timestamp"):
        split_ratings(ratings, _policy())


def test_duplicate_user_movie_pairs_are_rejected() -> None:
    ratings = pd.concat([_make_ratings(), _make_ratings()], ignore_index=True)
    with pytest.raises(SplitError, match="Duplicate"):
        split_ratings(ratings, _policy())


def test_insufficient_user_history_is_rejected() -> None:
    ratings = _make_ratings(n_per_user=19)
    with pytest.raises(InsufficientUserHistoryError, match="min_user_interactions=20"):
        split_ratings(ratings, _policy())


def test_expected_total_mismatch_is_rejected() -> None:
    with pytest.raises(SplitError, match="Expected"):
        split_ratings(_make_ratings(), _policy(expected_total=999))


@pytest.mark.parametrize(
    "ratios",
    [
        {"train_ratio": 0.7},
        {"validation_ratio": 0.2},
        {"test_ratio": 0.0},
        {"train_ratio": -0.8},
    ],
)
def test_invalid_ratios_are_rejected(ratios: dict) -> None:
    with pytest.raises(SplitError, match="ratios"):
        split_ratings(_make_ratings(), _policy(**ratios))


def test_boundary_stats_without_ties() -> None:
    train = pd.DataFrame({"user_id": [1, 1], "timestamp": [1, 2], "movie_id": [10, 11]})
    validation = pd.DataFrame(
        {"user_id": [1, 1], "timestamp": [3, 4], "movie_id": [12, 13]}
    )
    test = pd.DataFrame({"user_id": [1, 1], "timestamp": [5, 6], "movie_id": [14, 15]})

    stats = compute_boundary_stats(train, validation, test)

    assert stats["train_validation"]["tie_users"] == 0
    assert stats["validation_test"]["tie_users"] == 0


def test_real_dataset_split_counts(split_result) -> None:
    assert len(split_result.train) == 797_758
    assert len(split_result.validation) == 99_692
    assert len(split_result.test) == 102_759
    assert split_result.total_records == 1_000_209
    assert split_result.train["user_id"].nunique() == 6_040
    assert split_result.validation["user_id"].nunique() == 6_040
    assert split_result.test["user_id"].nunique() == 6_040


def test_real_dataset_user_1_matches_independent_loop(cleaned, split_result) -> None:
    original_user = cleaned.ratings.loc[cleaned.ratings["user_id"] == 1].sort_values(
        ["timestamp", "movie_id"], kind="mergesort"
    )
    n = len(original_user)
    expected_train = original_user.iloc[: int(n * 0.8)]
    expected_validation = original_user.iloc[int(n * 0.8) : int(n * 0.9)]
    expected_test = original_user.iloc[int(n * 0.9) :]

    for expected, frame in (
        (expected_train, split_result.train),
        (expected_validation, split_result.validation),
        (expected_test, split_result.test),
    ):
        actual = frame.loc[frame["user_id"] == 1]
        assert actual["movie_id"].tolist() == expected["movie_id"].tolist()
        assert actual["timestamp"].tolist() == expected["timestamp"].tolist()


def test_real_dataset_boundary_ties_are_recorded(split_result) -> None:
    assert split_result.boundary_stats["train_validation"]["tie_users"] > 0
    assert split_result.boundary_stats["validation_test"]["tie_users"] > 0
    assert np.issubdtype(split_result.train["timestamp"].dtype, np.integer)
