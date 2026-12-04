"""Leakage-safe per-user temporal split for recommender-system experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("user_id", "movie_id", "rating", "timestamp")
SORT_COLUMNS = ["user_id", "timestamp", "movie_id"]
SPLIT_NAMES = ("train", "validation", "test")
USER_HISTORY_COLUMNS = [
    "user_id",
    "movie_id",
    "rating",
    "timestamp",
    "is_positive",
    "split",
]


class SplitError(ValueError):
    """Raised when temporal splitting cannot preserve the required invariants."""


class InsufficientUserHistoryError(SplitError):
    """Raised when users have fewer interactions than the configured minimum."""


@dataclass(frozen=True)
class SplitPolicy:
    """Deterministic temporal split policy."""

    train_ratio: float = 0.8
    validation_ratio: float = 0.1
    test_ratio: float = 0.1
    min_user_interactions: int = 20
    positive_rating_threshold: int = 4
    expected_total: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "min_user_interactions": self.min_user_interactions,
            "positive_rating_threshold": self.positive_rating_threshold,
            "expected_total": self.expected_total,
            "sort_columns": SORT_COLUMNS,
            "sort_kind": "mergesort",
        }


@dataclass(frozen=True)
class SplitResult:
    """The three temporal splits and their in-memory provenance."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    sorted_ratings: pd.DataFrame
    policy: SplitPolicy
    boundary_stats: dict[str, Any]

    @property
    def total_records(self) -> int:
        return len(self.train) + len(self.validation) + len(self.test)

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


@dataclass(frozen=True)
class PositiveSplits:
    """Positive-only views of the temporal splits."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    threshold: int

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "train": self.train,
            "validation": self.validation,
            "test": self.test,
        }


def _validate_policy(policy: SplitPolicy) -> None:
    ratios = (policy.train_ratio, policy.validation_ratio, policy.test_ratio)
    if any(not np.isfinite(value) or value <= 0 for value in ratios):
        raise SplitError(f"Split ratios must be finite and positive, got {ratios}")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise SplitError(f"Split ratios must sum to 1.0, got {sum(ratios)}")
    if policy.min_user_interactions < 1:
        raise SplitError("min_user_interactions must be at least 1")
    if not 1 <= policy.positive_rating_threshold <= 5:
        raise SplitError("positive_rating_threshold must be between 1 and 5")


def sort_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """Sort by user internally by timestamp and movie_id with stable mergesort."""
    missing = [column for column in REQUIRED_COLUMNS if column not in ratings.columns]
    if missing:
        raise SplitError(f"Ratings are missing required columns: {missing}")
    if ratings.empty:
        raise SplitError("Cannot split an empty ratings dataframe")
    null_counts = ratings[list(REQUIRED_COLUMNS)].isna().sum()
    if int(null_counts.sum()):
        raise SplitError(
            f"Required rating columns contain nulls: {null_counts.to_dict()}"
        )
    return ratings.sort_values(SORT_COLUMNS, kind="mergesort").reset_index(drop=True)


def split_ratings(
    ratings: pd.DataFrame, policy: SplitPolicy | None = None
) -> SplitResult:
    """Split each user's history into first 80%, next 10%, final 10%."""
    policy = policy or SplitPolicy()
    _validate_policy(policy)

    if policy.expected_total is not None and len(ratings) != policy.expected_total:
        raise SplitError(
            f"Expected {policy.expected_total:,} ratings, got {len(ratings):,}"
        )

    duplicate_pairs = int(ratings.duplicated(["user_id", "movie_id"]).sum())
    if duplicate_pairs:
        raise SplitError(
            f"Duplicate (user_id, movie_id) pairs make the matrix ambiguous: {duplicate_pairs}"
        )

    sorted_ratings = sort_ratings(ratings)
    user_counts = sorted_ratings.groupby("user_id", sort=False)["user_id"].transform(
        "size"
    )
    below_min = sorted_ratings.loc[user_counts < policy.min_user_interactions]
    if not below_min.empty:
        offenders = below_min.groupby("user_id").size().sort_index().head(10).to_dict()
        raise InsufficientUserHistoryError(
            "Users below min_user_interactions="
            f"{policy.min_user_interactions}: {offenders}"
        )

    positions = sorted_ratings.groupby("user_id", sort=False).cumcount().to_numpy()
    counts = user_counts.to_numpy()
    train_end = np.floor(counts * policy.train_ratio).astype(np.int64)
    validation_end = np.floor(
        counts * (policy.train_ratio + policy.validation_ratio)
    ).astype(np.int64)

    invalid_edges = (
        (train_end < 1) | (validation_end <= train_end) | (validation_end >= counts)
    )
    if bool(invalid_edges.any()):
        bad_users = sorted_ratings.loc[invalid_edges, "user_id"].unique()[:10].tolist()
        raise SplitError(
            "Split edges would leave an empty split for users: "
            f"{bad_users}; increase min_user_interactions or change ratios"
        )

    train = sorted_ratings.loc[positions < train_end].copy()
    validation = sorted_ratings.loc[
        (positions >= train_end) & (positions < validation_end)
    ].copy()
    test = sorted_ratings.loc[positions >= validation_end].copy()

    train["split"] = "train"
    validation["split"] = "validation"
    test["split"] = "test"

    split_frames = {"train": train, "validation": validation, "test": test}
    total_users = sorted_ratings["user_id"].nunique()
    for name, frame in split_frames.items():
        if frame.empty:
            raise SplitError(f"{name} split is empty")
        covered = frame["user_id"].nunique()
        if covered != total_users:
            raise SplitError(
                f"{name} does not cover all users: {covered:,}/{total_users:,}"
            )

    total = len(train) + len(validation) + len(test)
    if total != len(ratings):
        raise SplitError(f"Split lost records: {total:,} vs {len(ratings):,}")

    return SplitResult(
        train=train.reset_index(drop=True),
        validation=validation.reset_index(drop=True),
        test=test.reset_index(drop=True),
        sorted_ratings=sorted_ratings,
        policy=policy,
        boundary_stats=compute_boundary_stats(train, validation, test),
    )


def build_positive_splits(
    split: SplitResult,
    threshold: int | None = None,
) -> PositiveSplits:
    """Filter each split by rating >= threshold without changing split membership."""
    threshold = threshold or split.policy.positive_rating_threshold
    frames = split.frames()
    return PositiveSplits(
        train=frames["train"].loc[frames["train"]["rating"] >= threshold].copy(),
        validation=frames["validation"]
        .loc[frames["validation"]["rating"] >= threshold]
        .copy(),
        test=frames["test"].loc[frames["test"]["rating"] >= threshold].copy(),
        threshold=threshold,
    )


def build_user_history(
    train: pd.DataFrame,
    threshold: int | None = None,
) -> pd.DataFrame:
    """Build train-only recall history; validation/test are never included."""
    threshold = threshold or 4
    history = train.loc[:, ["user_id", "movie_id", "rating", "timestamp"]].copy()
    history["is_positive"] = history["rating"] >= threshold
    history["split"] = "train"
    return history.loc[:, USER_HISTORY_COLUMNS].reset_index(drop=True)


def compute_boundary_stats(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    """Count users and records whose identical timestamps span split boundaries."""
    train_max = train.groupby("user_id", sort=False)["timestamp"].max()
    validation_min = validation.groupby("user_id", sort=False)["timestamp"].min()
    validation_max = validation.groupby("user_id", sort=False)["timestamp"].max()
    test_min = test.groupby("user_id", sort=False)["timestamp"].min()

    train_validation_ties = train_max.index[
        train_max.to_numpy() == validation_min.reindex(train_max.index).to_numpy()
    ]
    validation_test_ties = validation_max.index[
        validation_max.to_numpy() == test_min.reindex(validation_max.index).to_numpy()
    ]

    train_at_boundary = int(
        (
            train["user_id"].isin(train_validation_ties)
            & (train["timestamp"] == train["user_id"].map(train_max))
        ).sum()
    )
    validation_at_train_boundary = int(
        (
            validation["user_id"].isin(train_validation_ties)
            & (validation["timestamp"] == validation["user_id"].map(validation_min))
        ).sum()
    )
    validation_at_test_boundary = int(
        (
            validation["user_id"].isin(validation_test_ties)
            & (validation["timestamp"] == validation["user_id"].map(validation_max))
        ).sum()
    )
    test_at_boundary = int(
        (
            test["user_id"].isin(validation_test_ties)
            & (test["timestamp"] == test["user_id"].map(test_min))
        ).sum()
    )

    return {
        "train_validation": {
            "tie_users": len(train_validation_ties),
            "train_records_at_timestamp": train_at_boundary,
            "validation_records_at_timestamp": validation_at_train_boundary,
        },
        "validation_test": {
            "tie_users": len(validation_test_ties),
            "validation_records_at_timestamp": validation_at_test_boundary,
            "test_records_at_timestamp": test_at_boundary,
        },
        "interpretation": (
            "Equal timestamps do not imply a strict user preference order. "
            "The deterministic secondary sort key is movie_id; ties may cross "
            "split boundaries and are reported rather than treated as leakage."
        ),
    }
