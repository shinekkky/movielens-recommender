"""Time-snapshot feature context for ranking.

The context is constructed from an explicit history snapshot. Every statistic
is derived from that snapshot only; candidates and labels from later windows are
never passed in. This makes the temporal boundary auditable and testable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ranking.feature_schema import FEATURE_NAMES


class FeatureContextError(ValueError):
    """Raised when a feature context cannot be built from the supplied snapshot."""


class FeatureContext:
    """Precomputed user/item/pair statistics from one history snapshot."""

    def __init__(
        self,
        *,
        user_stats: pd.DataFrame,
        item_stats: pd.DataFrame,
        pair_stats: pd.DataFrame,
        prediction_time: int,
        feature_version: str,
        item_smoothing: float,
    ) -> None:
        self.user_stats = user_stats
        self.item_stats = item_stats
        self.pair_stats = pair_stats
        self.prediction_time = int(prediction_time)
        self.feature_version = feature_version
        self.item_smoothing = float(item_smoothing)

    @classmethod
    def from_history(
        cls,
        *,
        history: pd.DataFrame,
        interaction_matrix: object,
        positive_matrix: object,
        user_mapping: object,
        movie_mapping: object,
        prediction_time: int,
        recent_window_days: int,
        user_activity_edges: tuple[int, int],
        item_smoothing: float,
        feature_version: str,
    ) -> FeatureContext:
        """Build statistics strictly from the supplied pre-cutoff history."""
        required = {"user_id", "movie_id", "rating", "timestamp"}
        if not required.issubset(history.columns):
            raise FeatureContextError(
                f"History is missing required columns: {sorted(required - set(history.columns))}"
            )
        history = history.loc[history["timestamp"] <= prediction_time].copy()
        if history.empty:
            raise FeatureContextError(
                "History snapshot is empty at the prediction cutoff"
            )

        movie_ids = np.asarray(movie_mapping.ids, dtype=np.int64)
        user_ids = np.asarray(user_mapping.ids, dtype=np.int64)
        # Derive counts from the filtered history dataframe, not from a matrix
        # that could contain events beyond this snapshot's cutoff.
        item_interaction_counts = (
            history.groupby("movie_id", sort=False)
            .size()
            .reindex(movie_ids, fill_value=0)
            .to_numpy(dtype=np.int64)
        )
        item_positive_counts = (
            history.loc[history["rating"] >= 4]
            .groupby("movie_id", sort=False)
            .size()
            .reindex(movie_ids, fill_value=0)
            .to_numpy(dtype=np.int64)
        )

        user_groups = history.groupby("user_id", sort=False)
        user_stats = pd.DataFrame(
            {
                "user_history_count": user_groups.size(),
                "user_positive_count": user_groups["rating"].apply(
                    lambda values: int((values >= 4).sum())
                ),
                "user_avg_rating": user_groups["rating"].mean(),
                "user_last_timestamp": user_groups["timestamp"].max(),
            }
        )
        user_stats["user_positive_ratio"] = (
            user_stats["user_positive_count"] / user_stats["user_history_count"]
        ).fillna(0.0)
        user_stats["user_history_recency_days"] = (
            (prediction_time - user_stats["user_last_timestamp"]) / 86400.0
        ).clip(lower=0.0)
        user_stats["user_activity_level"] = np.digitize(
            user_stats["user_history_count"].to_numpy(),
            bins=np.asarray(user_activity_edges),
            right=False,
        ).astype(np.int64)
        user_stats = user_stats.reindex(user_ids)
        user_stats["user_history_count"] = (
            user_stats["user_history_count"].fillna(0).astype(np.int64)
        )
        user_stats["user_positive_count"] = (
            user_stats["user_positive_count"].fillna(0).astype(np.int64)
        )
        user_stats["user_positive_ratio"] = user_stats["user_positive_ratio"].fillna(
            0.0
        )
        user_stats["user_activity_level"] = (
            user_stats["user_activity_level"].fillna(0).astype(np.int64)
        )
        user_stats.index.name = "user_id"

        item_groups = history.groupby("movie_id", sort=False)
        item_avg_rating = item_groups["rating"].mean()
        recent_threshold = prediction_time - recent_window_days * 86400
        recent_counts = (
            history.loc[history["timestamp"] >= recent_threshold]
            .groupby("movie_id", sort=False)
            .size()
        )
        item_stats = pd.DataFrame(
            {
                "item_history_count": item_interaction_counts,
                "item_positive_count": item_positive_counts,
                "item_avg_rating": item_avg_rating.reindex(movie_ids).to_numpy(),
                "item_recent_popularity": recent_counts.reindex(movie_ids, fill_value=0)
                .to_numpy()
                .astype(np.int64),
                "item_in_history": (item_interaction_counts > 0).astype(np.int64),
                "item_id": movie_ids,
            },
            index=movie_ids,
        )
        smoothing = max(float(item_smoothing), 1e-9)
        item_stats["item_positive_ratio"] = (
            item_stats["item_positive_count"] + smoothing
        ) / (item_stats["item_history_count"] + 2 * smoothing)
        popularity = item_positive_counts.astype(np.float64)
        supported = np.flatnonzero(popularity > 0)
        rank_order = supported[
            np.lexsort((movie_ids[supported], -popularity[supported]))
        ]
        ranks = np.full(len(movie_ids), np.nan, dtype=np.float64)
        ranks[rank_order] = np.arange(1, len(rank_order) + 1, dtype=np.float64)
        item_stats["item_popularity_rank"] = ranks
        item_stats.index = pd.Index(movie_ids, name="movie_id")

        pair_stats = (
            history.groupby(["user_id", "movie_id"], sort=False)
            .agg(
                user_item_history_count=("rating", "size"),
                user_item_mean_rating=("rating", "mean"),
                user_item_last_timestamp=("timestamp", "max"),
            )
            .reset_index()
        )
        return cls(
            user_stats=user_stats,
            item_stats=item_stats,
            pair_stats=pair_stats,
            prediction_time=prediction_time,
            feature_version=feature_version,
            item_smoothing=item_smoothing,
        )

    def build(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """Build the fixed-order feature matrix for candidates from this snapshot."""
        if candidates.empty:
            return pd.DataFrame(columns=FEATURE_NAMES)
        required = {"user_id", "movie_id", "recall_source_count"}
        missing = required - set(candidates.columns)
        if missing:
            raise FeatureContextError(f"Candidates missing fields: {sorted(missing)}")
        frame = candidates.copy()
        frame = frame.merge(self.user_stats.reset_index(), on="user_id", how="left")
        frame = frame.merge(self.item_stats.reset_index(), on="movie_id", how="left")
        frame = frame.merge(
            self.pair_stats,
            on=["user_id", "movie_id"],
            how="left",
        )
        frame["user_history_count"] = (
            frame["user_history_count"].fillna(0).astype(np.int64)
        )
        frame["user_positive_count"] = (
            frame["user_positive_count"].fillna(0).astype(np.int64)
        )
        frame["user_positive_ratio"] = frame["user_positive_ratio"].fillna(0.0)
        frame["user_activity_level"] = (
            frame["user_activity_level"].fillna(0).astype(np.int64)
        )
        frame["item_history_count"] = (
            frame["item_history_count"].fillna(0).astype(np.int64)
        )
        frame["item_positive_count"] = (
            frame["item_positive_count"].fillna(0).astype(np.int64)
        )
        smoothing = max(float(self.item_smoothing), 1e-9)
        frame["item_positive_ratio"] = frame["item_positive_ratio"].fillna(
            smoothing / (2 * smoothing)
        )
        frame["item_recent_popularity"] = (
            frame["item_recent_popularity"].fillna(0).astype(np.int64)
        )
        frame["item_in_history"] = frame["item_in_history"].fillna(0).astype(np.int64)
        frame["user_item_history_count"] = (
            frame["user_item_history_count"].fillna(0).astype(np.int64)
        )
        frame["user_item_last_interaction_gap_days"] = (
            self.prediction_time - frame["user_item_last_timestamp"]
        ) / 86400.0
        frame["user_item_seen_flag"] = (frame["user_item_history_count"] > 0).astype(
            np.int64
        )

        for source in ("popular", "item_cf", "user_cf", "als"):
            rank_column = f"{source}_rank"
            score_column = f"{source}_score"
            if rank_column not in frame:
                frame[rank_column] = np.nan
            if score_column not in frame:
                frame[score_column] = np.nan
            frame[f"{source}_present"] = (
                frame[rank_column].notna() | frame[score_column].notna()
            ).astype(np.int64)
        if "weighted_fusion_score" not in frame:
            frame["weighted_fusion_score"] = np.nan
        if "weighted_fusion_rank" not in frame:
            frame["weighted_fusion_rank"] = np.nan
        if "rrf_fusion_score" not in frame:
            frame["rrf_fusion_score"] = np.nan
        if "rrf_fusion_rank" not in frame:
            frame["rrf_fusion_rank"] = np.nan
        frame["recall_source_count"] = (
            frame["recall_source_count"].fillna(0).astype(np.int64)
        )

        for column in FEATURE_NAMES:
            if column not in frame:
                frame[column] = np.nan
        features = frame.loc[:, FEATURE_NAMES].copy()
        for column in FEATURE_NAMES:
            if column.endswith("_present") or column in {
                "user_history_count",
                "user_positive_count",
                "user_activity_level",
                "item_history_count",
                "item_positive_count",
                "item_recent_popularity",
                "item_in_history",
                "user_item_history_count",
                "user_item_seen_flag",
                "recall_source_count",
            }:
                features[column] = (
                    pd.to_numeric(features[column], errors="coerce")
                    .fillna(0)
                    .astype(np.int64)
                )
            else:
                features[column] = pd.to_numeric(features[column], errors="coerce")
        return features
