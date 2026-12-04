"""Global rolling temporal windows for leakage-safe ranker training."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.data.matrices import build_binary_matrix
from src.ranking.config import RankingConfig
from src.recall.data import RecallDataset, dataset_from_frames


class RankingDataError(ValueError):
    """Raised when a global temporal window cannot be constructed."""


@dataclass(frozen=True)
class GlobalWindow:
    """One global pre-cutoff history snapshot and its future label window."""

    window_id: str
    quantile: float
    cutoff_timestamp: int
    window_end_timestamp: int
    history: pd.DataFrame
    label_window: pd.DataFrame
    label_positive: dict[int, set[int]]
    history_dataset: RecallDataset
    prediction_time: int
    trainable_users: tuple[int, ...]
    excluded_users: dict[int, str]
    stats: dict[str, Any] = field(default_factory=dict)


def _window_end(cutoff: int, max_timestamp: int, label_window_days: int) -> int:
    return min(cutoff + label_window_days * 86400, max_timestamp + 1)


def build_global_windows(
    train: pd.DataFrame,
    full_dataset: RecallDataset,
    config: RankingConfig,
) -> list[GlobalWindow]:
    """Build all configured global windows from the Train split only.

    For every window, ``history`` contains strictly ``timestamp < cutoff`` and
    ``label_window`` contains ``[cutoff, cutoff + label_window_days)``. The same
    global cutoff applies to every user, eliminating cross-user future leakage.
    """
    required = {"user_id", "movie_id", "rating", "timestamp"}
    missing = required - set(train.columns)
    if missing:
        raise RankingDataError(f"Train frame missing columns: {sorted(missing)}")
    if train.empty:
        raise RankingDataError("Train frame is empty")
    timestamps = train["timestamp"].astype("int64")
    min_ts = int(timestamps.min())
    max_ts = int(timestamps.max())
    if max_ts <= min_ts:
        raise RankingDataError("Train timestamps do not span a usable time range")

    windows: list[GlobalWindow] = []
    for index, quantile in enumerate(config.window_quantiles, start=1):
        cutoff = round(min_ts + float(quantile) * (max_ts - min_ts))
        end = _window_end(cutoff, max_ts, config.label_window_days)
        history = train.loc[timestamps < cutoff].copy()
        label_window = train.loc[(timestamps >= cutoff) & (timestamps < end)].copy()
        if history.empty:
            raise RankingDataError(
                f"Window {index} has empty history at cutoff={cutoff}"
            )
        if label_window.empty:
            raise RankingDataError(
                f"Window {index} has empty label window at cutoff={cutoff}"
            )

        history_counts = history.groupby("user_id", sort=False).size()
        label_positive_frame = label_window.loc[label_window["rating"] >= 4]
        label_positive = {
            int(user_id): {int(movie_id) for movie_id in group["movie_id"]}
            for user_id, group in label_positive_frame.groupby("user_id", sort=False)
        }
        excluded: dict[int, str] = {}
        trainable: list[int] = []
        for user_id in history_counts.index.tolist():
            user = int(user_id)
            if int(history_counts.loc[user_id]) < config.minimum_history_interactions:
                excluded[user] = "insufficient_history"
                continue
            positives = label_positive.get(user, set())
            if len(positives) < config.minimum_label_positives:
                excluded[user] = "insufficient_label_positives"
                continue
            trainable.append(user)

        history_positive = history.loc[history["rating"] >= 4]
        interaction_matrix = build_binary_matrix(
            history,
            user_mapping=full_dataset.user_mapping,
            movie_mapping=full_dataset.movie_mapping,
        )
        positive_matrix = build_binary_matrix(
            history_positive,
            user_mapping=full_dataset.user_mapping,
            movie_mapping=full_dataset.movie_mapping,
        )
        history_dataset = dataset_from_frames(
            user_mapping=full_dataset.user_mapping,
            movie_mapping=full_dataset.movie_mapping,
            interaction=interaction_matrix,
            positive=positive_matrix,
            user_history=history,
            movies=full_dataset.movies,
            boundary_stats=full_dataset.boundary_stats,
        )
        excluded_reason_counts: dict[str, int] = {}
        for reason in excluded.values():
            excluded_reason_counts[reason] = excluded_reason_counts.get(reason, 0) + 1
        stats = {
            "window_id": f"global_q{quantile:.2f}",
            "quantile": float(quantile),
            "cutoff_timestamp": cutoff,
            "window_end_timestamp": end,
            "history_rows": len(history),
            "label_rows": len(label_window),
            "history_users": int(history_counts.size),
            "label_users": int(label_window["user_id"].nunique()),
            "trainable_users": len(trainable),
            "excluded_users": len(excluded),
            "excluded_reason_counts": excluded_reason_counts,
            "label_positive_records": len(label_positive_frame),
            "history_positive_records": len(history_positive),
            "history_timestamp_max": int(history["timestamp"].max()),
            "label_timestamp_min": int(label_window["timestamp"].min()),
            "label_timestamp_max": int(label_window["timestamp"].max()),
        }
        windows.append(
            GlobalWindow(
                window_id=f"global_q{quantile:.2f}",
                quantile=float(quantile),
                cutoff_timestamp=cutoff,
                window_end_timestamp=end,
                history=history,
                label_window=label_window,
                label_positive=label_positive,
                history_dataset=history_dataset,
                prediction_time=cutoff,
                trainable_users=tuple(sorted(trainable)),
                excluded_users=excluded,
                stats=stats,
            )
        )
    return windows


def assert_window_boundary(window: GlobalWindow) -> None:
    """Assert that no history row reaches the window cutoff and labels are future."""
    if (
        len(window.history)
        and int(window.history["timestamp"].max()) >= window.cutoff_timestamp
    ):
        raise RankingDataError(
            f"{window.window_id}: history contains timestamp >= cutoff"
        )
    if len(window.label_window):
        if int(window.label_window["timestamp"].min()) < window.cutoff_timestamp:
            raise RankingDataError(
                f"{window.window_id}: label window contains timestamp < cutoff"
            )
        if int(window.label_window["timestamp"].max()) >= window.window_end_timestamp:
            raise RankingDataError(
                f"{window.window_id}: label window contains timestamp >= window end"
            )
