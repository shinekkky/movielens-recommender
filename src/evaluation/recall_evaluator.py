"""Validation-based offline recall evaluation with explicit user accounting."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    average_metrics,
    coverage_at_k,
    dedupe_recommended,
    user_metrics,
)
from src.recall.data import RecallDataset
from src.utils.io import load_parquet

UNIVERSE_OPTIONS = ("train_positive_items", "train_interaction_items", "rated_items")


class EvaluationError(ValueError):
    """Raised when the evaluation setup is invalid."""


@dataclass(frozen=True)
class EvaluationConfig:
    """Offline recall evaluation settings."""

    k_list: tuple[int, ...] = (10, 20)
    min_validation_positives: int = 1
    coverage_universe: str = "train_positive_items"
    segment_edges: tuple[int, ...] = (10, 50)
    segment_labels: tuple[str, ...] = ("short", "medium", "long")

    def validate(self, dataset: RecallDataset) -> None:
        if not self.k_list or any(k < 1 for k in self.k_list):
            raise EvaluationError("k_list must contain positive integers")
        if self.min_validation_positives < 1:
            raise EvaluationError("min_validation_positives must be positive")
        if self.coverage_universe not in UNIVERSE_OPTIONS:
            raise EvaluationError(
                f"coverage_universe must be one of {UNIVERSE_OPTIONS}, "
                f"got {self.coverage_universe!r}"
            )
        if len(self.segment_edges) + 1 != len(self.segment_labels):
            raise EvaluationError(
                "segment_labels must have len(segment_edges) + 1 entries"
            )
        if any(edge < 1 for edge in self.segment_edges):
            raise EvaluationError("segment_edges must be positive")
        if list(self.segment_edges) != sorted(self.segment_edges):
            raise EvaluationError("segment_edges must be ascending")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> EvaluationConfig:
        return cls(
            k_list=tuple(int(k) for k in values["recall_k_list"]),
            min_validation_positives=int(values["min_validation_positives"]),
            coverage_universe=str(values["coverage_universe"]),
            segment_edges=tuple(int(edge) for edge in values["segment_edges"]),
            segment_labels=tuple(str(label) for label in values["segment_labels"]),
        )


@dataclass
class EvaluationSummary:
    """Aggregated evaluation output for one recommender."""

    algorithm: str
    metrics_by_k: dict[int, dict[str, Any]]
    segment_metrics: dict[str, dict[int, dict[str, Any]]]
    user_rows: list[dict[str, Any]]
    accounting: dict[str, Any]
    coverage: dict[int, float | None]
    runtime_ms: float = 0.0

    def to_flat_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for k, values in sorted(self.metrics_by_k.items()):
            rows.append(
                {
                    "algorithm": self.algorithm,
                    "k": k,
                    **values,
                    **self.coverage_summary(k),
                }
            )
        return rows

    def coverage_summary(self, k: int) -> dict[str, Any]:
        return {
            "distinct_recommended_items": self.accounting.get(
                f"distinct_items_at_{k}", None
            ),
            "coverage": self.coverage.get(k),
            "universe_size": self.accounting.get("universe_size"),
            "universe": self.accounting.get("universe"),
        }


def _universe_size(dataset: RecallDataset, option: str) -> int:
    if option == "train_positive_items":
        return dataset.supported_item_count
    if option == "train_interaction_items":
        return int((dataset.interaction_counts > 0).sum())
    if option == "rated_items":
        return dataset.n_items
    raise EvaluationError(f"Unknown coverage universe {option!r}")


def _segment_label(count: int, edges: tuple[int, ...], labels: tuple[str, ...]) -> str:
    for edge, label in zip(edges, labels, strict=False):
        if count < edge:
            return label
    return labels[-1]


class RecallEvaluator:
    """Evaluate recommenders against Validation positives using Train history only."""

    def __init__(
        self,
        dataset: RecallDataset,
        config: EvaluationConfig,
        validation_path: str | Path,
        positive_threshold: int = 4,
    ) -> None:
        config.validate(dataset)
        self.dataset = dataset
        self.config = config
        frame = load_parquet(Path(validation_path))
        if not {"user_id", "movie_id", "rating"}.issubset(frame.columns):
            raise EvaluationError("Validation frame lacks user_id/movie_id/rating")
        self._build_relevant_sets(frame, positive_threshold)

    def _build_relevant_sets(self, frame: pd.DataFrame, threshold: int) -> None:
        positives = frame.loc[frame["rating"] >= threshold]
        self.total_validation_positives = len(positives)
        mapped = positives.loc[
            positives["movie_id"].isin(self.dataset.item_id_to_index.keys())
            & positives["user_id"].isin(self.dataset.user_id_to_index.keys())
        ]
        self.unmapped_relevant_records = int(len(positives) - len(mapped))
        # Relevant items on movies that exist in the mapping but have no Train
        # positive interactions: no Train-positive-based recommender can produce
        # them, so they honestly cap achievable recall.
        unsupported_mask = ~mapped["movie_id"].map(
            lambda movie_id: bool(
                self.dataset.supported_item_mask[
                    self.dataset.movie_index(int(movie_id))
                ]
            )
        )
        self.unsupported_relevant_records = int(unsupported_mask.sum())
        grouped = mapped.groupby("user_id", sort=False)["movie_id"]
        relevant_sets = {
            int(user_id): {int(movie_id) for movie_id in movie_ids}
            for user_id, movie_ids in grouped
        }
        self.total_validation_users = int(frame["user_id"].nunique())
        self.total_validation_records = len(frame)
        self.total_validation_users_with_positives = int(positives["user_id"].nunique())
        self.excluded: dict[int, str] = {}
        self.relevant: dict[int, set[int]] = {}
        for raw_user_id in frame["user_id"].unique().tolist():
            user_id = int(raw_user_id)
            items = relevant_sets.get(user_id, set())
            if not items:
                self.excluded[user_id] = "no_mapped_validation_positives"
            elif len(items) < self.config.min_validation_positives:
                self.excluded[user_id] = (
                    f"fewer_than_{self.config.min_validation_positives}_mapped_positives"
                )
            else:
                self.relevant[user_id] = items
        self.evaluated_users = tuple(sorted(self.relevant))
        train_positive_counts = np.bincount(
            self.dataset.train_positive_matrix.indices,
            minlength=self.dataset.n_items,
        )
        user_positive_counts = np.asarray(
            self.dataset.train_positive_matrix.sum(axis=1)
        ).ravel()
        user_interaction_counts = np.asarray(
            self.dataset.train_interaction_matrix.sum(axis=1)
        ).ravel()
        self.user_positive_counts = {
            int(user_id): int(user_positive_counts[index])
            for index, user_id in enumerate(self.dataset.user_ids)
        }
        self.user_interaction_counts = {
            int(user_id): int(user_interaction_counts[index])
            for index, user_id in enumerate(self.dataset.user_ids)
        }
        self.item_positive_counts = train_positive_counts

    def segment_of(self, user_id: int) -> str:
        count = self.user_positive_counts.get(int(user_id), 0)
        return _segment_label(
            count,
            self.config.segment_edges,
            self.config.segment_labels,
        )

    def evaluate(
        self,
        algorithm: str,
        recommend_fn: Callable[[int, int], list[int]],
        user_ids: list[int] | tuple[int, ...] | None = None,
    ) -> EvaluationSummary:
        """Evaluate one recommender over eligible validation users.

        ``recommend_fn(user_id, k)`` must return the top-k original movie ids
        produced from Train history only. ``user_ids`` optionally restricts the
        evaluated subset (e.g., quick mode); it must be a subset of eligible
        users and defaults to all of them.
        """
        max_k = max(self.config.k_list)
        if user_ids is None:
            selected = self.evaluated_users
        else:
            requested = [int(user_id) for user_id in user_ids]
            unknown = [user_id for user_id in requested if user_id not in self.relevant]
            if unknown:
                raise EvaluationError(
                    f"Requested evaluation users without relevant sets: {unknown[:10]}"
                )
            selected = tuple(sorted(set(requested)))
        started = perf_counter()
        user_rows: list[dict[str, Any]] = []
        distinct_items: dict[int, set[int]] = {k: set() for k in self.config.k_list}
        metrics_by_user_k: dict[int, list] = {k: [] for k in self.config.k_list}

        for user_id in selected:
            recommended = dedupe_recommended(recommend_fn(int(user_id), max_k))
            relevant = self.relevant[user_id]
            segment = self.segment_of(user_id)
            for k in self.config.k_list:
                metrics = user_metrics(user_id, recommended, relevant, k)
                metrics_by_user_k[k].append(metrics)
                distinct_items[k].update(set(recommended[:k]))
                user_rows.append(
                    {
                        "algorithm": algorithm,
                        "user_id": user_id,
                        "segment": segment,
                        "train_positive_count": self.user_positive_counts.get(
                            int(user_id), 0
                        ),
                        "k": k,
                        "n_relevant": len(relevant),
                        "n_recommended": metrics.n_recommended,
                        "hits": metrics.hits,
                        "recall": metrics.recall,
                        "precision": metrics.precision,
                        "ndcg": metrics.ndcg,
                        "hit_rate": metrics.hit_rate,
                    }
                )

        metrics_by_k = {
            k: average_metrics(values) for k, values in metrics_by_user_k.items()
        }
        segment_metrics: dict[str, dict[int, dict[str, Any]]] = {}
        for k, values in metrics_by_user_k.items():
            by_segment: dict[str, list] = {}
            for metric in values:
                by_segment.setdefault(self.segment_of(metric.user_id), []).append(
                    metric
                )
            segment_metrics[k] = {
                segment: average_metrics(segment_values)
                for segment, segment_values in sorted(by_segment.items())
            }

        universe = _universe_size(self.dataset, self.config.coverage_universe)
        coverage = {
            k: coverage_at_k(len(distinct_items[k]), universe)
            for k in self.config.k_list
        }
        accounting = {
            "total_validation_users": self.total_validation_users,
            "total_validation_records": self.total_validation_records,
            "total_validation_positives": self.total_validation_positives,
            "validation_users_with_positives": self.total_validation_users_with_positives,
            "unmapped_relevant_records": self.unmapped_relevant_records,
            "unsupported_relevant_records": self.unsupported_relevant_records,
            "eligible_users": len(self.relevant),
            "excluded_users": len(self.excluded),
            "excluded_reasons": sorted(set(self.excluded.values())),
            "evaluated_users": len(metrics_by_user_k[max(self.config.k_list)]),
            "universe": self.config.coverage_universe,
            "universe_size": universe,
            "items_without_train_positive": int(
                self.dataset.n_items - self.dataset.supported_item_count
            ),
            **{
                f"distinct_items_at_{k}": len(items)
                for k, items in distinct_items.items()
            },
        }
        return EvaluationSummary(
            algorithm=algorithm,
            metrics_by_k=metrics_by_k,
            segment_metrics=segment_metrics,
            user_rows=user_rows,
            accounting=accounting,
            coverage=coverage,
            runtime_ms=round((perf_counter() - started) * 1000, 4),
        )
