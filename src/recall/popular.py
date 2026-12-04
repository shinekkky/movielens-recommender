"""Train-only popularity recommender."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.recall.base import BaseRecommender, Recommendation, RecommendationCore
from src.recall.data import RecallDataset


@dataclass(frozen=True)
class PopularConfig:
    """Popularity score configuration."""

    min_positive_users: int = 1


class PopularRecommender(BaseRecommender):
    """Rank items by unique positive users in Train."""

    algorithm = "popular"

    def __init__(
        self,
        dataset: RecallDataset,
        *,
        config: PopularConfig | None = None,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(
            dataset,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        self.config = config or PopularConfig()
        if self.config.min_positive_users < 1:
            raise ValueError("min_positive_users must be at least 1")

        self.positive_users = dataset.positive_counts.astype(np.int64)
        self.positive_interactions = self.positive_users.copy()
        supported = np.flatnonzero(
            self.positive_users >= self.config.min_positive_users
        )
        order = np.lexsort(
            (dataset.movie_ids[supported], -self.positive_users[supported])
        )
        self._ranked_indices = supported[order]
        self._supported_mask = np.zeros(dataset.n_items, dtype=bool)
        self._supported_mask[self._ranked_indices] = True

    @property
    def supported_item_count(self) -> int:
        return int(self._ranked_indices.size)

    def top_items(self, top_k: int = 10) -> list[tuple[int, float]]:
        """Return global marketing-style Top-N items under Train-only stats."""
        if not 1 <= top_k <= self.max_top_k:
            raise ValueError(f"top_k must be between 1 and {self.max_top_k}")
        selected = self._ranked_indices[:top_k]
        return [
            (int(self.dataset.movie_ids[index]), float(self.positive_users[index]))
            for index in selected
        ]

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        seen = (
            self.dataset.seen_movie_indices(user_index)
            if exclude_seen
            else np.array([], dtype=np.int64)
        )
        seen_mask = np.zeros(self.dataset.n_items, dtype=bool)
        if len(seen):
            seen_mask[seen] = True
        eligible = self._ranked_indices[~seen_mask[self._ranked_indices]]
        candidate_count = int(eligible.size)
        if candidate_count == 0:
            reason = (
                "all_supported_items_seen"
                if self.supported_item_count
                else "no_supported_items"
            )
            return RecommendationCore((), 0, 0, reason)

        selected = eligible[:top_k]
        recommendations = tuple(
            Recommendation(
                user_id=user_id,
                movie_id=int(self.dataset.movie_ids[index]),
                score=float(self.positive_users[index]),
                rank=rank,
                algorithm=self.algorithm,
                metadata={
                    "positive_users": int(self.positive_users[index]),
                    "positive_interactions": int(self.positive_interactions[index]),
                    "score_source": "train_positive_users",
                },
            )
            for rank, index in enumerate(selected, start=1)
        )
        return RecommendationCore(
            recommendations=recommendations,
            candidate_count=candidate_count,
            neighbor_count=0,
        )

    def stats(self) -> dict[str, object]:
        stats = super().stats()
        stats.update(
            {
                "score_source": "train_positive_users",
                "min_positive_users": self.config.min_positive_users,
                "supported_items": self.supported_item_count,
                "unsupported_items": self.dataset.n_items - self.supported_item_count,
                "total_train_positive_events": int(self.positive_users.sum()),
            }
        )
        return stats
