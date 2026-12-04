"""User-based collaborative filtering using on-demand sparse similarities."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix

from src.recall.base import BaseRecommender, RecommendationCore
from src.recall.candidate import rank_candidates
from src.recall.data import RecallDataset
from src.recall.similarity import (
    SimilarUser,
    normalize_rows_l2,
    similarity_memory_stats,
    top_k_similar_users,
    user_similarity_scores,
)


@dataclass(frozen=True)
class UserCFConfig:
    """UserCF similarity and neighbor settings."""

    top_neighbors: int = 50
    similarity_threshold: float = 0.0


class UserCFRecommender(BaseRecommender):
    """Top-K user-neighbor CF without materializing a dense user-user matrix."""

    algorithm = "user_cf"

    def __init__(
        self,
        dataset: RecallDataset,
        *,
        config: UserCFConfig | None = None,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(
            dataset,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        self.config = config or UserCFConfig()
        if self.config.top_neighbors < 1:
            raise ValueError("top_neighbors must be at least 1")
        if self.config.similarity_threshold < 0:
            raise ValueError("similarity_threshold must be non-negative")
        started = perf_counter()
        self.normalized_users, self.user_norms = normalize_rows_l2(
            dataset.train_positive_matrix
        )
        self._normalization_ms = round((perf_counter() - started) * 1000, 4)
        self._neighbor_cache: dict[tuple[int, int], tuple[SimilarUser, ...]] = {}

    def similar_users(self, user_id: int, top_k: int = 50) -> list[SimilarUser]:
        """Return deterministic Top-K neighbors for one user."""
        if not 1 <= top_k <= self.max_top_k:
            raise ValueError(f"top_k must be between 1 and {self.max_top_k}")
        user_index = self.dataset.user_index(user_id)
        if user_index is None:
            return []
        return list(self._neighbors(user_index, top_k))

    def _neighbors(self, user_index: int, top_k: int) -> tuple[SimilarUser, ...]:
        cache_key = (user_index, top_k)
        cached = self._neighbor_cache.get(cache_key)
        if cached is not None:
            return cached
        scores = user_similarity_scores(self.normalized_users, user_index)
        neighbors = top_k_similar_users(
            scores,
            user_index=user_index,
            top_k=top_k,
            user_ids=self.dataset.user_ids,
            similarity_threshold=self.config.similarity_threshold,
        )
        result = tuple(neighbors)
        self._neighbor_cache[cache_key] = result
        return result

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        positive_history = self.dataset.positive_indices(user_index)
        if len(positive_history) == 0:
            return RecommendationCore((), 0, 0, "no_positive_history")

        neighbors = self._neighbors(user_index, self.config.top_neighbors)
        if not neighbors:
            return RecommendationCore((), 0, 0, "no_similar_neighbors")
        neighbor_indices = np.asarray(
            [self.dataset.user_index(neighbor.user_id) for neighbor in neighbors],
            dtype=np.int64,
        )
        neighbor_weights = np.asarray(
            [neighbor.score for neighbor in neighbors],
            dtype=np.float32,
        ).reshape(1, -1)
        weighted = (
            csr_matrix(neighbor_weights)
            @ self.dataset.train_positive_matrix[neighbor_indices]
        )
        scores = np.asarray(weighted.toarray()).ravel()
        seen = self.dataset.seen_movie_indices(user_index) if exclude_seen else None
        recommendations, candidate_count = rank_candidates(
            user_id=user_id,
            scores=scores,
            movie_ids=self.dataset.movie_ids,
            top_k=top_k,
            algorithm=self.algorithm,
            seen_indices=seen,
            exclude_seen=exclude_seen,
            base_metadata={
                "model": "sparse_on_demand_user_cf",
                "neighbor_count": len(neighbors),
            },
        )
        if candidate_count == 0:
            return RecommendationCore((), 0, len(neighbors), "no_candidates")
        return RecommendationCore(
            recommendations=recommendations,
            candidate_count=candidate_count,
            neighbor_count=len(neighbors),
        )

    def stats(self) -> dict[str, object]:
        stats = super().stats()
        normalized_stats = similarity_memory_stats(self.normalized_users)
        stats.update(
            {
                "model": "sparse_on_demand_user_cf",
                "config": {
                    "top_neighbors": self.config.top_neighbors,
                    "similarity_threshold": self.config.similarity_threshold,
                },
                "normalized_user_matrix": normalized_stats,
                "zero_positive_history_users": int(
                    np.count_nonzero(self.user_norms == 0)
                ),
                "normalization_ms": self._normalization_ms,
                "neighbor_cache_entries": len(self._neighbor_cache),
                "dense_user_similarity_created": False,
            }
        )
        return stats
