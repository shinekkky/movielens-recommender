"""Item-based collaborative filtering over Train positive interactions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from src.recall.base import BaseRecommender, RecommendationCore
from src.recall.candidate import rank_candidates
from src.recall.data import RecallDataset
from src.recall.similarity import build_item_similarity


@dataclass(frozen=True)
class ItemCFConfig:
    """ItemCF similarity and neighbor settings."""

    top_neighbors: int = 50
    min_cooccurrence: int = 2
    similarity_threshold: float = 0.0


@dataclass(frozen=True)
class SimilarItem:
    """One similar item returned by single-item lookup."""

    movie_id: int
    score: float
    rank: int


class ItemCFRecommender(BaseRecommender):
    """Sparse cosine ItemCF with top-K neighbor truncation."""

    algorithm = "item_cf"

    def __init__(
        self,
        dataset: RecallDataset,
        *,
        config: ItemCFConfig | None = None,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(
            dataset,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        self.config = config or ItemCFConfig()
        if self.config.top_neighbors < 1:
            raise ValueError("top_neighbors must be at least 1")
        if self.config.min_cooccurrence < 1:
            raise ValueError("min_cooccurrence must be at least 1")
        if self.config.similarity_threshold < 0:
            raise ValueError("similarity_threshold must be non-negative")

        similarity_model = build_item_similarity(
            dataset.train_positive_matrix,
            top_neighbors=self.config.top_neighbors,
            min_cooccurrence=self.config.min_cooccurrence,
            similarity_threshold=self.config.similarity_threshold,
        )
        self.similarity: csr_matrix = similarity_model.top_k_similarity
        self.similarity_stats: dict[str, Any] = similarity_model.stats

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        history = self.dataset.positive_indices(user_index)
        if len(history) == 0:
            return RecommendationCore((), 0, 0, "no_positive_history")

        history_similarities = self.similarity[history]
        neighbor_count = int(history_similarities.nnz)
        scores = np.asarray(history_similarities.sum(axis=0)).ravel()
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
                "model": "sparse_cosine_item_cf",
                "history_size": len(history),
            },
        )
        if candidate_count == 0:
            reason = "no_similar_neighbors" if neighbor_count == 0 else "no_candidates"
            return RecommendationCore((), 0, neighbor_count, reason)
        return RecommendationCore(
            recommendations=recommendations,
            candidate_count=candidate_count,
            neighbor_count=neighbor_count,
        )

    def similar_items(self, movie_id: int, top_k: int = 10) -> list[SimilarItem]:
        """Return similar Train-positive items for one movie."""
        if not 1 <= top_k <= self.max_top_k:
            raise ValueError(f"top_k must be between 1 and {self.max_top_k}")
        movie_index = self.dataset.movie_index(movie_id)
        if movie_index is None:
            return []
        row = self.similarity.getrow(movie_index).tocoo()
        if row.nnz == 0:
            return []
        eligible = row.data > 0
        neighbors = row.col[eligible]
        scores = row.data[eligible]
        order = np.lexsort((self.dataset.movie_ids[neighbors], -scores))[:top_k]
        return [
            SimilarItem(
                movie_id=int(self.dataset.movie_ids[neighbors[position]]),
                score=float(scores[position]),
                rank=rank,
            )
            for rank, position in enumerate(order, start=1)
        ]

    def stats(self) -> dict[str, object]:
        stats = super().stats()
        stats.update(
            {
                "model": "sparse_cosine_item_cf",
                "config": {
                    "top_neighbors": self.config.top_neighbors,
                    "min_cooccurrence": self.config.min_cooccurrence,
                    "similarity_threshold": self.config.similarity_threshold,
                },
                "similarity": self.similarity_stats,
                "cold_start_items_without_train_support": int(
                    self.dataset.n_items - self.dataset.supported_item_count
                ),
            }
        )
        return stats
