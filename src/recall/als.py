"""Implicit-feedback ALS recommender built on the ``implicit`` library."""

from __future__ import annotations

import json
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares as _ImplicitALS
from scipy.sparse import csr_matrix, issparse
from threadpoolctl import threadpool_limits

from src.recall.base import BaseRecommender, RecommendationCore, RecommendationOutcome
from src.recall.candidate import rank_candidates
from src.recall.data import RecallDataset


class ALSConfigError(ValueError):
    """Raised when ALS hyper-parameters are invalid."""


class ALSModelError(RuntimeError):
    """Raised when the ALS model state is missing or inconsistent."""


@dataclass(frozen=True)
class ALSConfig:
    """Implicit ALS hyper-parameters."""

    factors: int = 64
    regularization: float = 0.05
    iterations: int = 15
    alpha: float = 40.0
    random_state: int = 42
    num_threads: int = 1
    model_version: str = "implicit-als-0.7.3-cpu"

    def validate(self) -> None:
        if self.factors < 1:
            raise ALSConfigError("factors must be positive")
        if self.iterations < 1:
            raise ALSConfigError("iterations must be positive")
        if self.regularization < 0:
            raise ALSConfigError("regularization must be non-negative")
        if self.alpha <= 0:
            raise ALSConfigError("alpha must be positive")
        if self.num_threads < 1:
            raise ALSConfigError("num_threads must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "factors": self.factors,
            "regularization": self.regularization,
            "iterations": self.iterations,
            "alpha": self.alpha,
            "random_state": self.random_state,
            "num_threads": self.num_threads,
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class ALSTrainingStats:
    """Timing, memory, and factor diagnostics from one ALS fit."""

    train_duration_ms: float
    peak_memory_bytes: int
    user_factor_shape: tuple[int, int]
    item_factor_shape: tuple[int, int]
    factors_finite: bool
    trained_interactions: int
    items_without_train_positive: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_duration_ms": self.train_duration_ms,
            "peak_memory_mb": round(self.peak_memory_bytes / (1024 * 1024), 4),
            "user_factor_shape": list(self.user_factor_shape),
            "item_factor_shape": list(self.item_factor_shape),
            "factors_finite": self.factors_finite,
            "trained_interactions": self.trained_interactions,
            "items_without_train_positive": self.items_without_train_positive,
            "model_version": None,
        }


class ALSRecommender(BaseRecommender):
    """Implicit-feedback ALS over the Train positive matrix only."""

    algorithm = "als"

    def __init__(
        self,
        dataset: RecallDataset,
        *,
        config: ALSConfig | None = None,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(dataset, default_top_k=default_top_k, max_top_k=max_top_k)
        self.config = config or ALSConfig()
        self.config.validate()
        self._model: _ImplicitALS | None = None
        self._training_stats: ALSTrainingStats | None = None
        self._training_matrix: csr_matrix | None = None

    @property
    def is_fitted(self) -> bool:
        return self._model is not None

    def fit(self, train_positive_matrix: csr_matrix | None = None) -> ALSTrainingStats:
        """Train implicit ALS on the Train positive matrix (optionally overridden)."""
        started = time.perf_counter()
        matrix = (
            self.dataset.train_positive_matrix
            if train_positive_matrix is None
            else train_positive_matrix
        )
        if not issparse(matrix):
            raise ALSModelError("ALS training input must be a scipy sparse matrix")
        matrix = matrix.tocsr().astype(np.float32)
        if matrix.nnz == 0:
            raise ALSModelError("ALS training matrix has no positive interactions")
        if not np.all(matrix.data == 1.0):
            raise ALSModelError(
                "ALS expects a binary positive matrix; scale with alpha instead"
            )

        confidence = (matrix * self.config.alpha).astype(np.float32)
        model = _ImplicitALS(
            factors=self.config.factors,
            regularization=self.config.regularization,
            alpha=self.config.alpha,
            iterations=self.config.iterations,
            random_state=self.config.random_state,
            num_threads=self.config.num_threads,
        )
        outer_tracing = tracemalloc.is_tracing()
        if not outer_tracing:
            tracemalloc.start()
        try:
            with threadpool_limits(limits=1, user_api="blas"):
                model.fit(confidence, show_progress=False)
        finally:
            peak = tracemalloc.get_traced_memory()[1]
            if not outer_tracing:
                tracemalloc.stop()

        user_factors = np.asarray(model.user_factors, dtype=np.float32)
        item_factors = np.asarray(model.item_factors, dtype=np.float32)
        if user_factors.shape != (
            matrix.shape[0],
            self.config.factors,
        ) or item_factors.shape != (matrix.shape[1], self.config.factors):
            raise ALSModelError("ALS factor shapes do not match the training matrix")
        factors_finite = bool(
            np.isfinite(user_factors).all() and np.isfinite(item_factors).all()
        )
        if not factors_finite:
            raise ALSModelError("ALS factors contain NaN or Inf values")

        self._model = model
        self._user_factors = user_factors
        self._item_factors = item_factors
        self._training_matrix = matrix
        item_counts = np.bincount(matrix.indices, minlength=matrix.shape[1])
        self._training_stats = ALSTrainingStats(
            train_duration_ms=round((time.perf_counter() - started) * 1000, 4),
            peak_memory_bytes=peak,
            user_factor_shape=(user_factors.shape[0], user_factors.shape[1]),
            item_factor_shape=(item_factors.shape[0], item_factors.shape[1]),
            factors_finite=factors_finite,
            trained_interactions=int(matrix.nnz),
            items_without_train_positive=int((item_counts == 0).sum()),
        )
        return self._training_stats

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray]:
        if (
            self._model is None
            or self._user_factors is None
            or self._item_factors is None
        ):
            raise ALSModelError("ALS model is not fitted; call fit() first")
        return self._user_factors, self._item_factors

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        user_factors, item_factors = self._require_fitted()
        positive_history = self.dataset.positive_indices(user_index)
        if len(positive_history) == 0:
            return RecommendationCore((), 0, 0, "no_positive_history")

        scores = user_factors[user_index] @ item_factors.T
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
                "model": self.config.model_version,
                "factors": self.config.factors,
                "score_source": "als_factor_dot",
            },
        )
        if candidate_count == 0:
            return RecommendationCore((), 0, 0, "no_candidates")
        return RecommendationCore(
            recommendations=recommendations,
            candidate_count=candidate_count,
            neighbor_count=0,
        )

    def recommend_batch(
        self,
        user_ids: list[int] | tuple[int, ...],
        top_k: int = 10,
        *,
        exclude_seen: bool = True,
    ) -> dict[int, RecommendationOutcome]:
        """Recommend for many users; returns per-user RecommendationOutcome."""
        outcomes: dict[int, RecommendationOutcome] = {}
        for user_id in user_ids:
            outcomes[int(user_id)] = self.recommend_with_details(
                user_id,
                top_k=top_k,
                exclude_seen=exclude_seen,
            )
        return outcomes

    def similar_items(self, movie_id: int, top_k: int = 10) -> list[tuple[int, float]]:
        """Return cosine-similar items by ALS item factors; self is excluded."""
        if not 1 <= top_k <= self.max_top_k:
            raise ValueError(f"top_k must be between 1 and {self.max_top_k}")
        _, item_factors = self._require_fitted()
        movie_index = self.dataset.movie_index(movie_id)
        if movie_index is None:
            return []
        norms = np.linalg.norm(item_factors, axis=1)
        target_norm = norms[movie_index]
        if target_norm <= 0:
            return []
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = (item_factors @ item_factors[movie_index]) / (norms * target_norm)
        scores = np.where(np.isfinite(scores), scores, 0.0)
        scores[movie_index] = 0.0
        eligible = np.flatnonzero(scores > 0)
        if eligible.size == 0:
            return []
        order = np.lexsort((self.dataset.movie_ids[eligible], -scores[eligible]))[
            :top_k
        ]
        return [
            (
                int(self.dataset.movie_ids[eligible[position]]),
                float(scores[eligible[position]]),
            )
            for position in order
        ]

    def save(self, output_dir: str | Path) -> dict[str, Path]:
        """Persist factor matrices and metadata; returns written paths."""
        user_factors, item_factors = self._require_fitted()
        if self._training_stats is None:
            raise ALSModelError("ALS training stats are missing; refit before saving")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        factors_path = output / "als_factors.npz"
        metadata_path = output / "als_metadata.json"
        np.savez_compressed(
            factors_path,
            user_factors=user_factors,
            item_factors=item_factors,
        )
        metadata = {
            "model_version": self.config.model_version,
            "algorithm": self.algorithm,
            "config": self.config.to_dict(),
            "training": self._training_stats.to_dict()
            | {"model_version": self.config.model_version},
            "dataset": {
                "users": self.dataset.n_users,
                "items": self.dataset.n_items,
                "train_positives": int(self.dataset.train_positive_matrix.nnz),
            },
            "library": {"name": "implicit", "als": "implicit.cpu.als"},
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {"factors": factors_path, "metadata": metadata_path}

    @classmethod
    def load(
        cls,
        output_dir: str | Path,
        dataset: RecallDataset,
        *,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> ALSRecommender:
        """Rebuild a fitted ALS recommender from saved factors and metadata."""
        directory = Path(output_dir)
        factors_path = directory / "als_factors.npz"
        metadata_path = directory / "als_metadata.json"
        if not factors_path.is_file() or not metadata_path.is_file():
            raise ALSModelError(f"ALS model artifacts missing under {directory}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config = ALSConfig(**metadata["config"])
        recommender = cls(
            dataset,
            config=config,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        with np.load(factors_path) as payload:
            user_factors = np.asarray(payload["user_factors"], dtype=np.float32)
            item_factors = np.asarray(payload["item_factors"], dtype=np.float32)
        expected = (dataset.n_users, config.factors), (dataset.n_items, config.factors)
        if user_factors.shape != expected[0] or item_factors.shape != expected[1]:
            raise ALSModelError(
                f"Saved ALS factors {user_factors.shape}/{item_factors.shape} "
                f"do not match dataset {expected}"
            )
        recommender._user_factors = user_factors
        recommender._item_factors = item_factors
        recommender._model = _ImplicitALS(
            factors=config.factors,
            regularization=config.regularization,
            alpha=config.alpha,
            iterations=config.iterations,
            random_state=config.random_state,
            num_threads=config.num_threads,
        )
        recommender._training_matrix = dataset.train_positive_matrix.tocsr().astype(
            np.float32
        )
        training_payload = metadata["training"]
        recommender._training_stats = ALSTrainingStats(
            train_duration_ms=float(training_payload["train_duration_ms"]),
            peak_memory_bytes=int(
                float(training_payload["peak_memory_mb"]) * 1024 * 1024
            ),
            user_factor_shape=tuple(training_payload["user_factor_shape"]),
            item_factor_shape=tuple(training_payload["item_factor_shape"]),
            factors_finite=bool(training_payload["factors_finite"]),
            trained_interactions=int(training_payload["trained_interactions"]),
            items_without_train_positive=int(
                training_payload["items_without_train_positive"]
            ),
        )
        return recommender

    def stats(self) -> dict[str, Any]:
        stats = super().stats()
        stats.update(
            {
                "model": "implicit_als",
                "model_version": self.config.model_version,
                "config": self.config.to_dict(),
                "fitted": self.is_fitted,
            }
        )
        if self._training_stats is not None:
            stats["training"] = self._training_stats.to_dict()
        return stats
