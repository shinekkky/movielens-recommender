"""Unified recall interfaces and recommendation result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from src.recall.data import RecallDataset


class RecommendationError(ValueError):
    """Raised for invalid recall parameters."""


@dataclass(frozen=True)
class Recommendation:
    """One recall result shared by all algorithms."""

    user_id: int
    movie_id: int
    score: float
    rank: int
    algorithm: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "movie_id": self.movie_id,
            "score": self.score,
            "rank": self.rank,
            "algorithm": self.algorithm,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RecommendationOutcome:
    """Recommendation list plus request-level diagnostics."""

    recommendations: tuple[Recommendation, ...]
    candidate_count: int
    neighbor_count: int
    runtime_ms: float
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendations": [item.to_dict() for item in self.recommendations],
            "candidate_count": self.candidate_count,
            "neighbor_count": self.neighbor_count,
            "runtime_ms": self.runtime_ms,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RecommendationCore:
    """Algorithm-level result before request timing is attached."""

    recommendations: tuple[Recommendation, ...]
    candidate_count: int
    neighbor_count: int
    reason: str | None = None


class BaseRecommender(ABC):
    """Abstract interface that future ALS and fusion models can implement."""

    algorithm: str

    def __init__(
        self,
        dataset: RecallDataset,
        *,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        if default_top_k < 1 or max_top_k < 1 or default_top_k > max_top_k:
            raise RecommendationError("Invalid default/max top_k configuration")
        self.dataset = dataset
        self.default_top_k = default_top_k
        self.max_top_k = max_top_k

    def recommend(
        self,
        user_id: int,
        top_k: int | None = None,
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        """Return recommendations using the unified public interface."""
        return list(
            self.recommend_with_details(
                user_id,
                top_k=top_k,
                exclude_seen=exclude_seen,
            ).recommendations
        )

    def recommend_with_details(
        self,
        user_id: int,
        top_k: int | None = None,
        exclude_seen: bool = True,
    ) -> RecommendationOutcome:
        """Return recommendations and candidate/neighbor/runtime diagnostics."""
        started = perf_counter()
        try:
            normalized_user_id = int(user_id)
        except (TypeError, ValueError) as exc:
            raise RecommendationError(
                f"user_id must be an integer, got {user_id!r}"
            ) from exc
        resolved_top_k = self.default_top_k if top_k is None else top_k
        if isinstance(resolved_top_k, bool) or not isinstance(resolved_top_k, int):
            raise RecommendationError("top_k must be an integer")
        if not 1 <= resolved_top_k <= self.max_top_k:
            raise RecommendationError(
                f"top_k must be between 1 and {self.max_top_k}, got {resolved_top_k}"
            )

        user_index = self.dataset.user_index(normalized_user_id)
        if user_index is None:
            return self._outcome(started, "unknown_user")
        if self.dataset.interaction_count(user_index) == 0:
            return self._outcome(started, "no_train_history")

        core = self._recommend_index(
            user_index,
            normalized_user_id,
            resolved_top_k,
            exclude_seen,
        )
        return RecommendationOutcome(
            recommendations=core.recommendations,
            candidate_count=core.candidate_count,
            neighbor_count=core.neighbor_count,
            runtime_ms=round((perf_counter() - started) * 1000, 4),
            reason=core.reason,
        )

    @abstractmethod
    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        """Algorithm-specific recommendation for a known Train user."""

    def _outcome(
        self,
        started: float,
        reason: str,
    ) -> RecommendationOutcome:
        return RecommendationOutcome(
            recommendations=(),
            candidate_count=0,
            neighbor_count=0,
            runtime_ms=round((perf_counter() - started) * 1000, 4),
            reason=reason,
        )

    def stats(self) -> dict[str, Any]:
        """Return model-level metadata; subclasses may extend this."""
        return {
            "algorithm": self.algorithm,
            "users": self.dataset.n_users,
            "items": self.dataset.n_items,
            "items_with_train_positive": self.dataset.supported_item_count,
        }
