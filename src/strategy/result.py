"""Unified recommendation item and result contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Real
from typing import Any

from src.recall.base import Recommendation
from src.strategy.sources import (
    RecallSource,
    RecallSourceError,
    coerce_recall_source,
    coerce_recall_sources,
)
from src.strategy.trace import StageTrace


class ResultValidationError(ValueError):
    """Raised when a recommendation item or result is invalid."""


_ITEM_CORE_FIELDS = frozenset(
    {
        "movie_id",
        "final_rank",
        "recall_contributions",
        "ranking_score",
        "reranking_score",
        "metadata",
    }
)


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResultValidationError(
            f"{name} must be an integer, got {type(value).__name__}"
        )
    if minimum is not None and value < minimum:
        raise ResultValidationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_optional_score(name: str, value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ResultValidationError(
            f"{name} must be a number or None, got {type(value).__name__}"
        )
    score = float(value)
    if not math.isfinite(score):
        raise ResultValidationError(f"{name} must be finite, got {score}")
    return score


def _require_optional_text(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ResultValidationError(f"{name} must be a non-empty string or None")
    return value


def _require_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ResultValidationError(
            f"metadata must be a mapping, got {type(value).__name__}"
        )
    metadata = dict(value)
    for key in metadata:
        if not isinstance(key, str):
            raise ResultValidationError("metadata keys must be strings")
        if key in _ITEM_CORE_FIELDS:
            raise ResultValidationError(
                f"metadata must not override core item field {key!r}"
            )
    return metadata


@dataclass(frozen=True)
class RecallContribution:
    """One recall source's contribution to a recommended movie."""

    source: RecallSource
    rank: int | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        try:
            source = coerce_recall_source(self.source)
        except RecallSourceError as exc:
            raise ResultValidationError(str(exc)) from exc
        object.__setattr__(self, "source", source)
        if self.rank is not None:
            object.__setattr__(self, "rank", _require_int("rank", self.rank, minimum=1))
        object.__setattr__(self, "score", _require_optional_score("score", self.score))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "rank": self.rank,
            "score": self.score,
        }


@dataclass(frozen=True)
class RecommendationItem:
    """One recommended movie with actual, not planned, score provenance.

    Multi-source recall is represented by ``recall_contributions``; a movie may
    come from one source, several sources, or none. Missing scores stay
    ``None`` and are never fabricated.
    """

    movie_id: int
    final_rank: int
    recall_contributions: tuple[RecallContribution, ...] = ()
    ranking_score: float | None = None
    reranking_score: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_int("movie_id", self.movie_id)
        object.__setattr__(
            self, "final_rank", _require_int("final_rank", self.final_rank, minimum=1)
        )
        if self.recall_contributions is None:
            raise ResultValidationError(
                "recall_contributions must be a collection or empty"
            )
        if isinstance(self.recall_contributions, (str, bytes)):
            raise ResultValidationError(
                "recall_contributions must be a collection, not a string"
            )
        contributions = tuple(self.recall_contributions)
        seen: set[RecallSource] = set()
        for contribution in contributions:
            if not isinstance(contribution, RecallContribution):
                raise ResultValidationError(
                    "recall_contributions must contain RecallContribution objects"
                )
            if contribution.source in seen:
                raise ResultValidationError(
                    f"Duplicate recall contribution for source "
                    f"{contribution.source.value!r}"
                )
            seen.add(contribution.source)
        object.__setattr__(self, "recall_contributions", contributions)
        object.__setattr__(
            self,
            "ranking_score",
            _require_optional_score("ranking_score", self.ranking_score),
        )
        object.__setattr__(
            self,
            "reranking_score",
            _require_optional_score("reranking_score", self.reranking_score),
        )
        object.__setattr__(self, "metadata", _require_metadata(self.metadata))

    @property
    def recall_sources(self) -> tuple[RecallSource, ...]:
        """All recall sources that contributed this movie, in input order."""
        return tuple(item.source for item in self.recall_contributions)

    @property
    def recall_source(self) -> RecallSource | None:
        """The sole recall source, or ``None`` when zero or several contributed."""
        sources = self.recall_sources
        return sources[0] if len(sources) == 1 else None

    @property
    def recall_rank(self) -> int | None:
        """Best (lowest) known recall rank, or ``None`` when unknown."""
        best = self._best_contribution()
        return None if best is None else best.rank

    @property
    def recall_score(self) -> float | None:
        """Score of the best-ranked contribution, or ``None`` when unknown."""
        best = self._best_contribution()
        return None if best is None else best.score

    def _best_contribution(self) -> RecallContribution | None:
        ranked = [item for item in self.recall_contributions if item.rank is not None]
        if ranked:
            return min(ranked, key=lambda item: item.rank or 0)
        return self.recall_contributions[0] if self.recall_contributions else None

    @classmethod
    def from_recommendation(
        cls,
        recommendation: Recommendation,
        *,
        final_rank: int | None = None,
        source: RecallSource | str | None = None,
    ) -> RecommendationItem:
        """Convert one existing recall ``Recommendation`` without copying types.

        When the source is not a recall algorithm (for example a fusion model),
        no contribution is invented and ``recall_contributions`` stays empty.
        """
        resolved: RecallSource | None = None
        if source is not None:
            try:
                resolved = coerce_recall_source(source)
            except RecallSourceError as exc:
                raise ResultValidationError(str(exc)) from exc
        else:
            try:
                resolved = coerce_recall_source(recommendation.algorithm)
            except RecallSourceError:
                resolved = None
        contributions: tuple[RecallContribution, ...] = ()
        if resolved is not None:
            contributions = (
                RecallContribution(
                    source=resolved,
                    rank=recommendation.rank,
                    score=recommendation.score,
                ),
            )
        return cls(
            movie_id=recommendation.movie_id,
            final_rank=recommendation.rank if final_rank is None else final_rank,
            recall_contributions=contributions,
            metadata=dict(recommendation.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "movie_id": self.movie_id,
            "final_rank": self.final_rank,
            "recall_contributions": [
                item.to_dict() for item in self.recall_contributions
            ],
            "ranking_score": self.ranking_score,
            "reranking_score": self.reranking_score,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RecommendationResult:
    """One user's complete recommendation output and diagnostics.

    ``ranking_model`` and ``reranking_method`` record what actually ran; a
    model that was only planned must stay ``None``. An empty result is valid
    only when a fallback reason or an execution trace explains it.
    """

    user_id: int
    recommended_items: tuple[RecommendationItem, ...]
    strategy_name: str
    recall_sources: tuple[RecallSource, ...] = ()
    ranking_model: str | None = None
    reranking_method: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None
    filtering_statistics: dict[str, int] = field(default_factory=dict)
    execution_trace: tuple[StageTrace, ...] = ()
    model_versions: dict[str, str] = field(default_factory=dict)
    experiment_id: str | None = None
    request_top_k: int | None = None

    def __post_init__(self) -> None:
        _require_int("user_id", self.user_id)
        if self.recommended_items is None:
            raise ResultValidationError(
                "recommended_items must be a collection or empty"
            )
        if isinstance(self.recommended_items, (str, bytes)):
            raise ResultValidationError(
                "recommended_items must be a collection, not a string"
            )
        items = tuple(self.recommended_items)
        for item in items:
            if not isinstance(item, RecommendationItem):
                raise ResultValidationError(
                    "recommended_items must contain RecommendationItem objects"
                )
        object.__setattr__(self, "recommended_items", items)
        if not isinstance(self.strategy_name, str) or not self.strategy_name.strip():
            raise ResultValidationError("strategy_name must be a non-empty string")
        try:
            sources = coerce_recall_sources(self.recall_sources)
        except RecallSourceError as exc:
            raise ResultValidationError(str(exc)) from exc
        object.__setattr__(self, "recall_sources", sources)
        object.__setattr__(
            self,
            "ranking_model",
            _require_optional_text("ranking_model", self.ranking_model),
        )
        object.__setattr__(
            self,
            "reranking_method",
            _require_optional_text("reranking_method", self.reranking_method),
        )
        if not isinstance(self.fallback_used, bool):
            raise ResultValidationError("fallback_used must be a boolean")
        fallback_reason = _require_optional_text(
            "fallback_reason", self.fallback_reason
        )
        if self.fallback_used and fallback_reason is None:
            raise ResultValidationError("fallback_used requires a fallback_reason")
        if not self.fallback_used and fallback_reason is not None:
            raise ResultValidationError(
                "fallback_reason is only allowed when fallback_used is True"
            )
        object.__setattr__(self, "fallback_reason", fallback_reason)
        object.__setattr__(
            self,
            "filtering_statistics",
            self._validate_counts("filtering_statistics", self.filtering_statistics),
        )
        if isinstance(self.execution_trace, (str, bytes)):
            raise ResultValidationError(
                "execution_trace must be a collection, not a string"
            )
        trace = tuple(self.execution_trace)
        for stage in trace:
            if not isinstance(stage, StageTrace):
                raise ResultValidationError(
                    "execution_trace must contain StageTrace objects"
                )
        object.__setattr__(self, "execution_trace", trace)
        object.__setattr__(
            self, "model_versions", self._validate_versions(self.model_versions)
        )
        object.__setattr__(
            self,
            "experiment_id",
            _require_optional_text("experiment_id", self.experiment_id),
        )
        if self.request_top_k is not None:
            object.__setattr__(
                self,
                "request_top_k",
                _require_int("request_top_k", self.request_top_k, minimum=1),
            )
            if len(items) > self.request_top_k:
                raise ResultValidationError(
                    f"recommended_items has {len(items)} items, exceeding "
                    f"request_top_k={self.request_top_k}"
                )
        movie_ids = [item.movie_id for item in items]
        if len(movie_ids) != len(set(movie_ids)):
            raise ResultValidationError("recommended_items contains duplicate movie_id")
        if not items and fallback_reason is None and not trace:
            raise ResultValidationError(
                "an empty result must retain a fallback_reason or execution_trace"
            )

    @staticmethod
    def _validate_counts(name: str, value: Any) -> dict[str, int]:
        if not isinstance(value, Mapping):
            raise ResultValidationError(
                f"{name} must be a mapping, got {type(value).__name__}"
            )
        counts: dict[str, int] = {}
        for key, count in value.items():
            if not isinstance(key, str) or not key:
                raise ResultValidationError(f"{name} keys must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int):
                raise ResultValidationError(f"{name}[{key!r}] must be an integer")
            if count < 0:
                raise ResultValidationError(f"{name}[{key!r}] must be non-negative")
            counts[key] = count
        return counts

    @staticmethod
    def _validate_versions(value: Any) -> dict[str, str]:
        if not isinstance(value, Mapping):
            raise ResultValidationError(
                f"model_versions must be a mapping, got {type(value).__name__}"
            )
        versions: dict[str, str] = {}
        for key, version in value.items():
            if not isinstance(key, str) or not key:
                raise ResultValidationError(
                    "model_versions keys must be non-empty strings"
                )
            if not isinstance(version, str) or not version.strip():
                raise ResultValidationError(
                    f"model_versions[{key!r}] must be a non-empty string"
                )
            versions[key] = version
        return versions

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly, log-safe representation."""
        return {
            "user_id": self.user_id,
            "recommended_items": [item.to_dict() for item in self.recommended_items],
            "strategy_name": self.strategy_name,
            "recall_sources": [source.value for source in self.recall_sources],
            "ranking_model": self.ranking_model,
            "reranking_method": self.reranking_method,
            "fallback_used": self.fallback_used,
            "fallback_reason": self.fallback_reason,
            "filtering_statistics": dict(self.filtering_statistics),
            "execution_trace": [stage.to_dict() for stage in self.execution_trace],
            "model_versions": dict(self.model_versions),
            "experiment_id": self.experiment_id,
            "request_top_k": self.request_top_k,
        }
