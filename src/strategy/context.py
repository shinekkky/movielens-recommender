"""Unified recommendation context shared by all strategies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from src.strategy.sources import (
    RecallSource,
    RecallSourceError,
    coerce_recall_sources,
)


class ContextValidationError(ValueError):
    """Raised when a recommendation context is invalid."""


_CORE_FIELDS = frozenset(
    {
        "user_id",
        "user_history_count",
        "user_positive_history_count",
        "user_activity_level",
        "candidate_count",
        "available_recall_sources",
        "request_top_k",
        "experiment_id",
        "metadata",
    }
)


def _require_int(name: str, value: Any, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContextValidationError(
            f"{name} must be an integer, got {type(value).__name__}"
        )
    if minimum is not None and value < minimum:
        raise ContextValidationError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_optional_text(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ContextValidationError(f"{name} must be a non-empty string or None")
    return value


def _require_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ContextValidationError(
            f"metadata must be a mapping, got {type(value).__name__}"
        )
    metadata = dict(value)
    for key in metadata:
        if not isinstance(key, str):
            raise ContextValidationError("metadata keys must be strings")
        if key in _CORE_FIELDS:
            raise ContextValidationError(
                f"metadata must not override core context field {key!r}"
            )
    return metadata


@dataclass(frozen=True)
class RecommendationContext:
    """Request-level facts a strategy may use without touching raw data.

    The context is deliberately small: it never holds user history matrices or
    model objects, and constructing it performs no data loading. ``user_id``
    follows the existing integer MovieLens ID convention. ``metadata`` is for
    free-form diagnostics only and may not shadow core fields.
    """

    user_id: int
    user_history_count: int
    user_positive_history_count: int
    candidate_count: int
    request_top_k: int
    available_recall_sources: tuple[RecallSource, ...]
    user_activity_level: str | None = None
    experiment_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_int("user_id", self.user_id)
        _require_int("user_history_count", self.user_history_count, minimum=0)
        _require_int(
            "user_positive_history_count",
            self.user_positive_history_count,
            minimum=0,
        )
        _require_int("candidate_count", self.candidate_count, minimum=0)
        _require_int("request_top_k", self.request_top_k, minimum=1)
        if self.user_positive_history_count > self.user_history_count:
            raise ContextValidationError(
                "user_positive_history_count must not exceed user_history_count"
            )
        try:
            sources = coerce_recall_sources(self.available_recall_sources)
        except RecallSourceError as exc:
            raise ContextValidationError(str(exc)) from exc
        object.__setattr__(self, "available_recall_sources", sources)
        activity_level = _require_optional_text(
            "user_activity_level", self.user_activity_level
        )
        object.__setattr__(self, "user_activity_level", activity_level)
        experiment_id = _require_optional_text("experiment_id", self.experiment_id)
        object.__setattr__(self, "experiment_id", experiment_id)
        object.__setattr__(self, "metadata", _require_metadata(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly, log-safe representation."""
        return {
            "user_id": self.user_id,
            "user_history_count": self.user_history_count,
            "user_positive_history_count": self.user_positive_history_count,
            "user_activity_level": self.user_activity_level,
            "candidate_count": self.candidate_count,
            "available_recall_sources": [
                source.value for source in self.available_recall_sources
            ],
            "request_top_k": self.request_top_k,
            "experiment_id": self.experiment_id,
            "metadata": dict(self.metadata),
        }
