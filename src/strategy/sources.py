"""Canonical recall source identifiers shared by the strategy layer."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum


class RecallSourceError(ValueError):
    """Raised when a value is not a known recall source."""


class RecallSource(StrEnum):
    """Recall algorithms that may contribute candidates to a recommendation.

    Values intentionally match ``src.recall.fusion.SOURCES`` so strategy
    records stay compatible with Batch 3/4 artifacts and ranking features.
    """

    POPULAR = "popular"
    ITEM_CF = "item_cf"
    USER_CF = "user_cf"
    ALS = "als"


ALL_RECALL_SOURCES: tuple[RecallSource, ...] = tuple(RecallSource)


def coerce_recall_source(value: RecallSource | str) -> RecallSource:
    """Return a ``RecallSource`` for a member or its exact string value."""
    if isinstance(value, RecallSource):
        return value
    if isinstance(value, str):
        try:
            return RecallSource(value)
        except ValueError as exc:
            allowed = ", ".join(source.value for source in RecallSource)
            raise RecallSourceError(
                f"Unknown recall source {value!r}; expected one of {allowed}"
            ) from exc
    raise RecallSourceError(
        f"Recall source must be RecallSource or str, got {type(value).__name__}"
    )


def coerce_recall_sources(
    values: Iterable[RecallSource | str],
) -> tuple[RecallSource, ...]:
    """Normalize an iterable of sources, rejecting strings and duplicates."""
    if isinstance(values, (str, bytes)):
        raise RecallSourceError(
            "Recall sources must be a collection of sources, not a single string"
        )
    if not isinstance(values, Iterable):
        raise RecallSourceError(
            f"Recall sources must be an iterable, got {type(values).__name__}"
        )
    sources: list[RecallSource] = []
    seen: set[RecallSource] = set()
    for value in values:
        source = coerce_recall_source(value)
        if source in seen:
            raise RecallSourceError(f"Duplicate recall source {source.value!r}")
        seen.add(source)
        sources.append(source)
    return tuple(sources)
