"""Tests for the unified recommendation context (Batch 6.1)."""

from __future__ import annotations

import json

import pytest

from src.strategy.context import ContextValidationError, RecommendationContext
from src.strategy.sources import RecallSource


def make_context(**overrides: object) -> RecommendationContext:
    values: dict[str, object] = {
        "user_id": 1,
        "user_history_count": 20,
        "user_positive_history_count": 12,
        "candidate_count": 150,
        "request_top_k": 10,
        "available_recall_sources": ("popular", "item_cf"),
        "user_activity_level": None,
        "experiment_id": "exp-001",
        "metadata": {"origin": "unit-test"},
    }
    values.update(overrides)
    return RecommendationContext(**values)  # type: ignore[arg-type]


def test_context_normal_construction() -> None:
    context = make_context()

    assert context.user_id == 1
    assert context.user_history_count == 20
    assert context.user_positive_history_count == 12
    assert context.candidate_count == 150
    assert context.request_top_k == 10
    assert context.available_recall_sources == (
        RecallSource.POPULAR,
        RecallSource.ITEM_CF,
    )
    assert context.user_activity_level is None
    assert context.experiment_id == "exp-001"


def test_context_to_dict_is_json_serializable() -> None:
    payload = make_context().to_dict()

    assert payload["available_recall_sources"] == ["popular", "item_cf"]
    assert json.loads(json.dumps(payload)) == payload


def test_context_accepts_enum_sources() -> None:
    context = make_context(
        available_recall_sources=(RecallSource.POPULAR, RecallSource.ALS)
    )

    assert context.available_recall_sources == (
        RecallSource.POPULAR,
        RecallSource.ALS,
    )


@pytest.mark.parametrize(
    "field",
    [
        "user_history_count",
        "user_positive_history_count",
        "candidate_count",
    ],
)
def test_context_rejects_negative_counts(field: str) -> None:
    with pytest.raises(ContextValidationError, match=">= 0"):
        make_context(**{field: -1})


def test_context_rejects_positive_history_above_history() -> None:
    with pytest.raises(ContextValidationError, match="must not exceed"):
        make_context(user_history_count=5, user_positive_history_count=6)


@pytest.mark.parametrize("top_k", [0, -3])
def test_context_rejects_non_positive_top_k(top_k: int) -> None:
    with pytest.raises(ContextValidationError, match="request_top_k"):
        make_context(request_top_k=top_k)


@pytest.mark.parametrize("top_k", [True, "10", 3.5])
def test_context_rejects_non_integer_top_k(top_k: object) -> None:
    with pytest.raises(ContextValidationError, match="must be an integer"):
        make_context(request_top_k=top_k)


@pytest.mark.parametrize("user_id", [True, "1", 1.5])
def test_context_rejects_non_integer_user_id(user_id: object) -> None:
    with pytest.raises(ContextValidationError, match="user_id"):
        make_context(user_id=user_id)


def test_context_allows_none_activity_level() -> None:
    assert make_context(user_activity_level=None).user_activity_level is None


@pytest.mark.parametrize("level", ["", "   "])
def test_context_rejects_blank_activity_level(level: str) -> None:
    with pytest.raises(ContextValidationError, match="user_activity_level"):
        make_context(user_activity_level=level)


def test_context_does_not_invent_activity_categories() -> None:
    context = make_context(user_activity_level="custom-segment")

    assert context.user_activity_level == "custom-segment"


@pytest.mark.parametrize(
    "key",
    ["request_top_k", "user_id", "available_recall_sources", "metadata"],
)
def test_context_metadata_cannot_override_core_fields(key: str) -> None:
    with pytest.raises(ContextValidationError, match="must not override"):
        make_context(metadata={key: "override"})


def test_context_rejects_non_mapping_metadata() -> None:
    with pytest.raises(ContextValidationError, match="metadata must be a mapping"):
        make_context(metadata=["not", "a", "mapping"])


@pytest.mark.parametrize(
    "sources",
    [
        ("popular", "unknown"),
        ("popular", "Popular"),
        ("popular", 1),
    ],
)
def test_context_rejects_invalid_sources(sources: tuple[object, ...]) -> None:
    with pytest.raises(ContextValidationError, match="(?i)recall source"):
        make_context(available_recall_sources=sources)


def test_context_rejects_duplicate_sources() -> None:
    with pytest.raises(ContextValidationError, match="Duplicate"):
        make_context(available_recall_sources=("popular", "popular"))


def test_context_rejects_bare_string_sources() -> None:
    with pytest.raises(ContextValidationError, match="collection"):
        make_context(available_recall_sources="popular")
