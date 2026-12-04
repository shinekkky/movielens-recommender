"""Tests for strategy configuration (Batch 6.1)."""

from __future__ import annotations

import json

import pytest

from src.recall.fusion import SOURCES
from src.strategy.config import StrategyConfig, StrategyConfigError
from src.strategy.sources import ALL_RECALL_SOURCES, RecallSource
from src.utils.config import Config


def test_default_configuration() -> None:
    config = StrategyConfig()

    assert config.default_top_k == 10
    assert config.enabled_recall_sources == ALL_RECALL_SOURCES
    assert config.ranking_enabled is True
    assert config.reranking_enabled is False
    assert config.fallback_enabled is True
    assert config.strict_mode is False


@pytest.mark.parametrize("top_k", [0, -5, True, "10", 2.5])
def test_invalid_default_top_k(top_k: object) -> None:
    with pytest.raises(StrategyConfigError, match="default_top_k"):
        StrategyConfig(default_top_k=top_k)


@pytest.mark.parametrize(
    "sources",
    [
        ("popular", "bm25"),
        ("popular", "popular"),
        (),
        "popular",
    ],
)
def test_invalid_enabled_recall_sources(sources: object) -> None:
    with pytest.raises(StrategyConfigError, match="(?i)recall source|empty"):
        StrategyConfig(enabled_recall_sources=sources)


@pytest.mark.parametrize(
    "field",
    ["ranking_enabled", "reranking_enabled", "fallback_enabled", "strict_mode"],
)
@pytest.mark.parametrize("value", [1, 0, "true", None])
def test_boolean_fields_are_strict(field: str, value: object) -> None:
    with pytest.raises(StrategyConfigError, match=f"{field} must be a boolean"):
        StrategyConfig(**{field: value})


def test_config_normalizes_source_strings() -> None:
    config = StrategyConfig(enabled_recall_sources=["popular", "als"])

    assert config.enabled_recall_sources == (
        RecallSource.POPULAR,
        RecallSource.ALS,
    )


def test_from_mapping_partial_values() -> None:
    config = StrategyConfig.from_mapping(
        {"default_top_k": 20, "ranking_enabled": False}
    )

    assert config.default_top_k == 20
    assert config.ranking_enabled is False
    assert config.enabled_recall_sources == ALL_RECALL_SOURCES


def test_from_mapping_rejects_unknown_fields() -> None:
    with pytest.raises(StrategyConfigError, match="Unknown strategy config fields"):
        StrategyConfig.from_mapping({"mmr_lambda": 0.5})


def test_from_config_reads_strategy_section() -> None:
    base = Config({"strategy": {"default_top_k": 5, "strict_mode": True}})

    config = StrategyConfig.from_config(base)

    assert config.default_top_k == 5
    assert config.strict_mode is True


def test_from_config_without_strategy_section_uses_defaults() -> None:
    config = StrategyConfig.from_config(Config({}))

    assert config == StrategyConfig()


def test_from_config_rejects_non_mapping_section() -> None:
    with pytest.raises(StrategyConfigError, match="must be a mapping"):
        StrategyConfig.from_config({"strategy": "invalid"})


def test_config_to_dict_is_json_serializable() -> None:
    payload = StrategyConfig().to_dict()

    assert payload["enabled_recall_sources"] == [
        "popular",
        "item_cf",
        "user_cf",
        "als",
    ]
    assert json.loads(json.dumps(payload)) == payload


def test_recall_source_enum_matches_existing_sources() -> None:
    assert [source.value for source in RecallSource] == list(SOURCES)
    assert set(RecallSource) == {RecallSource(source) for source in SOURCES}
