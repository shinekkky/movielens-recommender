"""Strategy configuration and validation for Batch 6.1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.strategy.sources import (
    ALL_RECALL_SOURCES,
    RecallSource,
    RecallSourceError,
    coerce_recall_sources,
)
from src.utils.config import Config


class StrategyConfigError(ValueError):
    """Raised when strategy configuration is invalid."""


_KNOWN_FIELDS = frozenset(
    {
        "default_top_k",
        "enabled_recall_sources",
        "ranking_enabled",
        "reranking_enabled",
        "fallback_enabled",
        "strict_mode",
    }
)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise StrategyConfigError(
            f"{name} must be a boolean, got {type(value).__name__}"
        )
    return value


@dataclass(frozen=True)
class StrategyConfig:
    """Base settings for recommendation strategies.

    Only fields with implemented meaning are defined here; cold-start
    thresholds, MMR parameters, and user routing rules belong to later stages.
    """

    default_top_k: int = 10
    enabled_recall_sources: tuple[RecallSource, ...] = ALL_RECALL_SOURCES
    ranking_enabled: bool = True
    reranking_enabled: bool = False
    fallback_enabled: bool = True
    strict_mode: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.default_top_k, bool)
            or not isinstance(self.default_top_k, int)
            or self.default_top_k < 1
        ):
            raise StrategyConfigError(
                f"default_top_k must be a positive integer, got {self.default_top_k!r}"
            )
        try:
            sources = coerce_recall_sources(self.enabled_recall_sources)
        except RecallSourceError as exc:
            raise StrategyConfigError(str(exc)) from exc
        if not sources:
            raise StrategyConfigError("enabled_recall_sources must not be empty")
        object.__setattr__(self, "enabled_recall_sources", sources)
        object.__setattr__(
            self,
            "ranking_enabled",
            _require_bool("ranking_enabled", self.ranking_enabled),
        )
        object.__setattr__(
            self,
            "reranking_enabled",
            _require_bool("reranking_enabled", self.reranking_enabled),
        )
        object.__setattr__(
            self,
            "fallback_enabled",
            _require_bool("fallback_enabled", self.fallback_enabled),
        )
        object.__setattr__(
            self, "strict_mode", _require_bool("strict_mode", self.strict_mode)
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> StrategyConfig:
        """Build a config from one mapping, rejecting unknown keys."""
        if not isinstance(values, Mapping):
            raise StrategyConfigError(
                f"strategy config must be a mapping, got {type(values).__name__}"
            )
        unknown = sorted(set(values) - _KNOWN_FIELDS)
        if unknown:
            raise StrategyConfigError(f"Unknown strategy config fields: {unknown}")
        return cls(**dict(values))

    @classmethod
    def from_config(cls, config: Config | Mapping[str, Any]) -> StrategyConfig:
        """Read the optional ``strategy`` section of the existing base config.

        When the section is absent the documented defaults are returned; this
        reuses the project's existing ``Config`` loader instead of adding a new
        configuration dependency.
        """
        if not isinstance(config, Mapping):
            raise StrategyConfigError(
                f"base config must be a mapping, got {type(config).__name__}"
            )
        section = config.get("strategy")
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise StrategyConfigError(
                "base config 'strategy' section must be a mapping"
            )
        return cls.from_mapping(section)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly configuration snapshot."""
        return {
            "default_top_k": self.default_top_k,
            "enabled_recall_sources": [
                source.value for source in self.enabled_recall_sources
            ],
            "ranking_enabled": self.ranking_enabled,
            "reranking_enabled": self.reranking_enabled,
            "fallback_enabled": self.fallback_enabled,
            "strict_mode": self.strict_mode,
        }
