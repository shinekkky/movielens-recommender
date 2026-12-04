"""Unified recommendation strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.strategy.context import RecommendationContext
from src.strategy.result import RecommendationResult


class BaseRecommendationStrategy(ABC):
    """Abstract interface for a complete recommendation strategy.

    A strategy receives an already-built :class:`RecommendationContext` and
    returns the unified :class:`RecommendationResult`. The base class knows
    nothing about concrete recall algorithms, rankers, or routing; subclasses
    supply those dependencies themselves.
    """

    strategy_name: str

    @abstractmethod
    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        """Produce one recommendation result for the given context."""
