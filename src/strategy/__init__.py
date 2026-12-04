"""Batch 6.1 unified strategy interfaces and data contracts."""

from src.strategy.base import BaseRecommendationStrategy
from src.strategy.config import StrategyConfig, StrategyConfigError
from src.strategy.context import ContextValidationError, RecommendationContext
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
    ResultValidationError,
)
from src.strategy.sources import (
    ALL_RECALL_SOURCES,
    RecallSource,
    RecallSourceError,
    coerce_recall_source,
    coerce_recall_sources,
)
from src.strategy.trace import (
    StageTrace,
    TraceStatus,
    TraceValidationError,
    redact_sensitive_text,
)
from src.strategy.user_state import (
    UserState,
    UserStateClassifier,
    UserStateConfig,
    UserStateError,
    UserStateRecord,
)

__all__ = [
    "ALL_RECALL_SOURCES",
    "BaseRecommendationStrategy",
    "ContextValidationError",
    "RecallContribution",
    "RecallSource",
    "RecallSourceError",
    "RecommendationContext",
    "RecommendationItem",
    "RecommendationResult",
    "ResultValidationError",
    "StageTrace",
    "StrategyConfig",
    "StrategyConfigError",
    "TraceStatus",
    "TraceValidationError",
    "UserState",
    "UserStateClassifier",
    "UserStateConfig",
    "UserStateError",
    "UserStateRecord",
    "coerce_recall_source",
    "coerce_recall_sources",
    "redact_sensitive_text",
]
