"""Batch 6.1 unified strategy interfaces and data contracts."""

from src.strategy.base import BaseRecommendationStrategy
from src.strategy.config import StrategyConfig, StrategyConfigError
from src.strategy.context import ContextValidationError, RecommendationContext
from src.strategy.fallback import (
    POPULAR_MODEL_VERSION,
    FallbackConfig,
    FallbackConfigError,
    FallbackError,
    FallbackReason,
    PopularFallbackStrategy,
    RecoverableRecallError,
)
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
    ResultValidationError,
)
from src.strategy.router import (
    RecommendationRouter,
    Route,
    RouterConfig,
    RouterConfigError,
    RouterError,
    RouteStatisticsRecorder,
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
    "POPULAR_MODEL_VERSION",
    "BaseRecommendationStrategy",
    "ContextValidationError",
    "FallbackConfig",
    "FallbackConfigError",
    "FallbackError",
    "FallbackReason",
    "PopularFallbackStrategy",
    "RecallContribution",
    "RecallSource",
    "RecallSourceError",
    "RecommendationContext",
    "RecommendationItem",
    "RecommendationResult",
    "RecommendationRouter",
    "RecoverableRecallError",
    "ResultValidationError",
    "Route",
    "RouteStatisticsRecorder",
    "RouterConfig",
    "RouterConfigError",
    "RouterError",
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
