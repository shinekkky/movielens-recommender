"""Train-only popular fallback strategy (Batch 6.2.2).

The fallback strategy is deliberately narrow: it can only emit global
popularity recommendations computed from Train positive feedback. It never
pretends to personalize, never reads Validation/Test data, and never
fabricates ranking scores. Personalized recall is supplied by an optional
upstream :class:`~src.strategy.base.BaseRecommendationStrategy`; when the
user state allows personalization the upstream result is preserved, and the
popular list is only used when recall is empty or fails in a recoverable way.

User-state routing is intentionally *not* a full router here. The only
decision surface exposed to a future router is
:meth:`PopularFallbackStrategy.direct_fallback_reason`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from time import perf_counter
from typing import Any

from src.recall.popular import PopularRecommender
from src.strategy.base import BaseRecommendationStrategy
from src.strategy.context import RecommendationContext
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
)
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus
from src.strategy.user_state import UserState, UserStateClassifier
from src.utils.config import Config

POPULAR_MODEL_VERSION = "train-positive-users-v1"


class FallbackConfigError(ValueError):
    """Raised when fallback configuration is invalid."""


class FallbackError(ValueError):
    """Raised when the fallback strategy is misconfigured or misused."""


class RecoverableRecallError(RuntimeError):
    """Explicit signal that personalized recall failed recoverably.

    Raise this (or let a timeout propagate) when the upstream strategy has a
    transient operational failure and popular fallback is an acceptable
    degradation. Configuration/data/programming errors must not use it.
    """


#: Exceptions that signal a recoverable personalized-recall failure. Anything
#: outside this tuple is a configuration, data-structure, or programming error
#: and must propagate to the caller instead of being silently replaced by
#: popular recommendations.
RECOVERABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    RecoverableRecallError,
    TimeoutError,
)


class FallbackReason(StrEnum):
    """Why the popular fallback ran.

    Values are stable lowercase strings so they can be serialized directly
    into ``RecommendationResult.fallback_reason`` and trace metadata.
    """

    COLD_START_USER = "cold_start_user"
    NO_POSITIVE_HISTORY = "no_positive_history"
    EMPTY_RECALL = "empty_recall"
    RECALL_FAILURE = "recall_failure"


_KNOWN_FALLBACK_FIELDS = frozenset({"enabled", "strategy", "top_k", "exclude_seen"})
_SUPPORTED_FALLBACK_STRATEGIES = frozenset({"popular"})


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise FallbackConfigError(
            f"{name} must be a boolean, got {type(value).__name__}"
        )
    return value


@dataclass(frozen=True)
class FallbackConfig:
    """Settings for the Train-only popular fallback.

    ``top_k`` is the configured output cap. The effective cap for one request
    is ``min(top_k, context.request_top_k)`` so a single request can never
    exceed its own requested size.
    """

    enabled: bool = True
    strategy: str = "popular"
    top_k: int = 20
    exclude_seen: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", _require_bool("enabled", self.enabled))
        if (
            not isinstance(self.strategy, str)
            or self.strategy not in _SUPPORTED_FALLBACK_STRATEGIES
        ):
            allowed = ", ".join(sorted(_SUPPORTED_FALLBACK_STRATEGIES))
            raise FallbackConfigError(
                f"strategy must be one of {allowed}, got {self.strategy!r}"
            )
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or self.top_k < 1
        ):
            raise FallbackConfigError(
                f"top_k must be a positive integer, got {self.top_k!r}"
            )
        object.__setattr__(
            self,
            "exclude_seen",
            _require_bool("exclude_seen", self.exclude_seen),
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> FallbackConfig:
        """Build a config from one mapping, rejecting unknown keys."""
        if not isinstance(values, Mapping):
            raise FallbackConfigError(
                f"fallback config must be a mapping, got {type(values).__name__}"
            )
        unknown = sorted(set(values) - _KNOWN_FALLBACK_FIELDS)
        if unknown:
            raise FallbackConfigError(f"Unknown fallback config fields: {unknown}")
        return cls(**dict(values))

    @classmethod
    def from_config(cls, config: Config | Mapping[str, Any]) -> FallbackConfig:
        """Read the optional ``fallback`` section of a config mapping.

        When the section is absent the documented defaults are returned; this
        mirrors ``UserStateConfig.from_config`` and reuses the existing
        ``Config`` loader instead of adding a configuration dependency.
        """
        if not isinstance(config, Mapping):
            raise FallbackConfigError(
                f"base config must be a mapping, got {type(config).__name__}"
            )
        section = config.get("fallback")
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise FallbackConfigError(
                "base config 'fallback' section must be a mapping"
            )
        return cls.from_mapping(section)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly configuration snapshot."""
        return {
            "enabled": self.enabled,
            "strategy": self.strategy,
            "top_k": self.top_k,
            "exclude_seen": self.exclude_seen,
        }


def _elapsed_ms(started: float) -> float:
    return round((perf_counter() - started) * 1000, 4)


class PopularFallbackStrategy(BaseRecommendationStrategy):
    """Global popularity fallback built exclusively from Train feedback.

    The strategy is stateless per request. All popularity statistics come from
    the injected :class:`PopularRecommender`, which is constructed from a
    Train-only :class:`~src.recall.data.RecallDataset`. No Validation/Test
    artifact is read at any point.
    """

    strategy_name = "popular_fallback"

    def __init__(
        self,
        popular_recommender: PopularRecommender,
        *,
        config: FallbackConfig | None = None,
        upstream: BaseRecommendationStrategy | None = None,
        user_state_classifier: UserStateClassifier | None = None,
    ) -> None:
        if not isinstance(popular_recommender, PopularRecommender):
            raise FallbackError(
                "popular_recommender must be a PopularRecommender, got "
                f"{type(popular_recommender).__name__}"
            )
        if config is not None and not isinstance(config, FallbackConfig):
            raise FallbackError(
                f"config must be a FallbackConfig, got {type(config).__name__}"
            )
        if upstream is not None and not isinstance(
            upstream, BaseRecommendationStrategy
        ):
            raise FallbackError(
                "upstream must be a BaseRecommendationStrategy or None, got "
                f"{type(upstream).__name__}"
            )
        if user_state_classifier is not None and not isinstance(
            user_state_classifier, UserStateClassifier
        ):
            raise FallbackError(
                "user_state_classifier must be a UserStateClassifier or None, "
                f"got {type(user_state_classifier).__name__}"
            )

        resolved_config = config or FallbackConfig()
        if resolved_config.top_k > popular_recommender.max_top_k:
            raise FallbackConfigError(
                f"fallback top_k={resolved_config.top_k} exceeds the popular "
                f"recommender max_top_k={popular_recommender.max_top_k}"
            )

        self.popular_recommender = popular_recommender
        self.config = resolved_config
        self.upstream = upstream
        self.user_state_classifier = user_state_classifier or UserStateClassifier()

    # ------------------------------------------------------------------ #
    # State decision surface (used by a future router)
    # ------------------------------------------------------------------ #
    def _resolve_state(self, context: RecommendationContext) -> UserState:
        if context.user_activity_level is not None:
            try:
                return UserState(context.user_activity_level)
            except ValueError as exc:
                allowed = ", ".join(state.value for state in UserState)
                raise FallbackError(
                    f"Unknown user_activity_level "
                    f"{context.user_activity_level!r}; expected one of {allowed}"
                ) from exc
        return self.user_state_classifier.classify(
            context.user_history_count,
            context.user_positive_history_count,
        )

    def direct_fallback_reason(
        self,
        context: RecommendationContext,
    ) -> FallbackReason | None:
        """Return the direct-popular reason for a context, or ``None``.

        ``None`` means personalization is preferred: either the user is
        normal-activity, or a low-activity user still has positive history.
        Empty-recall and failure reasons are only knowable after running the
        upstream strategy and therefore never appear here.
        """
        return self._direct_reason(self._resolve_state(context), context)

    @staticmethod
    def _direct_reason(
        state: UserState,
        context: RecommendationContext,
    ) -> FallbackReason | None:
        if state is UserState.COLD_START:
            return FallbackReason.COLD_START_USER
        if state is UserState.LOW_ACTIVITY and context.user_positive_history_count < 1:
            return FallbackReason.NO_POSITIVE_HISTORY
        return None

    # ------------------------------------------------------------------ #
    # Public strategy contract
    # ------------------------------------------------------------------ #
    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        started_at = datetime.now(UTC)
        started = perf_counter()
        state = self._resolve_state(context)
        direct_reason = self._direct_reason(state, context)
        if direct_reason is not None:
            return self._popular_result(
                context,
                reason=direct_reason,
                state=state,
                started_at=started_at,
                started=started,
            )

        if state is UserState.NORMAL_ACTIVITY:
            # Normal users keep the personalized path; the fallback must not
            # unconditionally override their result.
            return self._preserved_result(
                context,
                self._run_upstream(context),
                state,
                started_at,
                started,
            )

        # LOW_ACTIVITY with at least one positive interaction: prefer
        # personalization and only fall back when recall is empty or fails in
        # a recoverable way.
        return self._personalized_or_fallback(context, state, started_at, started)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _run_upstream(self, context: RecommendationContext) -> RecommendationResult:
        if self.upstream is None:
            raise FallbackError(
                "personalized recall is required for user states with positive "
                "history; pass an upstream BaseRecommendationStrategy"
            )
        return self.upstream.recommend(context)

    def _personalized_or_fallback(
        self,
        context: RecommendationContext,
        state: UserState,
        started_at: datetime,
        started: float,
    ) -> RecommendationResult:
        if self.upstream is None:
            raise FallbackError(
                "personalized recall is required for low-activity users with "
                "positive history; pass an upstream BaseRecommendationStrategy"
            )
        try:
            upstream_result = self.upstream.recommend(context)
        except RECOVERABLE_EXCEPTIONS as exc:
            return self._popular_result(
                context,
                reason=FallbackReason.RECALL_FAILURE,
                state=state,
                started_at=started_at,
                started=started,
                status=TraceStatus.DEGRADED,
                error=exc,
            )
        if upstream_result.recommended_items:
            return self._preserved_result(
                context, upstream_result, state, started_at, started
            )
        return self._popular_result(
            context,
            reason=FallbackReason.EMPTY_RECALL,
            state=state,
            started_at=started_at,
            started=started,
            status=TraceStatus.DEGRADED,
        )

    def _preserved_result(
        self,
        context: RecommendationContext,
        upstream_result: RecommendationResult,
        state: UserState,
        started_at: datetime,
        started: float,
    ) -> RecommendationResult:
        """Keep the upstream personalized result and append a decision trace."""
        trace = StageTrace(
            stage_name=self.strategy_name,
            status=TraceStatus.SKIPPED,
            started_at=started_at,
            duration_ms=_elapsed_ms(started),
            input_count=len(upstream_result.recommended_items),
            output_count=len(upstream_result.recommended_items),
            metadata={
                "fallback_used": False,
                "decision": "personalized_preserved",
                "user_state": state.value,
                "upstream_strategy": upstream_result.strategy_name,
                "request_top_k": context.request_top_k,
            },
        )
        return replace(
            upstream_result,
            execution_trace=(*upstream_result.execution_trace, trace),
        )

    def _popular_result(
        self,
        context: RecommendationContext,
        *,
        reason: FallbackReason,
        state: UserState,
        started_at: datetime,
        started: float,
        status: TraceStatus = TraceStatus.SUCCESS,
        error: BaseException | None = None,
    ) -> RecommendationResult:
        if not self.config.enabled:
            if error is not None:
                # A disabled fallback must not swallow a recoverable recall
                # failure; the caller needs the original reason.
                raise error
            return self._disabled_result(context, reason, state, started_at, started)

        items, statistics = self._build_popular_items(context, reason)
        trace_status = status
        if trace_status is TraceStatus.SUCCESS and not items:
            # A configured fallback that produced nothing is a degraded path,
            # not a successful recommendation.
            trace_status = TraceStatus.DEGRADED

        trace = StageTrace(
            stage_name=self.strategy_name,
            status=trace_status,
            started_at=started_at,
            duration_ms=_elapsed_ms(started),
            input_count=statistics["candidate_pool"],
            output_count=len(items),
            error_type=type(error).__name__ if error is not None else None,
            error_message=str(error) if error is not None else None,
            metadata={
                "fallback_used": True,
                "fallback_reason": reason.value,
                "recall_source": RecallSource.POPULAR.value,
                "user_state": state.value,
                "request_top_k": context.request_top_k,
                "effective_top_k": statistics["effective_top_k"],
                "candidate_pool": statistics["candidate_pool"],
                "seen_removed": statistics["seen_removed"],
                "duplicate_removed": statistics["duplicate_removed"],
                "invalid_removed": statistics["invalid_removed"],
                "model_version": POPULAR_MODEL_VERSION,
            },
        )
        return RecommendationResult(
            user_id=context.user_id,
            recommended_items=items,
            strategy_name=self.strategy_name,
            recall_sources=(RecallSource.POPULAR,),
            ranking_model=None,
            reranking_method=None,
            fallback_used=True,
            fallback_reason=reason.value,
            filtering_statistics={
                "candidate_pool": statistics["candidate_pool"],
                "seen_removed": statistics["seen_removed"],
                "duplicate_removed": statistics["duplicate_removed"],
                "invalid_removed": statistics["invalid_removed"],
                "returned": len(items),
            },
            execution_trace=(trace,),
            model_versions={"popular": POPULAR_MODEL_VERSION},
            experiment_id=context.experiment_id,
            request_top_k=context.request_top_k,
        )

    def _disabled_result(
        self,
        context: RecommendationContext,
        reason: FallbackReason,
        state: UserState,
        started_at: datetime,
        started: float,
    ) -> RecommendationResult:
        trace = StageTrace(
            stage_name=self.strategy_name,
            status=TraceStatus.SKIPPED,
            started_at=started_at,
            duration_ms=_elapsed_ms(started),
            input_count=0,
            output_count=0,
            metadata={
                "fallback_used": False,
                "decision": "fallback_disabled",
                "would_be_reason": reason.value,
                "user_state": state.value,
                "request_top_k": context.request_top_k,
            },
        )
        return RecommendationResult(
            user_id=context.user_id,
            recommended_items=(),
            strategy_name=self.strategy_name,
            # No recall source contributed when the fallback is disabled.
            recall_sources=(),
            execution_trace=(trace,),
            experiment_id=context.experiment_id,
            request_top_k=context.request_top_k,
        )

    def _build_popular_items(
        self,
        context: RecommendationContext,
        reason: FallbackReason,
    ) -> tuple[tuple[RecommendationItem, ...], dict[str, int]]:
        """Filter the Train-only popular pool into ranked fallback items.

        The candidate pool is over-fetched to the recommender's ``max_top_k``
        so that seen-item filtering can still fill the configured output cap.
        The returned count is always bounded by
        ``min(config.top_k, context.request_top_k)``.
        """
        dataset = self.popular_recommender.dataset
        effective_top_k = min(self.config.top_k, context.request_top_k)
        raw_candidates = self.popular_recommender.top_items(
            self.popular_recommender.max_top_k
        )
        seen_movie_ids = (
            self._seen_movie_ids(context.user_id) if self.config.exclude_seen else set()
        )

        items: list[RecommendationItem] = []
        produced: set[int] = set()
        seen_removed = 0
        duplicate_removed = 0
        invalid_removed = 0

        for movie_id, score in raw_candidates:
            if movie_id in seen_movie_ids:
                seen_removed += 1
                continue
            if dataset.movie_index(movie_id) is None:
                invalid_removed += 1
                continue
            if movie_id in produced:
                duplicate_removed += 1
                continue
            produced.add(movie_id)
            rank = len(items) + 1
            items.append(
                RecommendationItem(
                    movie_id=movie_id,
                    final_rank=rank,
                    recall_contributions=(
                        RecallContribution(
                            source=RecallSource.POPULAR,
                            rank=rank,
                            score=float(score),
                        ),
                    ),
                    metadata={
                        "fallback": True,
                        "fallback_reason": reason.value,
                        "score_source": "train_positive_users",
                        "positive_users": int(score),
                        "model_version": POPULAR_MODEL_VERSION,
                    },
                )
            )
            if len(items) >= effective_top_k:
                break

        statistics = {
            "effective_top_k": effective_top_k,
            "candidate_pool": len(raw_candidates),
            "seen_removed": seen_removed,
            "duplicate_removed": duplicate_removed,
            "invalid_removed": invalid_removed,
        }
        return tuple(items), statistics

    def _seen_movie_ids(self, user_id: int) -> set[int]:
        """Return Train-seen movie IDs for one user (empty for unknown users)."""
        dataset = self.popular_recommender.dataset
        user_index = dataset.user_index(user_id)
        if user_index is None:
            return set()
        indices = dataset.seen_movie_indices(user_index)
        return {int(movie_id) for movie_id in dataset.movie_ids[indices]}
