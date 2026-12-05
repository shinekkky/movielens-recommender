"""Recommendation request router (Batch 6.2.3).

The router orchestrates one recommendation request: it classifies the user
state, selects a route, delegates execution to the personalized strategy or
the Train-only popular fallback, and records the orchestration trail as
:class:`~src.strategy.trace.StageTrace` records. It never recomputes recall,
popularity, or filtering: those live in the delegated strategies.

Routing table (identical to the Batch 6.2.2 fallback semantics):

=========================  =====================  =============================
State                      Condition              Route
=========================  =====================  =============================
``COLD_START``             any                    ``direct_fallback``
``LOW_ACTIVITY``           positive history == 0  ``direct_fallback``
``LOW_ACTIVITY``           positive history >= 1  ``personalized_with_fallback``
``NORMAL_ACTIVITY``        any                    ``personalized``
=========================  =====================  =============================

For ``personalized_with_fallback`` the router delegates to the wired
:class:`~src.strategy.fallback.PopularFallbackStrategy`, which runs the
personalized strategy exactly once and falls back on empty recall or
recoverable failures. For ``personalized`` (normal-activity users) the router
calls the personalized strategy directly: its results are preserved as-is,
including empty results, and its exceptions propagate.

The :class:`RouteStatisticsRecorder` produces **offline simulation**
statistics only; it must never be reported as online A/B evidence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from enum import StrEnum
from time import perf_counter
from typing import Any

from src.strategy.base import BaseRecommendationStrategy
from src.strategy.context import RecommendationContext
from src.strategy.fallback import PopularFallbackStrategy
from src.strategy.result import RecommendationResult
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus
from src.strategy.user_state import UserState, UserStateClassifier
from src.utils.config import Config


class RouterConfigError(ValueError):
    """Raised when router configuration or wiring is invalid."""


class RouterError(ValueError):
    """Raised when a routed request is invalid or internally inconsistent."""


class Route(StrEnum):
    """Which execution path the router selects for one request."""

    DIRECT_FALLBACK = "direct_fallback"
    PERSONALIZED_WITH_FALLBACK = "personalized_with_fallback"
    PERSONALIZED = "personalized"


_ROUTE_REASONS: dict[Route, str] = {
    Route.DIRECT_FALLBACK: "cold_start_or_no_positive_history",
    Route.PERSONALIZED_WITH_FALLBACK: "low_activity_with_positive_history",
    Route.PERSONALIZED: "normal_activity_keeps_personalized_path",
}


def _now() -> datetime:
    return datetime.now(UTC)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, 4)


_KNOWN_ROUTER_FIELDS = frozenset({"max_request_top_k"})


@dataclass(frozen=True)
class RouterConfig:
    """Router settings.

    ``max_request_top_k`` optionally rejects requests whose
    ``RecommendationContext.request_top_k`` exceeds the bound; ``None``
    disables the check. The default aligns with the recall layer's
    ``recommendation.max_top_k`` so oversized requests fail early with a
    clear router error instead of a deep recall error.
    """

    max_request_top_k: int | None = 100

    def __post_init__(self) -> None:
        if self.max_request_top_k is None:
            return
        value = self.max_request_top_k
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise RouterConfigError(
                f"max_request_top_k must be a positive integer or None, got {value!r}"
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> RouterConfig:
        """Build a config from one mapping, rejecting unknown keys."""
        if not isinstance(values, Mapping):
            raise RouterConfigError(
                f"router config must be a mapping, got {type(values).__name__}"
            )
        unknown = sorted(set(values) - _KNOWN_ROUTER_FIELDS)
        if unknown:
            raise RouterConfigError(f"Unknown router config fields: {unknown}")
        return cls(**dict(values))

    @classmethod
    def from_config(cls, config: Config | Mapping[str, Any]) -> RouterConfig:
        """Read the optional ``router`` section of a config mapping."""
        if not isinstance(config, Mapping):
            raise RouterConfigError(
                f"base config must be a mapping, got {type(config).__name__}"
            )
        section = config.get("router")
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise RouterConfigError("base config 'router' section must be a mapping")
        return cls.from_mapping(section)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly configuration snapshot."""
        return {"max_request_top_k": self.max_request_top_k}


class RouteStatisticsRecorder:
    """Offline simulation statistics for routed requests.

    The recorder distinguishes three magnitudes that must not be conflated:
    unique ``users`` per state, ``requests`` per state (one user may request
    many times), and ``items_returned`` (recommended entries). Because there
    is no live traffic in this project, every summary is explicitly labelled
    ``offline_simulation`` and must not be presented as online performance.
    """

    def __init__(self, catalog_size: int | None = None) -> None:
        if catalog_size is not None and (
            isinstance(catalog_size, bool)
            or not isinstance(catalog_size, int)
            or catalog_size < 1
        ):
            raise RouterConfigError(
                f"catalog_size must be a positive integer or None, got {catalog_size!r}"
            )
        self.catalog_size = catalog_size
        self._requests: Counter[str] = Counter()
        self._users: dict[str, set[int]] = {state.value: set() for state in UserState}
        self._personalized_used: Counter[str] = Counter()
        self._fallback_triggered: Counter[str] = Counter()
        self._empty_results: Counter[str] = Counter()
        self._items_returned: Counter[str] = Counter()
        self._result_sizes: Counter[int] = Counter()
        self._popular_movie_ids: set[int] = set()
        self._routes: Counter[str] = Counter()
        self._fallback_reasons: Counter[str] = Counter()
        self._reasons_by_state: dict[str, Counter[str]] = {
            state.value: Counter() for state in UserState
        }

    @staticmethod
    def _state_key(state: UserState | str) -> str:
        if isinstance(state, UserState):
            return state.value
        if isinstance(state, str) and state in {item.value for item in UserState}:
            return state
        allowed = ", ".join(state.value for state in UserState)
        raise RouterError(f"Unknown user state {state!r}; expected one of {allowed}")

    def record(
        self,
        state: UserState | str,
        context: RecommendationContext,
        result: RecommendationResult,
        *,
        route: Route | str | None = None,
    ) -> None:
        """Record one successful routed request.

        ``route`` optionally attributes the request to one :class:`Route`
        path; callers that know the route (the router itself) pass it so
        route execution counts can be reported alongside state statistics.
        """
        if not isinstance(context, RecommendationContext):
            raise RouterError(
                f"context must be a RecommendationContext, got {type(context).__name__}"
            )
        if not isinstance(result, RecommendationResult):
            raise RouterError(
                f"result must be a RecommendationResult, got {type(result).__name__}"
            )
        key = self._state_key(state)
        if route is not None:
            self._routes[self._route_key(route)] += 1
        self._requests[key] += 1
        self._users[key].add(context.user_id)
        if result.fallback_used:
            self._fallback_triggered[key] += 1
            if result.fallback_reason is not None:
                self._fallback_reasons[result.fallback_reason] += 1
                self._reasons_by_state[key][result.fallback_reason] += 1
        else:
            self._personalized_used[key] += 1
        items = result.recommended_items
        if not items:
            self._empty_results[key] += 1
        self._items_returned[key] += len(items)
        self._result_sizes[len(items)] += 1
        for item in items:
            if RecallSource.POPULAR in item.recall_sources:
                self._popular_movie_ids.add(item.movie_id)

    @staticmethod
    def _route_key(route: Route | str) -> str:
        if isinstance(route, Route):
            return route.value
        if isinstance(route, str) and route in {item.value for item in Route}:
            return route
        allowed = ", ".join(item.value for item in Route)
        raise RouterError(f"Unknown route {route!r}; expected one of {allowed}")

    def summary(self) -> dict[str, Any]:
        """Return a JSON-friendly offline simulation summary."""
        per_state: dict[str, dict[str, Any]] = {}
        for state in UserState:
            key = state.value
            requests = self._requests[key]
            per_state[key] = {
                "users": len(self._users[key]),
                "requests": requests,
                "personalized_used": self._personalized_used[key],
                "fallback_triggered": self._fallback_triggered[key],
                "empty_results": self._empty_results[key],
                "items_returned": self._items_returned[key],
                "personalized_usage_rate": _rate(
                    self._personalized_used[key], requests
                ),
                "fallback_rate": _rate(self._fallback_triggered[key], requests),
                "empty_result_rate": _rate(self._empty_results[key], requests),
            }
        all_users: set[int] = set()
        for users in self._users.values():
            all_users |= users
        popular: dict[str, Any] = {
            "distinct_movie_ids": len(self._popular_movie_ids),
            "catalog_size": self.catalog_size,
            "coverage": (
                _rate(len(self._popular_movie_ids), self.catalog_size)
                if self.catalog_size is not None
                else None
            ),
        }
        sizes = {str(size): count for size, count in sorted(self._result_sizes.items())}
        return {
            "kind": "offline_simulation",
            "requests_total": sum(self._requests.values()),
            "users_total": len(all_users),
            "per_state": per_state,
            "routes": {key: count for key, count in sorted(self._routes.items())},
            "fallback_reasons": {
                key: count for key, count in sorted(self._fallback_reasons.items())
            },
            "fallback_reasons_by_state": {
                state: dict(sorted(counts.items()))
                for state, counts in sorted(self._reasons_by_state.items())
                if counts
            },
            "popular": popular,
            "result_size_distribution": sizes,
        }


class RecommendationRouter(BaseRecommendationStrategy):
    """Route one request through user state, personalization, and fallback."""

    strategy_name = "recommendation_router"

    def __init__(
        self,
        personalized: BaseRecommendationStrategy,
        fallback: PopularFallbackStrategy,
        *,
        config: RouterConfig | None = None,
        user_state_classifier: UserStateClassifier | None = None,
        stats: RouteStatisticsRecorder | None = None,
    ) -> None:
        if not isinstance(personalized, BaseRecommendationStrategy):
            raise RouterConfigError(
                "personalized must be a BaseRecommendationStrategy, got "
                f"{type(personalized).__name__}"
            )
        if not isinstance(fallback, PopularFallbackStrategy):
            raise RouterConfigError(
                "fallback must be a PopularFallbackStrategy, got "
                f"{type(fallback).__name__}"
            )
        if config is not None and not isinstance(config, RouterConfig):
            raise RouterConfigError(
                f"config must be a RouterConfig, got {type(config).__name__}"
            )
        if stats is not None and not isinstance(stats, RouteStatisticsRecorder):
            raise RouterConfigError(
                f"stats must be a RouteStatisticsRecorder, got {type(stats).__name__}"
            )
        if fallback.upstream is not personalized:
            raise RouterConfigError(
                "fallback.upstream must be the same personalized strategy "
                "instance given to the router; the personalized_with_fallback "
                "route delegates execution to the fallback strategy"
            )
        classifier = user_state_classifier or UserStateClassifier()
        if not isinstance(classifier, UserStateClassifier):
            raise RouterConfigError(
                "user_state_classifier must be a UserStateClassifier, got "
                f"{type(classifier).__name__}"
            )
        if classifier.config != fallback.user_state_classifier.config:
            raise RouterConfigError(
                "router and fallback state classifier thresholds must match; "
                f"router={classifier.config.to_dict()}, "
                f"fallback={fallback.user_state_classifier.config.to_dict()}"
            )

        self.personalized = personalized
        self.fallback = fallback
        self.config = config or RouterConfig()
        self.user_state_classifier = classifier
        self.stats = stats

    # ------------------------------------------------------------------ #
    # State and route selection
    # ------------------------------------------------------------------ #
    def resolve_state(self, context: RecommendationContext) -> UserState:
        """Return the request-time user state.

        An explicit ``context.user_activity_level`` wins; otherwise the two
        Train-only counts are classified locally. No data file is read.
        """
        if context.user_activity_level is not None:
            try:
                return UserState(context.user_activity_level)
            except ValueError as exc:
                allowed = ", ".join(state.value for state in UserState)
                raise RouterError(
                    f"Unknown user_activity_level "
                    f"{context.user_activity_level!r}; expected one of {allowed}"
                ) from exc
        return self.user_state_classifier.classify(
            context.user_history_count,
            context.user_positive_history_count,
        )

    def route_for(self, context: RecommendationContext) -> Route:
        """Return the route selected for one context without executing it."""
        return self._route_for_state(self.resolve_state(context), context)

    @staticmethod
    def _route_for_state(
        state: UserState,
        context: RecommendationContext,
    ) -> Route:
        if state is UserState.COLD_START:
            return Route.DIRECT_FALLBACK
        if state is UserState.LOW_ACTIVITY:
            if context.user_positive_history_count < 1:
                return Route.DIRECT_FALLBACK
            return Route.PERSONALIZED_WITH_FALLBACK
        return Route.PERSONALIZED

    def _check_request_top_k(self, context: RecommendationContext) -> None:
        max_top_k = self.config.max_request_top_k
        if max_top_k is not None and context.request_top_k > max_top_k:
            raise RouterError(
                f"request_top_k {context.request_top_k} exceeds router "
                f"max_request_top_k {max_top_k}"
            )

    # ------------------------------------------------------------------ #
    # Public strategy contract
    # ------------------------------------------------------------------ #
    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        started = perf_counter()
        self._check_request_top_k(context)

        prefix: list[StageTrace] = []
        current_stage = "router_execution"
        try:
            state = self.resolve_state(context)
            prefix.append(
                StageTrace(
                    stage_name="user_state_classification",
                    status=TraceStatus.SUCCESS,
                    started_at=_now(),
                    metadata={
                        "user_state": state.value,
                        "user_history_count": context.user_history_count,
                        "user_positive_history_count": (
                            context.user_positive_history_count
                        ),
                        "source": (
                            "context"
                            if context.user_activity_level is not None
                            else "classifier"
                        ),
                    },
                )
            )
            route = self._route_for_state(state, context)
            prefix.append(
                StageTrace(
                    stage_name="strategy_selection",
                    status=TraceStatus.SUCCESS,
                    started_at=_now(),
                    metadata={
                        "route": route.value,
                        "reason": _ROUTE_REASONS[route],
                        "executing_strategy": (
                            self.fallback.strategy_name
                            if route is not Route.PERSONALIZED
                            else self.personalized.strategy_name
                        ),
                    },
                )
            )

            if route is Route.DIRECT_FALLBACK:
                prefix.append(
                    StageTrace(
                        stage_name="personalized_recall",
                        status=TraceStatus.SKIPPED,
                        started_at=_now(),
                        metadata={
                            "reason": "not_required_for_direct_fallback_route",
                            "route": route.value,
                        },
                    )
                )
                current_stage = "fallback_execution"
                result = self.fallback.recommend(context)
                suffix = self._fallback_suffix(route, result, started)
            elif route is Route.PERSONALIZED_WITH_FALLBACK:
                current_stage = "fallback_execution"
                result = self.fallback.recommend(context)
                suffix = self._personalized_with_fallback_suffix(route, result, started)
            else:
                current_stage = "personalized_recall"
                result = self.personalized.recommend(context)
                suffix = self._personalized_suffix(route, result, started)

            final = replace(
                result,
                execution_trace=(*prefix, *result.execution_trace, *suffix),
                request_top_k=context.request_top_k,
                experiment_id=context.experiment_id,
            )
            if self.stats is not None:
                self.stats.record(state, context, final, route=route)
            return final
        except BaseException as exc:
            if prefix:
                failed = StageTrace(
                    stage_name=current_stage,
                    status=TraceStatus.FAILED,
                    started_at=_now(),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                # Preserve type and traceback for callers while keeping the
                # orchestration trail inspectable on the exception object.
                exc.router_traces = (*prefix, failed)  # type: ignore[attr-defined]
            raise

    # ------------------------------------------------------------------ #
    # Suffix trace builders (facts echoed from actual results only)
    # ------------------------------------------------------------------ #
    def _fallback_decision_trace(
        self,
        result: RecommendationResult,
        started: float,
    ) -> StageTrace:
        items = result.recommended_items
        if result.fallback_used:
            status = TraceStatus.SUCCESS if items else TraceStatus.DEGRADED
            decision = "fallback_executed"
        else:
            status = TraceStatus.SKIPPED
            # Echo the actual decision recorded by the delegated strategy
            # (personalized preserved, or fallback disabled by config).
            decision = "personalized_preserved"
            for trace in reversed(result.execution_trace):
                if trace.stage_name == "popular_fallback" and trace.metadata.get(
                    "decision"
                ):
                    decision = trace.metadata["decision"]
                    break
        return StageTrace(
            stage_name="fallback_decision",
            status=status,
            started_at=_now(),
            metadata={
                "fallback_used": result.fallback_used,
                "fallback_reason": result.fallback_reason,
                "decision": decision,
                "returned": len(items),
            },
        )

    def _final_result_trace(
        self,
        route: Route,
        result: RecommendationResult,
        started: float,
    ) -> StageTrace:
        items = result.recommended_items
        return StageTrace(
            stage_name="final_result",
            status=TraceStatus.SUCCESS if items else TraceStatus.DEGRADED,
            started_at=_now(),
            duration_ms=round((perf_counter() - started) * 1000, 4),
            input_count=len(items),
            output_count=len(items),
            metadata={
                "route": route.value,
                "producing_strategy": result.strategy_name,
                "fallback_used": result.fallback_used,
                "fallback_reason": result.fallback_reason,
                "recall_sources": [source.value for source in result.recall_sources],
            },
        )

    def _fallback_suffix(
        self,
        route: Route,
        result: RecommendationResult,
        started: float,
    ) -> tuple[StageTrace, ...]:
        """Suffix for the direct fallback route (recall was never required)."""
        return (
            self._fallback_decision_trace(result, started),
            self._final_result_trace(route, result, started),
        )

    def _personalized_with_fallback_suffix(
        self,
        route: Route,
        result: RecommendationResult,
        started: float,
    ) -> tuple[StageTrace, ...]:
        """Suffix for low-activity users with positive history.

        The personalized recall ran inside the fallback strategy; the trace
        below summarizes the actual outcome carried by the result.
        """
        items = result.recommended_items
        if not result.fallback_used:
            recall_trace = StageTrace(
                stage_name="personalized_recall",
                status=TraceStatus.SUCCESS,
                started_at=_now(),
                metadata={
                    "item_count": len(items),
                    "executed_by": result.strategy_name,
                },
            )
        elif result.fallback_reason == "empty_recall":
            recall_trace = StageTrace(
                stage_name="personalized_recall",
                status=TraceStatus.DEGRADED,
                started_at=_now(),
                metadata={"item_count": 0, "outcome": "empty_recall"},
            )
        elif result.fallback_reason == "recall_failure":
            error_type, error_message = self._recall_failure_error(result)
            recall_trace = StageTrace(
                stage_name="personalized_recall",
                status=TraceStatus.FAILED,
                started_at=_now(),
                error_type=error_type,
                error_message=error_message,
            )
        else:  # pragma: no cover - guarded by wiring and state agreement
            raise RouterError(
                f"Inconsistent fallback reason {result.fallback_reason!r} on "
                f"route {route.value}"
            )
        return (
            recall_trace,
            self._fallback_decision_trace(result, started),
            self._final_result_trace(route, result, started),
        )

    def _personalized_suffix(
        self,
        route: Route,
        result: RecommendationResult,
        started: float,
    ) -> tuple[StageTrace, ...]:
        """Suffix for normal-activity users (fallback intentionally unused)."""
        items = result.recommended_items
        recall_trace = StageTrace(
            stage_name="personalized_recall",
            status=TraceStatus.SUCCESS,
            started_at=_now(),
            metadata={
                "item_count": len(items),
                "executed_by": result.strategy_name,
                "outcome": "ok" if items else "empty_preserved",
            },
        )
        decision_trace = StageTrace(
            stage_name="fallback_decision",
            status=TraceStatus.SKIPPED,
            started_at=_now(),
            metadata={
                "fallback_used": result.fallback_used,
                "decision": "not_applicable",
                "reason": _ROUTE_REASONS[Route.PERSONALIZED],
            },
        )
        return (
            recall_trace,
            decision_trace,
            self._final_result_trace(route, result, started),
        )

    @staticmethod
    def _recall_failure_error(
        result: RecommendationResult,
    ) -> tuple[str, str | None]:
        """Echo the original recall error recorded by the fallback trace."""
        for trace in reversed(result.execution_trace):
            if trace.metadata.get("fallback_reason") == "recall_failure":
                return (
                    trace.error_type or "RecallFailure",
                    trace.error_message,
                )
        return "RecallFailure", None
