"""Offline router evaluation pipeline over global rolling windows (Batch 6.2.4).

The pipeline turns one request-time history snapshot (a ``GlobalWindow`` from
``src.ranking.dataset``) into three comparable recommendation schemes and
evaluates them against real Validation positives:

- ``popular_baseline``      : Batch 3 Train-snapshot popularity, unchanged.
- ``personalized_fusion``   : Batch 4 RRF fusion over the four recall sources,
  rebuilt on the window history (no trained ranker: the Batch 5 LR/LightGBM
  models use labels from window futures, which would leak against earlier
  request times).
- ``router``                : Batch 6.2.3 ``RecommendationRouter`` with the
  window fusion strategy personalized path and the Train-only popular
  fallback.

Data boundary (enforced structurally, not by convention): user states and all
recommenders are computed from ``window.history`` / ``window.history_dataset``
only; Validation frames are consumed exclusively as evaluation labels by the
caller; Test artifacts are never part of :data:`PIPELINE_ARTIFACTS`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import pandas as pd

from src.evaluation.metrics import dedupe_recommended, user_metrics
from src.recall.als import ALSConfig, ALSRecommender
from src.recall.base import BaseRecommender
from src.recall.data import RecallDataset
from src.recall.fusion import DEFAULT_MODEL_VERSIONS, fuse_rrf_arrays
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.popular import PopularConfig, PopularRecommender
from src.recall.user_cf import UserCFConfig, UserCFRecommender
from src.strategy.base import BaseRecommendationStrategy
from src.strategy.context import RecommendationContext
from src.strategy.fallback import FallbackConfig, PopularFallbackStrategy
from src.strategy.result import (
    RecallContribution,
    RecommendationItem,
    RecommendationResult,
)
from src.strategy.router import (
    RecommendationRouter,
    RouteStatisticsRecorder,
)
from src.strategy.sources import RecallSource
from src.strategy.trace import StageTrace, TraceStatus
from src.strategy.user_state import UserState, UserStateClassifier, UserStateConfig

PIPELINE_ARTIFACTS: tuple[str, ...] = (
    "train.parquet",
    "validation.parquet",
    "user_id_mapping.json",
    "movie_id_mapping.json",
    "train_interaction_matrix.npz",
    "train_positive_matrix.npz",
    "user_history.parquet",
    "movies.parquet",
    "split_metadata.json",
)
"""Split artifacts the pipeline is allowed to touch. Test artifacts (for
example ``test.parquet``) are deliberately absent; the script must never
reference them."""

FUSION_SOURCES: tuple[str, ...] = ("popular", "item_cf", "user_cf", "als")

SCHEME_POPULAR = "popular_baseline"
SCHEME_FUSION = "personalized_fusion"
SCHEME_ROUTER = "router"


class PipelineError(ValueError):
    """Raised when the offline router evaluation setup is invalid."""


@dataclass(frozen=True)
class RequestState:
    """One user's request-time Train-only history facts and state."""

    user_id: int
    history_count: int
    positive_count: int
    state: UserState


@dataclass(frozen=True)
class Scheme:
    """One comparable recommendation scheme for offline evaluation."""

    name: str
    kind: str
    model_versions: dict[str, str]
    recommend: Callable[[int, int, int, int], list[int]]
    strategy: BaseRecommendationStrategy | None = None


@dataclass
class WindowEvaluation:
    """Metrics and accounting for one window across all schemes."""

    window_id: str
    universe_size: int
    k_list: tuple[int, ...]
    rows: list[dict[str, Any]]
    accounting: dict[str, dict[str, Any]]
    users_by_state: dict[str, dict[str, set[int]]]
    distinct_items: dict[str, dict[int, set[int]]]
    route_summary: dict[str, Any] | None = None
    runtime_ms: float = 0.0


# --------------------------------------------------------------------------- #
# Request-time state identification (Train-only)
# --------------------------------------------------------------------------- #


def compute_request_states(
    history: pd.DataFrame,
    positive_threshold: int,
    classifier: UserStateClassifier,
    user_ids: Iterable[int] | None = None,
) -> dict[int, RequestState]:
    """Classify users from their pre-cutoff Train history only.

    ``history`` must contain only interactions strictly before the request
    time (the ``GlobalWindow.history`` frame). Validation/Test frames are not
    accepted inputs, so labels can never influence the states. ``user_ids``
    additionally forces zero-history users into the output as COLD_START
    states; evaluation universes always pass the eligible users so no user is
    silently missing a request-time state.
    """
    required = {"user_id", "rating"}
    missing = required - set(history.columns)
    if missing:
        raise PipelineError(f"History frame missing columns: {sorted(missing)}")
    counts = history.groupby("user_id", sort=False).size()
    positives = history.loc[history["rating"] >= positive_threshold]
    positive_counts = positives.groupby("user_id", sort=False).size()
    universe = set(counts.index) | set(positive_counts.index)
    if user_ids is not None:
        universe |= {int(user_id) for user_id in user_ids}
    states: dict[int, RequestState] = {}
    for raw_user_id in sorted(universe):
        user_id = int(raw_user_id)
        history_count = int(counts.get(user_id, 0))
        positive_count = int(positive_counts.get(user_id, 0))
        states[user_id] = RequestState(
            user_id=user_id,
            history_count=history_count,
            positive_count=positive_count,
            state=classifier.classify(history_count, positive_count),
        )
    return states


# --------------------------------------------------------------------------- #
# Scheme construction (per request-time window)
# --------------------------------------------------------------------------- #


def _ids_from(recommendations: Iterable[Any]) -> list[int]:
    return [int(item.movie_id) for item in recommendations]


class WindowFusionStrategy(BaseRecommendationStrategy):
    """Batch 4 RRF fusion rebuilt on one window's Train-only snapshot.

    The strategy serves one request at a time through the unified
    ``RecommendationResult`` contract so it can be wired into the router as
    the personalized path. Unknown or history-less users return an empty
    (traced) result, mirroring the recall layer's short-circuit semantics.
    """

    strategy_name = "window_fusion"

    def __init__(
        self,
        dataset: RecallDataset,
        sources: Mapping[str, BaseRecommender],
        *,
        rrf_constant: float,
        per_source_candidates: int,
    ) -> None:
        unknown = sorted(set(sources) - set(FUSION_SOURCES))
        if unknown or not sources:
            raise PipelineError(
                "Fusion sources invalid; must be a non-empty subset of "
                f"{list(FUSION_SOURCES)}, got unknown={unknown}"
            )
        invalid_types = [
            name
            for name, recommender in sources.items()
            if not isinstance(recommender, BaseRecommender)
        ]
        if invalid_types:
            raise PipelineError(
                f"Fusion sources must be BaseRecommender instances: {invalid_types}"
            )
        if per_source_candidates < 1:
            raise PipelineError("per_source_candidates must be positive")
        if rrf_constant < 0:
            raise PipelineError("rrf_constant must be non-negative")
        self.dataset = dataset
        self.sources = dict(sources)
        self.rrf_constant = float(rrf_constant)
        self.per_source_candidates = int(per_source_candidates)
        self.model_versions = {
            name: f"window-{DEFAULT_MODEL_VERSIONS.get(name, name)}"
            for name in self.sources
        }
        # Per-user source cache: the evaluation flow calls the same user
        # through both the direct fusion scheme and the router's personalized
        # path; the cache guarantees each user's source recommendations are
        # computed exactly once per window. Deterministic and user-scoped.
        self._source_cache: dict[int, dict[str, tuple[list[int], list[float]]]] = {}

    def _collect_sources(
        self, user_id: int
    ) -> dict[str, tuple[list[int], list[float]]]:
        cached = self._source_cache.get(user_id)
        if cached is not None:
            return cached
        per_source: dict[str, tuple[list[int], list[float]]] = {}
        for name, recommender in self.sources.items():
            outcome = recommender.recommend_with_details(
                user_id,
                top_k=self.per_source_candidates,
                exclude_seen=True,
            )
            recommendations = outcome.recommendations
            if recommendations:
                per_source[name] = (
                    _ids_from(recommendations),
                    [float(item.score) for item in recommendations],
                )
        self._source_cache[user_id] = per_source
        return per_source

    def recommend(self, context: RecommendationContext) -> RecommendationResult:
        user_id = context.user_id
        per_source = self._collect_sources(user_id)
        total_candidates = sum(len(ids) for ids, _scores in per_source.values())

        ranked, metadata, deduplicated, _ = fuse_rrf_arrays(
            self.dataset,
            per_source,
            user_id,
            context.request_top_k,
            rrf_constant=self.rrf_constant,
        )
        items: list[RecommendationItem] = []
        sources_used: set[RecallSource] = set()
        for rank, (movie_id, _score) in enumerate(ranked, start=1):
            info = metadata.get(int(self.dataset.movie_index(int(movie_id))), {})
            contributions = tuple(
                RecallContribution(
                    source=RecallSource(source_name),
                    rank=info.get("source_ranks", {}).get(source_name),
                    score=info.get("source_scores", {}).get(source_name),
                )
                for source_name in sorted(info.get("recall_sources", []))
            )
            sources_used.update(contribution.source for contribution in contributions)
            items.append(
                RecommendationItem(
                    movie_id=int(movie_id),
                    final_rank=rank,
                    recall_contributions=contributions,
                )
            )
        model_versions = dict(self.model_versions)
        trace = StageTrace(
            stage_name=self.strategy_name,
            status=TraceStatus.SUCCESS if items else TraceStatus.DEGRADED,
            input_count=total_candidates,
            output_count=len(items),
            metadata={
                "model": "rrf_fusion",
                "rrf_c": self.rrf_constant,
                "deduplicated": deduplicated,
                "request_top_k": context.request_top_k,
            },
        )
        return RecommendationResult(
            user_id=user_id,
            recommended_items=tuple(items),
            strategy_name=self.strategy_name,
            recall_sources=tuple(sorted(sources_used)),
            model_versions=model_versions,
            execution_trace=(trace,),
            experiment_id=context.experiment_id,
            request_top_k=context.request_top_k,
        )


def _build_source_recommenders(
    dataset: RecallDataset,
    base_config: Mapping[str, Any],
    sources: Sequence[str],
) -> dict[str, BaseRecommender]:
    """Build Batch 3/4 recall sources on one window dataset."""
    rec_cfg = base_config["recommendation"]
    default_top_k = int(rec_cfg["default_top_k"])
    max_top_k = int(rec_cfg["max_top_k"])
    recommenders: dict[str, BaseRecommender] = {}
    for name in sources:
        if name not in FUSION_SOURCES:
            raise PipelineError(
                f"Unknown recall source {name!r}; expected one of {FUSION_SOURCES}"
            )
        if name == "popular":
            recommenders[name] = PopularRecommender(
                dataset,
                config=PopularConfig(
                    min_positive_users=int(rec_cfg["popular"]["min_positive_users"]),
                ),
                default_top_k=default_top_k,
                max_top_k=max_top_k,
            )
        elif name == "item_cf":
            recommenders[name] = ItemCFRecommender(
                dataset,
                config=ItemCFConfig(
                    top_neighbors=int(rec_cfg["item_cf"]["top_neighbors"]),
                    min_cooccurrence=int(rec_cfg["item_cf"]["min_cooccurrence"]),
                    similarity_threshold=float(
                        rec_cfg["item_cf"]["similarity_threshold"]
                    ),
                ),
                default_top_k=default_top_k,
                max_top_k=max_top_k,
            )
        elif name == "user_cf":
            recommenders[name] = UserCFRecommender(
                dataset,
                config=UserCFConfig(
                    top_neighbors=int(rec_cfg["user_cf"]["top_neighbors"]),
                    similarity_threshold=float(
                        rec_cfg["user_cf"]["similarity_threshold"]
                    ),
                ),
                default_top_k=default_top_k,
                max_top_k=max_top_k,
            )
        else:
            als_cfg = rec_cfg["als"]
            als = ALSRecommender(
                dataset,
                config=ALSConfig(
                    factors=int(als_cfg["factors"]),
                    regularization=float(als_cfg["regularization"]),
                    iterations=int(als_cfg["iterations"]),
                    alpha=float(als_cfg["alpha"]),
                    random_state=int(als_cfg["random_state"]),
                    num_threads=int(als_cfg.get("num_threads", 1)),
                    model_version=str(als_cfg["model_version"]),
                ),
                default_top_k=default_top_k,
                max_top_k=max_top_k,
            )
            als.fit()
            recommenders[name] = als
    return recommenders


def build_window_schemes(
    window_dataset: RecallDataset,
    base_config: Mapping[str, Any],
    strategy_config: Mapping[str, Any],
    *,
    sources: Sequence[str] = FUSION_SOURCES,
    stats: RouteStatisticsRecorder | None = None,
) -> dict[str, Scheme]:
    """Build the three comparable schemes for one request-time snapshot.

    ``strategy_config`` is the loaded ``configs/strategy.yaml`` mapping; the
    fallback ``top_k`` and the user-state thresholds come from it unchanged.
    """
    rec_cfg = base_config["recommendation"]
    rrf_constant = float(rec_cfg["fusion"]["rrf"]["c"])
    per_source_candidates = int(rec_cfg["fusion"]["per_source_candidates"])
    if stats is None:
        stats = RouteStatisticsRecorder(
            catalog_size=int(window_dataset.supported_item_count)
        )

    popular = PopularRecommender(
        window_dataset,
        config=PopularConfig(
            min_positive_users=int(rec_cfg["popular"]["min_positive_users"]),
        ),
        default_top_k=int(rec_cfg["default_top_k"]),
        max_top_k=int(rec_cfg["max_top_k"]),
    )

    def popular_recommend(
        user_id: int,
        top_k: int,
        history_count: int,
        _positive_count: int,
    ) -> list[int]:
        if history_count == 0:
            # The BaseRecommender no-history short-circuit is a serving-layer
            # behavior; a popular baseline can and must still serve cold users
            # through the same user-independent top_items API the fallback
            # uses, so the comparison isolates routing rather than serving.
            return [int(movie_id) for movie_id, _score in popular.top_items(top_k)]
        return _ids_from(popular.recommend(user_id, top_k=top_k, exclude_seen=True))

    schemes: dict[str, Scheme] = {
        SCHEME_POPULAR: Scheme(
            name=SCHEME_POPULAR,
            kind="popular_baseline",
            model_versions={"popular": "window-train-positive-users"},
            recommend=popular_recommend,
        )
    }

    if SCHEME_FUSION not in schemes:
        source_recommenders = _build_source_recommenders(
            window_dataset, base_config, sources
        )
        fusion = WindowFusionStrategy(
            window_dataset,
            source_recommenders,
            rrf_constant=rrf_constant,
            per_source_candidates=per_source_candidates,
        )
        fusion_recommend = _strategy_recommend_fn(fusion)
        schemes[SCHEME_FUSION] = Scheme(
            name=SCHEME_FUSION,
            kind="personalized_fusion",
            model_versions=dict(fusion.model_versions),
            recommend=fusion_recommend,
            strategy=fusion,
        )

        fallback_config = FallbackConfig.from_config(strategy_config)
        router_classifier = UserStateClassifier(
            UserStateConfig.from_config(strategy_config)
        )
        router = RecommendationRouter(
            fusion,
            PopularFallbackStrategy(
                popular,
                config=fallback_config,
                upstream=fusion,
                user_state_classifier=router_classifier,
            ),
            user_state_classifier=router_classifier,
            stats=stats,
        )
        schemes[SCHEME_ROUTER] = Scheme(
            name=SCHEME_ROUTER,
            kind="router",
            model_versions={
                **fusion.model_versions,
                "popular_fallback": "window-train-positive-users",
            },
            recommend=_strategy_recommend_fn(router),
            strategy=router,
        )
    return schemes


def _strategy_recommend_fn(
    strategy: BaseRecommendationStrategy,
) -> Callable[[int, int, int, int], list[int]]:
    def _recommend(
        user_id: int,
        top_k: int,
        history_count: int,
        positive_count: int,
    ) -> list[int]:
        context = RecommendationContext(
            user_id=user_id,
            user_history_count=history_count,
            user_positive_history_count=positive_count,
            candidate_count=0,
            request_top_k=top_k,
            available_recall_sources=tuple(RecallSource),
        )
        result = strategy.recommend(context)
        return _ids_from(result.recommended_items)

    return _recommend


# --------------------------------------------------------------------------- #
# Window evaluation and aggregation
# --------------------------------------------------------------------------- #


def _empty_metric_block() -> dict[str, Any]:
    return {"evaluated_users": 0, "empty_result_users": 0, "items_returned": 0}


def evaluate_window(
    *,
    window_id: str,
    window_dataset: RecallDataset,
    schemes: Mapping[str, Scheme],
    states: Mapping[int, RequestState],
    relevant: Mapping[int, set[int]],
    users: Sequence[int],
    k_list: Sequence[int],
    request_top_k: int,
) -> WindowEvaluation:
    """Evaluate all schemes for one window against Validation label sets.

    Every eligible user is evaluated for every scheme: empty recommendation
    lists stay in the sample with zero metrics and are counted explicitly.
    """
    if not k_list or any(k < 1 for k in k_list):
        raise PipelineError("k_list must contain positive integers")
    if request_top_k < max(k_list):
        raise PipelineError(
            f"request_top_k={request_top_k} must cover max(k_list)={max(k_list)}"
        )
    unknown = [user for user in users if int(user) not in relevant]
    if unknown:
        raise PipelineError(f"Users without Validation relevant sets: {unknown[:10]}")
    missing_states = [user for user in users if int(user) not in states]
    if missing_states:
        raise PipelineError(f"Users without request-time states: {missing_states[:10]}")

    started = perf_counter()
    max_k = max(k_list)
    universe = int(window_dataset.supported_item_count)
    rows: list[dict[str, Any]] = []
    accounting: dict[str, dict[str, Any]] = {}
    users_by_state: dict[str, dict[str, set[int]]] = {}
    distinct_items: dict[str, dict[int, set[int]]] = {}

    for scheme_name, scheme in schemes.items():
        scheme_rows: list[dict[str, Any]] = []
        scheme_users_by_state: dict[str, set[int]] = defaultdict(set)
        scheme_distinct: dict[int, set[int]] = {k: set() for k in k_list}
        empty_results = 0
        items_returned = 0
        evaluated_user_ids: set[int] = set()

        for raw_user_id in users:
            user_id = int(raw_user_id)
            state_info = states[user_id]
            recommended = dedupe_recommended(
                scheme.recommend(
                    user_id,
                    request_top_k,
                    state_info.history_count,
                    state_info.positive_count,
                )
            )[:max_k]
            if not recommended:
                empty_results += 1
            items_returned += len(recommended)
            evaluated_user_ids.add(user_id)
            scheme_users_by_state[state_info.state.value].add(user_id)
            relevant_set = relevant[user_id]
            for k in k_list:
                metrics = user_metrics(user_id, recommended, relevant_set, k)
                scheme_distinct[k].update(set(recommended[:k]))
                scheme_rows.append(
                    {
                        "window_id": window_id,
                        "scheme": scheme_name,
                        "user_id": user_id,
                        "state": state_info.state.value,
                        "history_count": state_info.history_count,
                        "positive_count": state_info.positive_count,
                        "k": k,
                        "n_relevant": len(relevant_set),
                        "n_recommended": metrics.n_recommended,
                        "hits": metrics.hits,
                        "recall": metrics.recall,
                        "precision": metrics.precision,
                        "ndcg": metrics.ndcg,
                        "hit_rate": metrics.hit_rate,
                    }
                )
        rows.extend(scheme_rows)
        distinct_items[scheme_name] = scheme_distinct
        users_by_state.setdefault(scheme_name, {}).update(
            {state: set(values) for state, values in scheme_users_by_state.items()}
        )
        accounting[scheme_name] = {
            "requests": len(users),
            "users": len(evaluated_user_ids),
            "empty_results": empty_results,
            "empty_result_rate": (empty_results / len(users) if users else None),
            "items_returned": items_returned,
            "mean_list_length": (items_returned / len(users) if users else None),
            "distinct_items_at_k": {str(k): len(scheme_distinct[k]) for k in k_list},
            "coverage_at_k": {
                str(k): (len(scheme_distinct[k]) / universe if universe else None)
                for k in k_list
            },
            "universe_size": universe,
            "universe": "window_train_positive_items",
        }

    route_summary = None
    router_scheme = schemes.get(SCHEME_ROUTER)
    if router_scheme is not None and router_scheme.strategy is not None:
        stats = getattr(router_scheme.strategy, "stats", None)
        if isinstance(stats, RouteStatisticsRecorder):
            route_summary = stats.summary()

    return WindowEvaluation(
        window_id=window_id,
        universe_size=universe,
        k_list=tuple(k_list),
        rows=rows,
        accounting=accounting,
        users_by_state=users_by_state,
        distinct_items=distinct_items,
        route_summary=route_summary,
        runtime_ms=round((perf_counter() - started) * 1000, 4),
    )


def _metric_averages(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    metrics: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        for name in ("recall", "precision", "ndcg", "hit_rate"):
            value = row[name]
            if value is not None:
                metrics[name].append(float(value))
    return {
        name: (round(sum(values) / len(values), 6) if values else None)
        for name, values in metrics.items()
    }


def scheme_metrics_frame(
    evaluation: WindowEvaluation,
) -> list[dict[str, Any]]:
    """Per scheme x k metric rows for one window (overall, not per state)."""
    output: list[dict[str, Any]] = []
    for scheme_name in evaluation.accounting:
        for k in evaluation.k_list:
            k_rows = [
                row
                for row in evaluation.rows
                if row["scheme"] == scheme_name and row["k"] == k
            ]
            averages = _metric_averages(k_rows)
            output.append(
                {
                    "window_id": evaluation.window_id,
                    "scheme": scheme_name,
                    "k": k,
                    **averages,
                    "evaluated_users": len(k_rows),
                    "empty_results": evaluation.accounting[scheme_name][
                        "empty_results"
                    ],
                    "empty_result_rate": evaluation.accounting[scheme_name][
                        "empty_result_rate"
                    ],
                    "mean_list_length": evaluation.accounting[scheme_name][
                        "mean_list_length"
                    ],
                    "distinct_items": evaluation.accounting[scheme_name][
                        "distinct_items_at_k"
                    ][str(k)],
                    "coverage": evaluation.accounting[scheme_name]["coverage_at_k"][
                        str(k)
                    ],
                    "universe_size": evaluation.universe_size,
                }
            )
    return output


def scheme_state_metrics_frame(
    evaluation: WindowEvaluation,
) -> list[dict[str, Any]]:
    """Per scheme x state x k metric rows for one window."""
    output: list[dict[str, Any]] = []
    ks = evaluation.k_list
    for scheme_name in evaluation.accounting:
        for state in UserState:
            for k in ks:
                k_rows = [
                    row
                    for row in evaluation.rows
                    if row["scheme"] == scheme_name
                    and row["state"] == state.value
                    and row["k"] == k
                ]
                if not k_rows:
                    continue
                averages = _metric_averages(k_rows)
                users = evaluation.users_by_state[scheme_name].get(state.value, set())
                output.append(
                    {
                        "window_id": evaluation.window_id,
                        "scheme": scheme_name,
                        "state": state.value,
                        "k": k,
                        **averages,
                        "users": len(users),
                        "requests": len(k_rows),
                        "evaluated_users": len(k_rows),
                    }
                )
    return output


def aggregate_evaluations(
    evaluations: Sequence[WindowEvaluation],
    *,
    full_universe_size: int,
) -> dict[str, Any]:
    """Pool per-window rows into global per-scheme and per-state summaries."""
    if not evaluations:
        raise PipelineError("aggregate_evaluations requires at least one window")
    ks = tuple(evaluations[0].k_list)
    schemes = list(evaluations[0].accounting)
    for evaluation in evaluations:
        if tuple(evaluation.k_list) != ks or list(evaluation.accounting) != schemes:
            raise PipelineError(
                "windows must share the same k_list and scheme set for aggregation"
            )

    overall: dict[str, dict[str, Any]] = {}
    for scheme_name in schemes:
        all_rows = [
            row
            for evaluation in evaluations
            for row in evaluation.rows
            if row["scheme"] == scheme_name
        ]
        distinct_pooled: dict[int, set[int]] = {k: set() for k in ks}
        empty = 0
        items = 0
        requests = 0
        users: set[int] = set()
        for evaluation in evaluations:
            account = evaluation.accounting[scheme_name]
            empty += account["empty_results"]
            items += account["items_returned"]
            requests += account["requests"]
            for state_users in evaluation.users_by_state[scheme_name].values():
                users.update(state_users)
            for k in ks:
                distinct_pooled[k].update(evaluation.distinct_items[scheme_name][k])
        overall[scheme_name] = {
            "requests": requests,
            "users": len(users),
            "empty_results": empty,
            "empty_result_rate": (empty / requests if requests else None),
            "items_returned": items,
            "mean_list_length": (items / requests if requests else None),
            "pooled_distinct_items_at_k": {str(k): len(distinct_pooled[k]) for k in ks},
            "pooled_coverage_at_k": {
                str(k): (
                    len(distinct_pooled[k]) / full_universe_size
                    if full_universe_size
                    else None
                )
                for k in ks
            },
            "full_universe_size": full_universe_size,
            "universe": "full_train_positive_items",
        }
        for k in ks:
            k_rows = [row for row in all_rows if row["k"] == k]
            overall[scheme_name][f"metrics_at_{k}"] = _metric_averages(k_rows)

    by_state: dict[str, dict[str, Any]] = {}
    for scheme_name in schemes:
        for state in UserState:
            state_rows = [
                row
                for evaluation in evaluations
                for row in evaluation.rows
                if row["scheme"] == scheme_name and row["state"] == state.value
            ]
            if not state_rows:
                continue
            users_state: set[int] = set()
            for evaluation in evaluations:
                users_state.update(
                    evaluation.users_by_state[scheme_name].get(state.value, set())
                )
            by_state[f"{scheme_name}|{state.value}"] = {
                "users": len(users_state),
                "requests": len(state_rows) // len(ks),
                "metrics_by_k": {
                    str(k): _metric_averages(
                        [row for row in state_rows if row["k"] == k]
                    )
                    for k in ks
                },
            }

    route_totals = _merge_route_summaries(evaluations)
    return {
        "overall": overall,
        "by_scheme_state": by_state,
        "route_summary": route_totals,
    }


def _merge_route_summaries(
    evaluations: Sequence[WindowEvaluation],
) -> dict[str, Any] | None:
    summaries = [
        evaluation.route_summary
        for evaluation in evaluations
        if evaluation.route_summary is not None
    ]
    if not summaries:
        return None
    merged: dict[str, Any] = {
        "kind": "offline_simulation",
        "requests_total": sum(item["requests_total"] for item in summaries),
        "users_total": None,
        "per_state": {},
        "routes": defaultdict(int),
        "fallback_reasons": defaultdict(int),
        "fallback_reasons_by_state": {},
        "result_size_distribution": defaultdict(int),
    }
    for item in summaries:
        for state, values in item["per_state"].items():
            bucket = merged["per_state"].setdefault(
                state,
                {
                    "users": set(),
                    "requests": 0,
                    "personalized_used": 0,
                    "fallback_triggered": 0,
                    "empty_results": 0,
                    "items_returned": 0,
                },
            )
            # Unique users per state across windows cannot be recovered from
            # counts; the caller tracks them via users_total instead.
            bucket["requests"] += values["requests"]
            bucket["personalized_used"] += values["personalized_used"]
            bucket["fallback_triggered"] += values["fallback_triggered"]
            bucket["empty_results"] += values["empty_results"]
            bucket["items_returned"] += values["items_returned"]
        for route, count in item.get("routes", {}).items():
            merged["routes"][route] += count
        for reason, count in item.get("fallback_reasons", {}).items():
            merged["fallback_reasons"][reason] += count
        for state, reasons in item.get("fallback_reasons_by_state", {}).items():
            bucket = merged["fallback_reasons_by_state"].setdefault(state, {})
            for reason, count in reasons.items():
                bucket[reason] = bucket.get(reason, 0) + count
        for size, count in item.get("result_size_distribution", {}).items():
            merged["result_size_distribution"][size] += count
    # users_total is unknown from per-window counts alone; report the sum of
    # per-window users_total as an upper bound and note the limitation.
    merged["users_total"] = sum(item["users_total"] for item in summaries)
    merged["users_total_note"] = (
        "sum of per-window unique users; the same user may appear in several "
        "windows, so this is an upper bound on distinct users"
    )
    for state, bucket in merged["per_state"].items():
        requests = bucket["requests"] or None
        bucket["personalized_usage_rate"] = (
            round(bucket["personalized_used"] / requests, 4) if requests else None
        )
        bucket["fallback_rate"] = (
            round(bucket["fallback_triggered"] / requests, 4) if requests else None
        )
        bucket["empty_result_rate"] = (
            round(bucket["empty_results"] / requests, 4) if requests else None
        )
        bucket.pop("users", None)
    merged["routes"] = dict(sorted(merged["routes"].items()))
    merged["fallback_reasons"] = dict(sorted(merged["fallback_reasons"].items()))
    merged["fallback_reasons_by_state"] = {
        state: dict(sorted(reasons.items()))
        for state, reasons in sorted(merged["fallback_reasons_by_state"].items())
    }
    merged["result_size_distribution"] = dict(
        sorted(merged["result_size_distribution"].items(), key=lambda x: int(x[0]))
    )
    return merged
