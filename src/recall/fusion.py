"""Multi-source recall fusion: weighted score fusion and RRF."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.recall.base import BaseRecommender, Recommendation, RecommendationCore
from src.recall.candidate import rank_candidates
from src.recall.data import RecallDataset

SOURCES = ("popular", "item_cf", "user_cf", "als")

DEFAULT_MODEL_VERSIONS = {
    "popular": "train-positive-users-v1",
    "item_cf": "sparse-cosine-itemcf-v1",
    "user_cf": "sparse-ondemand-usercf-v1",
    "als": "implicit-als",
}


class FusionConfigError(ValueError):
    """Raised when fusion parameters are invalid."""


def validate_fusion_weights(weights: Mapping[str, float]) -> dict[str, float]:
    """Validate that weights cover all sources, are finite, and sum to a positive value."""
    unknown = sorted(set(weights) - set(SOURCES))
    if unknown:
        raise FusionConfigError(f"Unknown fusion sources in weights: {unknown}")
    missing = [source for source in SOURCES if source not in weights]
    if missing:
        raise FusionConfigError(f"Missing fusion weights for sources: {missing}")
    values: dict[str, float] = {}
    for source in SOURCES:
        value = float(weights[source])
        if not np.isfinite(value) or value < 0:
            raise FusionConfigError(
                f"Fusion weight for {source} must be a finite non-negative number"
            )
        values[source] = value
    if sum(values.values()) <= 0:
        raise FusionConfigError("Fusion weights must sum to a positive value")
    return values


def _model_version(recommender: Any, source: str) -> str:
    try:
        stats = recommender.stats()
    except Exception:  # noqa: BLE001 - version metadata must never break fusion
        return DEFAULT_MODEL_VERSIONS[source]
    for key in ("model_version", "model"):
        value = stats.get(key)
        if isinstance(value, str) and value:
            return value
    return stats.get("algorithm", DEFAULT_MODEL_VERSIONS[source])


@dataclass(frozen=True)
class FusionSourceResult:
    """One source's contribution for a single user."""

    source: str
    recommendations: tuple[Recommendation, ...]
    reason: str | None = None

    @property
    def is_empty(self) -> bool:
        return len(self.recommendations) == 0


@dataclass(frozen=True)
class FusionDetails:
    """Diagnostics for one fused recommendation list."""

    source_results: tuple[FusionSourceResult, ...]
    deduplicated_count: int
    model_versions: dict[str, str] = field(default_factory=dict)

    def reason_summary(self) -> str | None:
        empty = [result.source for result in self.source_results if result.is_empty]
        if len(empty) == len(self.source_results):
            return "all_sources_empty"
        if empty:
            return "empty_sources:" + ",".join(empty)
        return None


def _normalized_scores(scores: list[float]) -> list[float]:
    """Min-max normalize one source's raw scores into [0, 1] (degenerate -> 0.5)."""
    if not scores:
        return []
    array = np.asarray(scores, dtype=np.float64)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return [0.0 for _ in scores]
    low = float(finite.min())
    high = float(finite.max())
    if high - low <= 0:
        return [0.5 for _ in scores]
    return [float((value - low) / (high - low)) for value in array]


def _fuse_scores(
    dataset: RecallDataset,
    source_results: tuple[FusionSourceResult, ...],
    user_id: int,
    top_k: int,
    *,
    algorithm: str,
    base_metadata: dict[str, Any],
    score_fn: Any,
) -> RecommendationCore:
    """Shared fusion core: aggregate per-source contributions and rank."""
    fused: dict[int, float] = {}
    source_ranks: dict[int, dict[str, int]] = {}
    source_scores: dict[int, dict[str, float]] = {}
    contributing: dict[int, list[str]] = {}
    total_candidates = 0
    offset = 0

    for result in source_results:
        if result.is_empty:
            continue
        total_candidates += len(result.recommendations)
        for offset, recommendation in enumerate(result.recommendations, start=1):
            index = dataset.movie_index(recommendation.movie_id)
            if index is None:
                continue
            contribution = score_fn(result, offset, recommendation)
            fused[index] = fused.get(index, 0.0) + contribution
            source_ranks.setdefault(index, {})[result.source] = recommendation.rank
            source_scores.setdefault(index, {})[result.source] = float(
                recommendation.score
            )
            contributing.setdefault(index, []).append(result.source)

    if not fused:
        return RecommendationCore(
            (),
            0,
            total_candidates,
            FusionDetails(source_results, 0, {}).reason_summary(),
        )

    candidate_indices = np.asarray(sorted(fused), dtype=np.int64)
    scores = np.asarray([fused[index] for index in candidate_indices], dtype=np.float64)
    recommendations, candidate_count = rank_candidates(
        user_id=user_id,
        scores=scores,
        movie_ids=dataset.movie_ids[candidate_indices],
        top_k=top_k,
        algorithm=algorithm,
        seen_indices=None,
        exclude_seen=False,
        base_metadata=base_metadata,
        metadata_by_index={
            int(position): {
                "recall_sources": sorted(contributing[index]),
                "source_ranks": source_ranks[index],
                "source_scores": source_scores[index],
            }
            for position, index in enumerate(candidate_indices)
        },
    )
    if candidate_count == 0:
        return RecommendationCore((), 0, total_candidates, "no_candidates")
    return RecommendationCore(
        recommendations=recommendations,
        candidate_count=candidate_count,
        neighbor_count=total_candidates,
    )


def fuse_weighted(
    dataset: RecallDataset,
    source_results: tuple[FusionSourceResult, ...],
    user_id: int,
    top_k: int,
    *,
    normalized_weights: Mapping[str, float],
    base_metadata: dict[str, Any] | None = None,
) -> RecommendationCore:
    """Fuse pre-collected source results with normalized weights."""
    metadata = {"model": "weighted_score_fusion", **(base_metadata or {})}
    normalized_cache = {
        result.source: _normalized_scores(
            [item.score for item in result.recommendations]
        )
        for result in source_results
        if not result.is_empty
    }

    def score_fn(
        result: FusionSourceResult,
        offset: int,
        recommendation: Recommendation,
    ) -> float:
        normalized = normalized_cache[result.source][offset - 1]
        return normalized_weights[result.source] * normalized

    return _fuse_scores(
        dataset,
        source_results,
        user_id,
        top_k,
        algorithm="weighted_fusion",
        base_metadata=metadata,
        score_fn=score_fn,
    )


def fuse_rrf(
    dataset: RecallDataset,
    source_results: tuple[FusionSourceResult, ...],
    user_id: int,
    top_k: int,
    *,
    rrf_constant: float,
    base_metadata: dict[str, Any] | None = None,
) -> RecommendationCore:
    """Fuse pre-collected source results with reciprocal rank fusion."""
    metadata = {
        "model": "reciprocal_rank_fusion",
        "rrf_c": rrf_constant,
        **(base_metadata or {}),
    }

    def score_fn(
        result: FusionSourceResult,
        offset: int,
        recommendation: Recommendation,
    ) -> float:
        return 1.0 / (rrf_constant + recommendation.rank)

    return _fuse_scores(
        dataset,
        source_results,
        user_id,
        top_k,
        algorithm="rrf_fusion",
        base_metadata=metadata,
        score_fn=score_fn,
    )


def fuse_weighted_arrays(
    dataset: RecallDataset,
    per_source: Mapping[str, tuple[list[int], list[float]]],
    user_id: int,
    top_k: int,
    *,
    normalized_weights: Mapping[str, float],
) -> tuple[list[tuple[int, float]], dict[int, dict[str, Any]], int, int]:
    """Array-based weighted fusion for batch evaluation.

    ``per_source`` maps each source to (movie_ids, raw_scores) in rank order.
    Returns ranked (movie_id, fused_score) pairs, per-item source metadata,
    the deduplicated candidate count, and the total source candidates.
    """
    fused: dict[int, float] = {}
    source_ranks: dict[int, dict[str, int]] = {}
    source_scores: dict[int, dict[str, float]] = {}
    contributing: dict[int, list[str]] = {}
    total_candidates = 0
    deduplicated = 0

    for source, (movie_ids, scores) in per_source.items():
        if not movie_ids:
            continue
        total_candidates += len(movie_ids)
        normalized = _normalized_scores(list(scores))
        weight = normalized_weights[source]
        for offset, (movie_id, score) in enumerate(
            zip(movie_ids, scores, strict=True), 1
        ):
            index = dataset.movie_index(movie_id)
            if index is None:
                continue
            if index not in fused:
                deduplicated += 1
            fused[index] = fused.get(index, 0.0) + weight * normalized[offset - 1]
            source_ranks.setdefault(index, {})[source] = offset
            source_scores.setdefault(index, {})[source] = float(score)
            contributing.setdefault(index, []).append(source)

    if not fused:
        return [], {}, 0, total_candidates

    candidate_indices = np.asarray(sorted(fused), dtype=np.int64)
    values = np.asarray([fused[index] for index in candidate_indices], dtype=np.float64)
    order = np.lexsort((dataset.movie_ids[candidate_indices], -values))
    ranked: list[tuple[int, float]] = [
        (int(dataset.movie_ids[candidate_indices[position]]), float(values[position]))
        for position in order[:top_k]
    ]
    metadata = {
        int(index): {
            "recall_sources": sorted(contributing[index]),
            "source_ranks": source_ranks[index],
            "source_scores": source_scores[index],
        }
        for index in candidate_indices
    }
    return ranked, metadata, deduplicated, total_candidates


def fuse_rrf_arrays(
    dataset: RecallDataset,
    per_source: Mapping[str, tuple[list[int], list[float]]],
    user_id: int,
    top_k: int,
    *,
    rrf_constant: float,
) -> tuple[list[tuple[int, float]], dict[int, dict[str, Any]], int, int]:
    """Array-based reciprocal rank fusion for batch evaluation."""
    fused: dict[int, float] = {}
    source_ranks: dict[int, dict[str, int]] = {}
    source_scores: dict[int, dict[str, float]] = {}
    contributing: dict[int, list[str]] = {}
    total_candidates = 0
    deduplicated = 0

    for source, (movie_ids, scores) in per_source.items():
        if not movie_ids:
            continue
        total_candidates += len(movie_ids)
        for offset, (movie_id, score) in enumerate(
            zip(movie_ids, scores, strict=True), 1
        ):
            index = dataset.movie_index(movie_id)
            if index is None:
                continue
            if index not in fused:
                deduplicated += 1
            fused[index] = fused.get(index, 0.0) + 1.0 / (rrf_constant + offset)
            source_ranks.setdefault(index, {})[source] = offset
            source_scores.setdefault(index, {})[source] = float(score)
            contributing.setdefault(index, []).append(source)

    if not fused:
        return [], {}, 0, total_candidates

    candidate_indices = np.asarray(sorted(fused), dtype=np.int64)
    values = np.asarray([fused[index] for index in candidate_indices], dtype=np.float64)
    order = np.lexsort((dataset.movie_ids[candidate_indices], -values))
    ranked: list[tuple[int, float]] = [
        (int(dataset.movie_ids[candidate_indices[position]]), float(values[position]))
        for position in order[:top_k]
    ]
    metadata = {
        int(index): {
            "recall_sources": sorted(contributing[index]),
            "source_ranks": source_ranks[index],
            "source_scores": source_scores[index],
        }
        for index in candidate_indices
    }
    return ranked, metadata, deduplicated, total_candidates


class BaseFusionRecommender(BaseRecommender):
    """Shared plumbing for collecting per-source candidates on demand."""

    def __init__(
        self,
        dataset: RecallDataset,
        sources: Mapping[str, BaseRecommender],
        *,
        per_source_candidates: int,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(dataset, default_top_k=default_top_k, max_top_k=max_top_k)
        missing = [source for source in SOURCES if source not in sources]
        unknown = sorted(set(sources) - set(SOURCES))
        if missing or unknown:
            raise FusionConfigError(
                f"Fusion sources invalid; missing={missing}, unknown={unknown}"
            )
        if per_source_candidates < 1:
            raise FusionConfigError("per_source_candidates must be positive")
        self.sources = dict(sources)
        self.per_source_candidates = per_source_candidates
        self._source_versions = {
            source: _model_version(recommender, source)
            for source, recommender in self.sources.items()
        }

    def _collect_sources(self, user_id: int) -> tuple[FusionSourceResult, ...]:
        results: list[FusionSourceResult] = []
        for source, recommender in self.sources.items():
            outcome = recommender.recommend_with_details(
                user_id,
                top_k=self.per_source_candidates,
                exclude_seen=True,
            )
            results.append(
                FusionSourceResult(
                    source=source,
                    recommendations=tuple(outcome.recommendations),
                    reason=outcome.reason,
                )
            )
        return tuple(results)

    def model_versions(self) -> dict[str, str]:
        return dict(self._source_versions)

    def stats(self) -> dict[str, Any]:
        stats = super().stats()
        stats.update(
            {
                "sources": list(self.sources),
                "per_source_candidates": self.per_source_candidates,
                "model_versions": self.model_versions(),
            }
        )
        return stats


class WeightedFusionRecommender(BaseFusionRecommender):
    """Min-max normalized per-source scores combined with configured weights."""

    algorithm = "weighted_fusion"

    def __init__(
        self,
        dataset: RecallDataset,
        sources: Mapping[str, BaseRecommender],
        *,
        weights: Mapping[str, float],
        per_source_candidates: int = 100,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(
            dataset,
            sources,
            per_source_candidates=per_source_candidates,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        self.weights = validate_fusion_weights(weights)
        total = sum(self.weights.values())
        self.normalized_weights = {
            source: value / total for source, value in self.weights.items()
        }

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        core = fuse_weighted(
            self.dataset,
            self._collect_sources(user_id),
            user_id,
            top_k,
            normalized_weights=self.normalized_weights,
        )
        if core.recommendations:
            core = RecommendationCore(
                recommendations=tuple(
                    Recommendation(
                        user_id=item.user_id,
                        movie_id=item.movie_id,
                        score=item.score,
                        rank=item.rank,
                        algorithm=self.algorithm,
                        metadata={
                            **item.metadata,
                            "model_versions": {
                                source: self._source_versions[source]
                                for source in item.metadata.get("recall_sources", [])
                            },
                        },
                    )
                    for item in core.recommendations
                ),
                candidate_count=core.candidate_count,
                neighbor_count=core.neighbor_count,
                reason=core.reason,
            )
        return core

    def stats(self) -> dict[str, Any]:
        stats = super().stats()
        stats.update(
            {
                "model": "weighted_score_fusion",
                "weights": dict(self.weights),
                "normalized_weights": dict(self.normalized_weights),
            }
        )
        return stats


class RRFFusionRecommender(BaseFusionRecommender):
    """Reciprocal Rank Fusion with configurable constant c."""

    algorithm = "rrf_fusion"

    def __init__(
        self,
        dataset: RecallDataset,
        sources: Mapping[str, BaseRecommender],
        *,
        rrf_constant: float = 60.0,
        per_source_candidates: int = 100,
        default_top_k: int = 10,
        max_top_k: int = 100,
    ) -> None:
        super().__init__(
            dataset,
            sources,
            per_source_candidates=per_source_candidates,
            default_top_k=default_top_k,
            max_top_k=max_top_k,
        )
        if not np.isfinite(rrf_constant) or rrf_constant < 0:
            raise FusionConfigError(
                "RRF constant c must be a finite non-negative number"
            )
        self.rrf_constant = float(rrf_constant)

    def _recommend_index(
        self,
        user_index: int,
        user_id: int,
        top_k: int,
        exclude_seen: bool,
    ) -> RecommendationCore:
        core = fuse_rrf(
            self.dataset,
            self._collect_sources(user_id),
            user_id,
            top_k,
            rrf_constant=self.rrf_constant,
        )
        if core.recommendations:
            core = RecommendationCore(
                recommendations=tuple(
                    Recommendation(
                        user_id=item.user_id,
                        movie_id=item.movie_id,
                        score=item.score,
                        rank=item.rank,
                        algorithm=self.algorithm,
                        metadata={
                            **item.metadata,
                            "model_versions": {
                                source: self._source_versions[source]
                                for source in item.metadata.get("recall_sources", [])
                            },
                        },
                    )
                    for item in core.recommendations
                ),
                candidate_count=core.candidate_count,
                neighbor_count=core.neighbor_count,
                reason=core.reason,
            )
        return core

    def stats(self) -> dict[str, Any]:
        stats = super().stats()
        stats.update(
            {
                "model": "reciprocal_rank_fusion",
                "rrf_constant": self.rrf_constant,
            }
        )
        return stats
