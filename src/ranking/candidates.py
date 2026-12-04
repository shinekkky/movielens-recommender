"""Reuse Batch 3/4 recall models to build ranking candidates with source metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.ranking.config import RankingConfig
from src.ranking.feature_schema import CANDIDATE_GENERATION_VERSION
from src.recall.als import ALSConfig, ALSRecommender
from src.recall.base import BaseRecommender
from src.recall.data import RecallDataset
from src.recall.fusion import fuse_rrf_arrays, fuse_weighted_arrays
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.popular import PopularConfig, PopularRecommender
from src.recall.user_cf import UserCFConfig, UserCFRecommender
from src.utils.config import Config

SOURCES = ("popular", "item_cf", "user_cf", "als")


@dataclass(frozen=True)
class CandidateBuildResult:
    candidates: pd.DataFrame
    user_stats: pd.DataFrame
    stats: dict[str, Any] = field(default_factory=dict)


def build_source_recommenders(
    dataset: RecallDataset,
    base_config: Config,
    ranking_config: RankingConfig,
) -> dict[str, BaseRecommender]:
    """Build the four existing recall algorithms on one history snapshot."""
    recommendation = base_config["recommendation"]
    popular_cfg = recommendation["popular"]
    item_cfg = recommendation["item_cf"]
    user_cfg = recommendation["user_cf"]
    als_cfg = recommendation["als"]
    popular = PopularRecommender(
        dataset,
        config=PopularConfig(min_positive_users=int(popular_cfg["min_positive_users"])),
        default_top_k=ranking_config.top_k,
        max_top_k=ranking_config.per_source_candidates,
    )
    item_cf = ItemCFRecommender(
        dataset,
        config=ItemCFConfig(
            top_neighbors=int(item_cfg["top_neighbors"]),
            min_cooccurrence=int(item_cfg["min_cooccurrence"]),
            similarity_threshold=float(item_cfg["similarity_threshold"]),
        ),
        default_top_k=ranking_config.top_k,
        max_top_k=ranking_config.per_source_candidates,
    )
    user_cf = UserCFRecommender(
        dataset,
        config=UserCFConfig(
            top_neighbors=int(user_cfg["top_neighbors"]),
            similarity_threshold=float(user_cfg["similarity_threshold"]),
        ),
        default_top_k=ranking_config.top_k,
        max_top_k=ranking_config.per_source_candidates,
    )
    als = ALSRecommender(
        dataset,
        config=ALSConfig(
            factors=int(als_cfg["factors"]),
            regularization=float(als_cfg["regularization"]),
            iterations=int(als_cfg["iterations"]),
            alpha=float(als_cfg["alpha"]),
            random_state=int(als_cfg["random_state"]),
            num_threads=int(als_cfg["num_threads"]),
            model_version=str(als_cfg["model_version"]),
        ),
        default_top_k=ranking_config.top_k,
        max_top_k=ranking_config.per_source_candidates,
    )
    als.fit()
    return {
        "popular": popular,
        "item_cf": item_cf,
        "user_cf": user_cf,
        "als": als,
    }


def _stat_summary(series: pd.Series) -> dict[str, float]:
    values = series.to_numpy(dtype=float)
    if values.size == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def build_candidates(
    *,
    dataset: RecallDataset,
    source_recommenders: Mapping[str, BaseRecommender],
    user_ids: list[int] | tuple[int, ...],
    ranking_config: RankingConfig,
    base_config: Config,
    labels: Mapping[int, set[int]] | None = None,
    window_id: str = "validation",
) -> CandidateBuildResult:
    """Generate a candidate union with source ranks/scores and fusion features.

    Each source is queried once per user; single-source ranks and raw scores are
    retained. Fusion scores are computed on the exact same candidate lists. The
    function never reads Validation/Test labels; ``labels`` is an explicit
    mapping supplied by the caller (window labels or evaluation labels).
    """
    sources = {source: source_recommenders[source] for source in SOURCES}
    per_source = int(ranking_config.per_source_candidates)
    weights = dict(base_config["recommendation"]["fusion"]["weighted"]["weights"])
    total_weight = sum(float(value) for value in weights.values())
    normalized_weights = {
        source: float(weights[source]) / total_weight for source in SOURCES
    }
    rrf_constant = float(base_config["recommendation"]["fusion"]["rrf"]["c"])

    columns: dict[str, list[Any]] = {
        "user_id": [],
        "movie_id": [],
        "candidate_id": [],
        "window_id": [],
        "candidate_generation_version": [],
        "recall_source_count": [],
        "recall_sources": [],
        "popular_rank": [],
        "item_cf_rank": [],
        "user_cf_rank": [],
        "als_rank": [],
        "popular_score": [],
        "item_cf_score": [],
        "user_cf_score": [],
        "als_score": [],
        "weighted_fusion_score": [],
        "weighted_fusion_rank": [],
        "rrf_fusion_score": [],
        "rrf_fusion_rank": [],
        "label": [],
    }
    user_rows: list[dict[str, Any]] = []
    source_totals = {source: 0 for source in SOURCES}
    users_without_candidates = 0
    users_without_positive = 0
    users_queried = 0

    for raw_user_id in user_ids:
        user_id = int(raw_user_id)
        users_queried += 1
        source_lists: dict[str, list] = {}
        source_count_map: dict[str, int] = {}
        for source, recommender in sources.items():
            outcome = recommender.recommend_with_details(
                user_id,
                top_k=per_source,
                exclude_seen=True,
            )
            source_lists[source] = list(outcome.recommendations)
            source_count_map[source] = len(outcome.recommendations)
            source_totals[source] += len(outcome.recommendations)
        union = sorted(
            {item.movie_id for items in source_lists.values() for item in items}
        )
        if not union:
            users_without_candidates += 1
            user_rows.append(
                {
                    "user_id": user_id,
                    "candidate_count": 0,
                    "source_count": 0,
                    "positive_candidate_count": 0,
                    "negative_candidate_count": 0,
                    "window_id": window_id,
                }
            )
            continue

        rank_maps: dict[str, dict[int, int]] = {}
        score_maps: dict[str, dict[int, float]] = {}
        for source, items in source_lists.items():
            rank_maps[source] = {item.movie_id: item.rank for item in items}
            score_maps[source] = {item.movie_id: float(item.score) for item in items}
        weighted_ranked, _weighted_meta, _weighted_dedup, _weighted_total = (
            fuse_weighted_arrays(
                dataset,
                {
                    source: (
                        [item.movie_id for item in source_lists[source]],
                        [float(item.score) for item in source_lists[source]],
                    )
                    for source in SOURCES
                },
                user_id,
                len(union),
                normalized_weights=normalized_weights,
            )
        )
        rrf_ranked, _rrf_meta, _rrf_dedup, _rrf_total = fuse_rrf_arrays(
            dataset,
            {
                source: (
                    [item.movie_id for item in source_lists[source]],
                    [float(item.score) for item in source_lists[source]],
                )
                for source in SOURCES
            },
            user_id,
            len(union),
            rrf_constant=rrf_constant,
        )
        weighted_scores = {movie_id: score for movie_id, score in weighted_ranked}
        weighted_ranks = {
            movie_id: rank for rank, (movie_id, _score) in enumerate(weighted_ranked, 1)
        }
        rrf_scores = {movie_id: score for movie_id, score in rrf_ranked}
        rrf_ranks = {
            movie_id: rank for rank, (movie_id, _score) in enumerate(rrf_ranked, 1)
        }
        label_set = labels.get(user_id, set()) if labels is not None else None
        positive_count = 0
        source_count_values: list[int] = []
        for movie_id in union:
            present_sources = [
                source for source in SOURCES if movie_id in rank_maps[source]
            ]
            source_count = len(present_sources)
            source_count_values.append(source_count)
            label = 1 if label_set is not None and movie_id in label_set else 0
            positive_count += label
            columns["user_id"].append(user_id)
            columns["movie_id"].append(movie_id)
            columns["candidate_id"].append(f"{user_id}:{movie_id}")
            columns["window_id"].append(window_id)
            columns["candidate_generation_version"].append(CANDIDATE_GENERATION_VERSION)
            columns["recall_source_count"].append(source_count)
            columns["recall_sources"].append("|".join(present_sources))
            for source in SOURCES:
                columns[f"{source}_rank"].append(
                    rank_maps[source].get(movie_id, np.nan)
                )
                columns[f"{source}_score"].append(
                    score_maps[source].get(movie_id, np.nan)
                )
            columns["weighted_fusion_score"].append(
                weighted_scores.get(movie_id, np.nan)
            )
            columns["weighted_fusion_rank"].append(weighted_ranks.get(movie_id, np.nan))
            columns["rrf_fusion_score"].append(rrf_scores.get(movie_id, np.nan))
            columns["rrf_fusion_rank"].append(rrf_ranks.get(movie_id, np.nan))
            columns["label"].append(label)
        if positive_count == 0:
            users_without_positive += 1
        user_rows.append(
            {
                "user_id": user_id,
                "candidate_count": len(union),
                "source_count": len(
                    [source for source in SOURCES if source_count_map[source] > 0]
                ),
                "positive_candidate_count": positive_count,
                "negative_candidate_count": len(union) - positive_count,
                "window_id": window_id,
                "max_sources_per_candidate": max(source_count_values),
            }
        )

    candidates = pd.DataFrame(columns)
    if candidates.empty:
        candidates = pd.DataFrame(
            columns=[
                "user_id",
                "movie_id",
                "candidate_id",
                "window_id",
                "candidate_generation_version",
                "recall_source_count",
                "recall_sources",
                "popular_rank",
                "item_cf_rank",
                "user_cf_rank",
                "als_rank",
                "popular_score",
                "item_cf_score",
                "user_cf_score",
                "als_score",
                "weighted_fusion_score",
                "weighted_fusion_rank",
                "rrf_fusion_score",
                "rrf_fusion_rank",
                "label",
            ]
        )
    if labels is None:
        candidates = candidates.drop(columns=["label"])
    user_stats = pd.DataFrame(user_rows)
    per_user_counts = (
        user_stats["candidate_count"]
        if not user_stats.empty
        else pd.Series(dtype=float)
    )
    stats = {
        "window_id": window_id,
        "users_queried": users_queried,
        "users_with_candidates": int(users_queried - users_without_candidates),
        "users_without_candidates": users_without_candidates,
        "users_without_label_positive": users_without_positive,
        "unique_candidates": len(candidates),
        "source_candidate_counts": dict(source_totals),
        "candidates_before_dedup": int(sum(source_totals.values())),
        "deduplicated_removed": int(sum(source_totals.values()) - len(candidates)),
        "candidate_count_summary": _stat_summary(per_user_counts),
        "source_count_distribution": (
            user_stats["source_count"].value_counts().sort_index().to_dict()
            if not user_stats.empty
            else {}
        ),
        "candidate_source_count_distribution": (
            candidates["recall_source_count"].value_counts().sort_index().to_dict()
            if not candidates.empty
            else {}
        ),
        "positive_candidate_count": int(candidates["label"].sum())
        if labels is not None
        else None,
        "negative_candidate_count": (
            int(len(candidates) - candidates["label"].sum())
            if labels is not None
            else None
        ),
    }
    return CandidateBuildResult(
        candidates=candidates, user_stats=user_stats, stats=stats
    )
