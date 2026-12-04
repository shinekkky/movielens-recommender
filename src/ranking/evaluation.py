"""Evaluation adapters for candidate-frame ranking comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.recall_evaluator import EvaluationSummary, RecallEvaluator
from src.ranking.base import BaseRanker
from src.ranking.feature_schema import FEATURE_NAMES


def group_candidates(candidates: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Group a candidate frame once so evaluation does not re-filter per metric."""
    if candidates.empty:
        return {}
    return {
        int(user_id): group.reset_index(drop=True)
        for user_id, group in candidates.groupby("user_id", sort=False)
    }


def lists_from_rank(
    groups: dict[int, pd.DataFrame],
    rank_column: str,
    *,
    top_k: int,
    user_ids: list[int] | tuple[int, ...],
) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    for user_id in user_ids:
        group = groups.get(int(user_id))
        if group is None or rank_column not in group:
            result[int(user_id)] = []
            continue
        subset = group.dropna(subset=[rank_column]).sort_values(rank_column)
        result[int(user_id)] = subset["movie_id"].astype(int).head(top_k).tolist()
    return result


def lists_from_score(
    groups: dict[int, pd.DataFrame],
    score_column: str,
    *,
    top_k: int,
    user_ids: list[int] | tuple[int, ...],
) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    for user_id in user_ids:
        group = groups.get(int(user_id))
        if group is None or score_column not in group:
            result[int(user_id)] = []
            continue
        subset = group.dropna(subset=[score_column]).sort_values(
            [score_column, "movie_id"], ascending=[False, True]
        )
        result[int(user_id)] = subset["movie_id"].astype(int).head(top_k).tolist()
    return result


def ranker_lists(
    ranker: BaseRanker,
    candidates: pd.DataFrame,
    *,
    top_k: int,
    user_ids: list[int] | tuple[int, ...],
) -> dict[int, list[int]]:
    """Score all candidates once and produce per-user ranked id lists."""
    if candidates.empty:
        return {int(user_id): [] for user_id in user_ids}
    features = candidates.loc[:, list(FEATURE_NAMES)]
    scores = ranker.predict_score(features)
    scored = candidates.copy()
    scored["_ranker_score"] = scores
    groups = group_candidates(scored)
    result: dict[int, list[int]] = {}
    for user_id in user_ids:
        group = groups.get(int(user_id))
        if group is None:
            result[int(user_id)] = []
            continue
        subset = group.sort_values(
            ["_ranker_score", "movie_id"], ascending=[False, True]
        )
        result[int(user_id)] = subset["movie_id"].astype(int).head(top_k).tolist()
    return result


def candidate_pool_recall(
    *,
    groups: dict[int, pd.DataFrame],
    relevant: dict[int, set[int]],
    user_ids: list[int] | tuple[int, ...],
) -> dict[str, Any]:
    values: list[float] = []
    missing_candidates = 0
    for user_id in user_ids:
        relevant_items = relevant.get(int(user_id), set())
        if not relevant_items:
            continue
        group = groups.get(int(user_id))
        if group is None:
            missing_candidates += 1
            values.append(0.0)
            continue
        candidate_items = set(group["movie_id"].astype(int).tolist())
        values.append(len(candidate_items & relevant_items) / len(relevant_items))
    return {
        "mean_candidate_pool_recall": float(np.mean(values)) if values else None,
        "evaluated_users": len(values),
        "users_without_candidates": missing_candidates,
    }


def evaluate_lists(
    evaluator: RecallEvaluator,
    lists: dict[int, list[int]],
    algorithm: str,
    *,
    user_ids: list[int] | tuple[int, ...],
) -> EvaluationSummary:
    return evaluator.evaluate(
        algorithm,
        lambda user_id, top_k: lists.get(int(user_id), [])[:top_k],
        user_ids=user_ids,
    )
