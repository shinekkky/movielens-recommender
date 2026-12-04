"""Candidate-only negative sampling for implicit-feedback ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


class SamplingError(ValueError):
    """Raised when ranking samples cannot be constructed."""


@dataclass(frozen=True)
class SamplingResult:
    samples: pd.DataFrame
    user_stats: pd.DataFrame
    stats: dict[str, Any]


def sample_training_candidates(
    candidates: pd.DataFrame,
    *,
    negative_ratio: float,
    random_seed: int,
    label_column: str = "label",
) -> SamplingResult:
    """Keep all positive candidates and sample negatives only from candidates.

    Users with zero positive candidates are skipped with an explicit reason;
    they are never silently discarded. Negatives are implicit unobserved
    candidates, not explicit dislikes.
    """
    required = {"user_id", "movie_id", "candidate_id", label_column}
    missing = required - set(candidates.columns)
    if missing:
        raise SamplingError(f"Training candidates missing columns: {sorted(missing)}")
    if negative_ratio < 1:
        raise SamplingError("negative_ratio must be at least 1")
    if candidates.empty:
        return SamplingResult(
            samples=candidates.copy(),
            user_stats=pd.DataFrame(
                columns=[
                    "user_id",
                    "positive_candidates",
                    "negative_candidates_available",
                    "negative_candidates_sampled",
                    "reason",
                ]
            ),
            stats={
                "rows_before": 0,
                "rows_after": 0,
                "positive_rows": 0,
                "negative_rows": 0,
                "users_with_positive_candidates": 0,
                "users_without_positive_candidates": 0,
                "skipped_reasons": {},
            },
        )

    selected_parts: list[pd.DataFrame] = []
    user_rows: list[dict[str, Any]] = []
    skipped_reasons: dict[str, int] = {}
    users_with_positive = 0
    users_without_positive = 0
    for user_id, group in candidates.groupby("user_id", sort=False):
        user = int(user_id)
        positives = group.loc[group[label_column] == 1]
        negatives = group.loc[group[label_column] == 0]
        if positives.empty:
            users_without_positive += 1
            reason = "no_positive_candidate"
            skipped_reasons[reason] = skipped_reasons.get(reason, 0) + 1
            user_rows.append(
                {
                    "user_id": user,
                    "positive_candidates": 0,
                    "negative_candidates_available": len(negatives),
                    "negative_candidates_sampled": 0,
                    "reason": reason,
                }
            )
            continue
        users_with_positive += 1
        rng = np.random.default_rng(random_seed + user)
        requested = round(len(positives) * negative_ratio)
        sampled_count = min(len(negatives), requested)
        selected_negatives = (
            negatives.sample(
                n=sampled_count, random_state=int(rng.integers(0, 2**31 - 1))
            )
            if sampled_count > 0
            else negatives.iloc[0:0]
        )
        selected_parts.extend([positives, selected_negatives])
        user_rows.append(
            {
                "user_id": user,
                "positive_candidates": len(positives),
                "negative_candidates_available": len(negatives),
                "negative_candidates_sampled": int(sampled_count),
                "reason": None,
            }
        )

    samples = (
        pd.concat(selected_parts, ignore_index=True)
        if selected_parts
        else candidates.iloc[0:0].copy()
    )
    user_stats = pd.DataFrame(user_rows)
    stats = {
        "rows_before": len(candidates),
        "rows_after": len(samples),
        "positive_rows": int(samples[label_column].sum()) if len(samples) else 0,
        "negative_rows": int((samples[label_column] == 0).sum()) if len(samples) else 0,
        "users_with_positive_candidates": users_with_positive,
        "users_without_positive_candidates": users_without_positive,
        "skipped_reasons": skipped_reasons,
        "negative_ratio": float(negative_ratio),
    }
    return SamplingResult(samples=samples, user_stats=user_stats, stats=stats)
