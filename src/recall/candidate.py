"""Shared candidate filtering, stable ranking, and recommendation construction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.sparse import issparse

from src.recall.base import Recommendation


def rank_candidates(
    *,
    user_id: int,
    scores: np.ndarray | object,
    movie_ids: np.ndarray,
    top_k: int,
    algorithm: str,
    seen_indices: np.ndarray | None = None,
    exclude_seen: bool = True,
    minimum_score: float = 0.0,
    base_metadata: Mapping[str, Any] | None = None,
    metadata_by_index: Mapping[int, dict[str, Any]] | None = None,
) -> tuple[tuple[Recommendation, ...], int]:
    """Filter, tie-break, and rank candidate items deterministically.

    Candidates are ordered by descending score and ascending original movie_id.
    The candidate count is measured after score/seen filtering and before top_k.
    """
    if issparse(scores):
        score_array = np.asarray(scores.toarray()).ravel()
    else:
        score_array = np.asarray(scores).ravel()
    if score_array.shape[0] != movie_ids.shape[0]:
        raise ValueError("Score vector and movie mapping have different sizes")
    if top_k < 1:
        raise ValueError("top_k must be positive")

    eligible = np.isfinite(score_array) & (score_array > minimum_score)
    if exclude_seen and seen_indices is not None and len(seen_indices):
        eligible[np.asarray(seen_indices, dtype=np.int64)] = False

    candidate_indices = np.flatnonzero(eligible)
    candidate_count = int(candidate_indices.size)
    if candidate_count == 0:
        return (), 0

    order = np.lexsort((movie_ids[candidate_indices], -score_array[candidate_indices]))
    ranked_indices = candidate_indices[order[:top_k]]
    shared_metadata = dict(base_metadata or {})
    recommendations = tuple(
        Recommendation(
            user_id=user_id,
            movie_id=int(movie_ids[index]),
            score=float(score_array[index]),
            rank=rank,
            algorithm=algorithm,
            metadata={
                **shared_metadata,
                **(
                    dict(metadata_by_index.get(int(index), {}))
                    if metadata_by_index is not None
                    else {}
                ),
            },
        )
        for rank, index in enumerate(ranked_indices, start=1)
    )
    return recommendations, candidate_count
