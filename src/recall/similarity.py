"""Sparse cosine similarity for ItemCF and UserCF."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix, diags, issparse


class SimilarityError(ValueError):
    """Raised when similarity inputs or parameters are invalid."""


@dataclass(frozen=True)
class SimilarUser:
    """One user-neighbor candidate."""

    user_id: int
    score: float
    rank: int


@dataclass(frozen=True)
class ItemSimilarityModel:
    """Top-K item similarity plus build diagnostics."""

    top_k_similarity: csr_matrix
    stats: dict[str, Any]


def _sparse_nbytes(matrix: csr_matrix) -> int:
    return int(matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes)


def normalize_rows_l2(matrix: csr_matrix) -> tuple[csr_matrix, np.ndarray]:
    """L2-normalize sparse rows and return the row norms."""
    if not issparse(matrix):
        raise SimilarityError("normalize_rows_l2 expects a scipy sparse matrix")
    matrix = matrix.tocsr().astype(np.float32)
    squared = matrix.multiply(matrix)
    norms = np.sqrt(np.asarray(squared.sum(axis=1)).ravel()).astype(np.float32)
    inverse = np.zeros_like(norms, dtype=np.float32)
    np.divide(1.0, norms, out=inverse, where=norms > 0)
    normalized = matrix.multiply(inverse[:, None]).tocsr()
    normalized.sort_indices()
    return normalized, norms


def item_cosine_similarity(
    train_positive: csr_matrix,
    *,
    min_cooccurrence: int = 1,
    similarity_threshold: float = 0.0,
    drop_diagonal: bool = True,
) -> tuple[csr_matrix, dict[str, Any]]:
    """Compute symmetric sparse item-item cosine similarity.

    The raw co-occurrence matrix is ``X.T @ X``. Items with no Train positive
    history have zero norms and therefore zero similarity rows; no score is
    fabricated for cold-start items.
    """
    if not issparse(train_positive):
        raise SimilarityError("ItemCF requires a scipy sparse matrix")
    started = perf_counter()
    matrix = train_positive.tocsr().astype(np.float32)
    item_counts = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float32)
    supported_items = int((item_counts > 0).sum())

    cooccurrence = (matrix.T @ matrix).tocsr()
    cooccurrence_nnz = int(cooccurrence.nnz)
    if min_cooccurrence < 1:
        raise SimilarityError("min_cooccurrence must be at least 1")
    if min_cooccurrence > 1 and cooccurrence.nnz:
        cooccurrence.data = np.where(
            cooccurrence.data >= min_cooccurrence,
            cooccurrence.data,
            0.0,
        )
        cooccurrence.eliminate_zeros()

    norms = np.sqrt(item_counts)
    inverse = np.zeros_like(norms, dtype=np.float32)
    np.divide(1.0, norms, out=inverse, where=norms > 0)
    similarity = (diags(inverse) @ cooccurrence @ diags(inverse)).tocsr()
    similarity = ((similarity + similarity.T) * 0.5).tocsr()
    if drop_diagonal:
        similarity.setdiag(0.0)
        similarity.eliminate_zeros()
    if similarity_threshold > 0 and similarity.nnz:
        similarity.data = np.where(
            similarity.data >= similarity_threshold,
            similarity.data,
            0.0,
        )
        similarity.eliminate_zeros()

    difference = similarity - similarity.T
    symmetry_max_abs = float(np.abs(difference.data).max()) if difference.nnz else 0.0
    diagonal_values = similarity.diagonal()
    diagonal_max_abs = (
        float(np.abs(diagonal_values).max()) if len(diagonal_values) else 0.0
    )
    stats = {
        "shape": [int(matrix.shape[1]), int(matrix.shape[1])],
        "supported_items": supported_items,
        "cooccurrence_nnz": cooccurrence_nnz,
        "similarity_nnz": int(similarity.nnz),
        "similarity_memory_bytes": _sparse_nbytes(similarity),
        "symmetry_max_abs_diff": symmetry_max_abs,
        "diagonal_max_abs": diagonal_max_abs,
        "min_cooccurrence": int(min_cooccurrence),
        "similarity_threshold": float(similarity_threshold),
        "build_ms": round((perf_counter() - started) * 1000, 4),
    }
    return similarity, stats


def truncate_top_k_neighbors(
    similarity: csr_matrix,
    *,
    top_k: int,
) -> csr_matrix:
    """Keep at most ``top_k`` highest-scoring neighbors per row.

    Neighbor lists are directed after truncation. Ties are resolved by ascending
    neighbor index, which is consistent with ascending original movie_id because
    Batch 2 mapping IDs are sorted.
    """
    if top_k < 1:
        raise SimilarityError("top_k must be at least 1")
    matrix = similarity.tocsr()
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for row in range(matrix.shape[0]):
        start, end = matrix.indptr[row], matrix.indptr[row + 1]
        indices = matrix.indices[start:end]
        data = matrix.data[start:end]
        if len(indices) == 0:
            continue
        order = np.lexsort((indices, -data))[:top_k]
        rows.extend([row] * len(order))
        cols.extend(indices[order].tolist())
        values.extend(data[order].tolist())
    truncated = csr_matrix(
        (np.asarray(values, dtype=np.float32), (rows, cols)),
        shape=matrix.shape,
        dtype=np.float32,
    )
    truncated.sort_indices()
    return truncated


def build_item_similarity(
    train_positive: csr_matrix,
    *,
    top_neighbors: int,
    min_cooccurrence: int,
    similarity_threshold: float,
) -> ItemSimilarityModel:
    """Build sparse top-K item similarity and discard the full matrix afterward."""
    started = perf_counter()
    full_similarity, stats = item_cosine_similarity(
        train_positive,
        min_cooccurrence=min_cooccurrence,
        similarity_threshold=similarity_threshold,
    )
    top_k = truncate_top_k_neighbors(full_similarity, top_k=top_neighbors)
    stats.update(
        {
            "top_k_neighbors": int(top_neighbors),
            "top_k_nnz": int(top_k.nnz),
            "top_k_memory_bytes": _sparse_nbytes(top_k),
            "total_build_ms": round((perf_counter() - started) * 1000, 4),
        }
    )
    return ItemSimilarityModel(top_k_similarity=top_k, stats=stats)


def user_similarity_scores(
    normalized_users: csr_matrix,
    user_index: int,
) -> csr_matrix:
    """Compute cosine similarity of one user to all users via sparse mat-vec."""
    if not 0 <= user_index < normalized_users.shape[0]:
        raise SimilarityError("user_index is outside the similarity matrix")
    row = normalized_users.getrow(user_index)
    if row.nnz == 0:
        return csr_matrix((1, normalized_users.shape[0]), dtype=np.float32)
    scores = (normalized_users @ row.T).tocsr()
    return scores.reshape(1, normalized_users.shape[0])


def top_k_similar_users(
    scores: csr_matrix,
    *,
    user_index: int,
    top_k: int,
    user_ids: np.ndarray,
    similarity_threshold: float = 0.0,
) -> list[SimilarUser]:
    """Select Top-K non-self users with deterministic tie-breaking."""
    if top_k < 1:
        raise SimilarityError("top_k must be at least 1")
    if scores.shape != (1, len(user_ids)):
        raise SimilarityError("Similarity row shape does not match user mapping")
    coo = scores.tocoo()
    if coo.nnz == 0:
        return []
    candidate_users = coo.col
    candidate_scores = coo.data
    eligible = (candidate_users != user_index) & (
        candidate_scores > similarity_threshold
    )
    candidate_users = candidate_users[eligible]
    candidate_scores = candidate_scores[eligible]
    if candidate_scores.size == 0:
        return []
    order = np.lexsort((user_ids[candidate_users], -candidate_scores))
    selected = order[:top_k]
    return [
        SimilarUser(
            user_id=int(user_ids[candidate_users[position]]),
            score=float(candidate_scores[position]),
            rank=rank,
        )
        for rank, position in enumerate(selected, start=1)
    ]


def similarity_memory_stats(matrix: csr_matrix) -> dict[str, Any]:
    """Expose sparse shape, nnz, density, and byte footprint."""
    rows, cols = matrix.shape
    nnz = int(matrix.nnz)
    return {
        "shape": [int(rows), int(cols)],
        "nnz": nnz,
        "density": float(nnz / (rows * cols)) if rows and cols else 0.0,
        "memory_bytes": _sparse_nbytes(matrix),
    }
