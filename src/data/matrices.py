"""ID mappings and sparse binary interaction matrices for Batch 2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class MatrixBuildError(ValueError):
    """Raised when matrix construction cannot preserve ID alignment."""


@dataclass(frozen=True)
class IdMapping:
    """Stable original-ID to matrix-index mapping."""

    axis_name: str
    scope: str
    ids: tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.ids)

    @property
    def id_to_index(self) -> dict[int, int]:
        return {int(original_id): index for index, original_id in enumerate(self.ids)}

    @property
    def index_to_id(self) -> tuple[int, ...]:
        return self.ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis_name,
            "scope": self.scope,
            "size": self.size,
            "id_to_index": {
                str(original_id): index for index, original_id in enumerate(self.ids)
            },
            "index_to_id": list(self.ids),
        }


@dataclass(frozen=True)
class MatrixBundle:
    """Mappings and binary matrices used by later recall experiments."""

    user_mapping: IdMapping
    movie_mapping: IdMapping
    train_interaction_matrix: csr_matrix
    train_positive_matrix: csr_matrix

    @property
    def shape(self) -> tuple[int, int]:
        return (
            self.user_mapping.size,
            self.movie_mapping.size,
        )


def build_id_mapping(
    ids: pd.Series | np.ndarray | list[int],
    *,
    axis_name: str,
    scope: str,
) -> IdMapping:
    """Build a sorted, deterministic mapping from original IDs to indices."""
    values = pd.unique(pd.Series(ids))
    values = np.sort(np.asarray(values, dtype=np.int64))
    return IdMapping(
        axis_name=axis_name,
        scope=scope,
        ids=tuple(int(value) for value in values),
    )


def build_id_mappings(
    all_ratings: pd.DataFrame,
) -> tuple[IdMapping, IdMapping]:
    """Map all users and all rated movies, including test-only movies.

    Unrated catalog movies are intentionally not in the matrix. Rated movies
    that never appear in Train remain in the mapping as all-zero columns so
    held-out interactions can still be represented honestly.
    """
    users = build_id_mapping(
        all_ratings["user_id"],
        axis_name="user",
        scope="all_user_ids_in_processed_ratings",
    )
    movies = build_id_mapping(
        all_ratings["movie_id"],
        axis_name="movie",
        scope="all_movie_ids_with_at_least_one_rating",
    )
    return users, movies


def build_binary_matrix(
    frame: pd.DataFrame,
    *,
    user_mapping: IdMapping,
    movie_mapping: IdMapping,
) -> csr_matrix:
    """Build a binary CSR matrix for unique user-movie interactions."""
    if frame.duplicated(["user_id", "movie_id"]).any():
        raise MatrixBuildError("Duplicate (user_id, movie_id) rows cannot be binarized")
    if frame.empty:
        return csr_matrix((user_mapping.size, movie_mapping.size), dtype=np.float32)

    user_index = user_mapping.id_to_index
    movie_index = movie_mapping.id_to_index
    rows = frame["user_id"].map(user_index)
    cols = frame["movie_id"].map(movie_index)
    if rows.isna().any() or cols.isna().any():
        missing_users = sorted(
            set(frame.loc[rows.isna(), "user_id"].astype(int)) - set(user_index)
        )[:10]
        missing_movies = sorted(
            set(frame.loc[cols.isna(), "movie_id"].astype(int)) - set(movie_index)
        )[:10]
        raise MatrixBuildError(
            "Interaction rows contain IDs outside the mapping: "
            f"users={missing_users}, movies={missing_movies}"
        )

    data = np.ones(len(frame), dtype=np.float32)
    matrix = csr_matrix(
        (data, (rows.to_numpy(dtype=np.int32), cols.to_numpy(dtype=np.int32))),
        shape=(user_mapping.size, movie_mapping.size),
        dtype=np.float32,
    )
    matrix.sort_indices()
    return matrix


def build_matrix_bundle(
    *,
    all_ratings: pd.DataFrame,
    train: pd.DataFrame,
    train_positive: pd.DataFrame,
) -> MatrixBundle:
    """Build mappings plus all-interaction and positive-only train matrices."""
    user_mapping, movie_mapping = build_id_mappings(all_ratings)
    return MatrixBundle(
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
        train_interaction_matrix=build_binary_matrix(
            train,
            user_mapping=user_mapping,
            movie_mapping=movie_mapping,
        ),
        train_positive_matrix=build_binary_matrix(
            train_positive,
            user_mapping=user_mapping,
            movie_mapping=movie_mapping,
        ),
    )


def matrix_stats(matrix: csr_matrix) -> dict[str, Any]:
    """Return shape, sparsity, nonzero count, and dtype metadata."""
    rows, columns = matrix.shape
    cells = rows * columns
    nnz = int(matrix.nnz)
    density = float(nnz / cells) if cells else 0.0
    return {
        "shape": [int(rows), int(columns)],
        "nnz": nnz,
        "density": round(density, 10),
        "sparsity": round(1.0 - density, 10),
        "dtype": str(matrix.dtype),
    }
