"""Load Batch 2 artifacts with a strict Train-only model boundary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.utils.config import Config
from src.utils.io import load_json, load_parquet


class RecallDataError(ValueError):
    """Raised when recall artifacts are missing, misaligned, or leak holdout data."""


def _mapping_from_payload(payload: dict[str, Any], expected_axis: str) -> IdMapping:
    if payload.get("axis") != expected_axis:
        raise RecallDataError(
            f"Expected {expected_axis} mapping, got axis={payload.get('axis')!r}"
        )
    ids = tuple(int(value) for value in payload["index_to_id"])
    if int(payload["size"]) != len(ids):
        raise RecallDataError("Mapping size does not match index_to_id length")
    expected_indices = list(range(len(ids)))
    id_to_index = {
        int(key): int(value) for key, value in payload["id_to_index"].items()
    }
    expected_mapping = {original_id: index for index, original_id in enumerate(ids)}
    if id_to_index != expected_mapping:
        raise RecallDataError("id_to_index and index_to_id are not inverse mappings")
    if sorted(id_to_index.values()) != expected_indices:
        raise RecallDataError("Mapping indices are not contiguous")
    return IdMapping(
        axis_name=expected_axis,
        scope=str(payload.get("scope", "unknown")),
        ids=ids,
    )


@dataclass(frozen=True)
class RecallDataset:
    """Train-only matrices, mappings, and metadata used by all recall models."""

    user_mapping: IdMapping
    movie_mapping: IdMapping
    train_interaction_matrix: csr_matrix
    train_positive_matrix: csr_matrix
    user_history: pd.DataFrame
    movies: pd.DataFrame
    boundary_stats: dict[str, Any]

    def __post_init__(self) -> None:
        """Precompute index lookups once; frozen dataclass fields use object.__setattr__."""
        object.__setattr__(
            self,
            "_user_index_map",
            self.user_mapping.id_to_index,
        )
        object.__setattr__(
            self,
            "_movie_index_map",
            self.movie_mapping.id_to_index,
        )
        object.__setattr__(
            self,
            "_user_id_array",
            np.asarray(self.user_mapping.ids, dtype=np.int64),
        )
        object.__setattr__(
            self,
            "_movie_id_array",
            np.asarray(self.movie_mapping.ids, dtype=np.int64),
        )
        object.__setattr__(
            self,
            "_positive_counts",
            np.bincount(
                self.train_positive_matrix.indices,
                minlength=self.movie_mapping.size,
            ).astype(np.int64),
        )
        object.__setattr__(
            self,
            "_interaction_counts",
            np.bincount(
                self.train_interaction_matrix.indices,
                minlength=self.movie_mapping.size,
            ).astype(np.int64),
        )
        object.__setattr__(
            self,
            "_supported_item_mask",
            self._positive_counts > 0,
        )

    @classmethod
    def load(cls, config: Config) -> RecallDataset:
        """Load only Batch 2 Train artifacts and validate their alignment."""
        split_dir = config.path("split_dir")
        processed_dir = config.path("processed_dir")
        user_payload = load_json(split_dir / "user_id_mapping.json")
        movie_payload = load_json(split_dir / "movie_id_mapping.json")
        user_mapping = _mapping_from_payload(user_payload, "user")
        movie_mapping = _mapping_from_payload(movie_payload, "movie")

        interaction = sp.load_npz(split_dir / "train_interaction_matrix.npz").tocsr()
        positive = sp.load_npz(split_dir / "train_positive_matrix.npz").tocsr()
        expected_shape = (user_mapping.size, movie_mapping.size)
        if interaction.shape != expected_shape or positive.shape != expected_shape:
            raise RecallDataError(
                f"Matrix shape mismatch: interaction={interaction.shape}, "
                f"positive={positive.shape}, mappings={expected_shape}"
            )
        if interaction.dtype != np.float32 or positive.dtype != np.float32:
            interaction = interaction.astype(np.float32)
            positive = positive.astype(np.float32)
        if interaction.nnz and not np.all(interaction.data == 1.0):
            raise RecallDataError("Train interaction matrix is not binary")
        if positive.nnz and not np.all(positive.data == 1.0):
            raise RecallDataError("Train positive matrix is not binary")
        if (positive > interaction).nnz:
            raise RecallDataError(
                "Positive matrix has entries absent from interaction matrix"
            )

        history = load_parquet(split_dir / "user_history.parquet")
        expected_history_columns = {
            "user_id",
            "movie_id",
            "rating",
            "timestamp",
            "is_positive",
            "split",
        }
        if not expected_history_columns <= set(history.columns):
            raise RecallDataError("user_history.parquet is missing required columns")
        if len(history) and not (history["split"] == "train").all():
            raise RecallDataError("Recall history contains non-Train rows")
        unknown_users = set(history["user_id"].astype(int)) - set(user_mapping.ids)
        unknown_movies = set(history["movie_id"].astype(int)) - set(movie_mapping.ids)
        if unknown_users or unknown_movies:
            raise RecallDataError("User history contains IDs outside the mapping")

        movies = load_parquet(processed_dir / "movies.parquet")
        boundary_stats = load_json(split_dir / "split_metadata.json").get(
            "boundary_stats", {}
        )

        return cls(
            user_mapping=user_mapping,
            movie_mapping=movie_mapping,
            train_interaction_matrix=interaction,
            train_positive_matrix=positive,
            user_history=history,
            movies=movies,
            boundary_stats=boundary_stats,
        )

    @property
    def user_ids(self) -> np.ndarray:
        return self._user_id_array

    @property
    def movie_ids(self) -> np.ndarray:
        return self._movie_id_array

    @property
    def n_users(self) -> int:
        return self.user_mapping.size

    @property
    def n_items(self) -> int:
        return self.movie_mapping.size

    @property
    def positive_counts(self) -> np.ndarray:
        return self._positive_counts

    @property
    def interaction_counts(self) -> np.ndarray:
        return self._interaction_counts

    @property
    def supported_item_mask(self) -> np.ndarray:
        return self._supported_item_mask

    @property
    def supported_item_count(self) -> int:
        return int(self.supported_item_mask.sum())

    @property
    def cold_start_item_ids(self) -> np.ndarray:
        return self.movie_ids[~self.supported_item_mask]

    @property
    def item_id_to_index(self) -> dict[int, int]:
        return self._movie_index_map

    @property
    def user_id_to_index(self) -> dict[int, int]:
        return self._user_index_map

    @property
    def index_to_user_id(self) -> np.ndarray:
        return self.user_ids

    @property
    def index_to_movie_id(self) -> np.ndarray:
        return self.movie_ids

    def user_index(self, user_id: int) -> int | None:
        return self._user_index_map.get(int(user_id))

    def movie_index(self, movie_id: int) -> int | None:
        return self._movie_index_map.get(int(movie_id))

    def interaction_indices(self, user_index: int) -> np.ndarray:
        start, end = self.train_interaction_matrix.indptr[user_index : user_index + 2]
        return self.train_interaction_matrix.indices[start:end]

    def positive_indices(self, user_index: int) -> np.ndarray:
        start, end = self.train_positive_matrix.indptr[user_index : user_index + 2]
        return self.train_positive_matrix.indices[start:end]

    def interaction_count(self, user_index: int) -> int:
        start, end = self.train_interaction_matrix.indptr[user_index : user_index + 2]
        return int(end - start)

    def seen_movie_indices(self, user_index: int) -> np.ndarray:
        return self.interaction_indices(user_index)

    def item_has_train_positive(self, movie_id: int) -> bool:
        index = self.movie_index(movie_id)
        return bool(index is not None and self.supported_item_mask[index])

    def stats(self) -> dict[str, Any]:
        items_with_interaction = int((self.interaction_counts > 0).sum())
        return {
            "users": self.n_users,
            "items": self.n_items,
            "catalog_movies": int(self.movies["movie_id"].nunique()),
            "train_interactions": int(self.train_interaction_matrix.nnz),
            "train_positives": int(self.train_positive_matrix.nnz),
            "items_with_train_interaction": items_with_interaction,
            "items_without_train_interaction": int(
                self.n_items - items_with_interaction
            ),
            "items_with_train_positive": self.supported_item_count,
            "items_without_train_positive": int(
                self.n_items - self.supported_item_count
            ),
            "train_interaction_shape": list(self.train_interaction_matrix.shape),
            "train_positive_shape": list(self.train_positive_matrix.shape),
            "train_history_rows": len(self.user_history),
            "user_mapping_scope": self.user_mapping.scope,
            "movie_mapping_scope": self.movie_mapping.scope,
        }


def dataset_from_frames(
    *,
    user_mapping: IdMapping,
    movie_mapping: IdMapping,
    interaction: csr_matrix,
    positive: csr_matrix,
    user_history: pd.DataFrame | None = None,
    movies: pd.DataFrame | None = None,
    boundary_stats: dict[str, Any] | None = None,
) -> RecallDataset:
    """Construct a dataset for tests and future controlled experiments."""
    if user_history is None:
        user_history = pd.DataFrame(
            columns=[
                "user_id",
                "movie_id",
                "rating",
                "timestamp",
                "is_positive",
                "split",
            ]
        )
    if movies is None:
        movies = pd.DataFrame({"movie_id": movie_mapping.ids})
    return RecallDataset(
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
        train_interaction_matrix=interaction.tocsr().astype(np.float32),
        train_positive_matrix=positive.tocsr().astype(np.float32),
        user_history=user_history,
        movies=movies,
        boundary_stats=boundary_stats or {},
    )
