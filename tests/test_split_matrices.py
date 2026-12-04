"""Sparse matrix, ID mapping, and user-history tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import (
    MatrixBuildError,
    build_binary_matrix,
    build_id_mapping,
    build_matrix_bundle,
    matrix_stats,
)


def test_user_mapping_covers_all_users_and_roundtrips(matrix_bundle, cleaned) -> None:
    mapping = matrix_bundle.user_mapping

    assert mapping.size == 6_040
    assert mapping.size == len(mapping.index_to_id)
    assert set(mapping.ids) == set(cleaned.ratings["user_id"].astype(int))
    for original_id, index in mapping.id_to_index.items():
        assert mapping.index_to_id[index] == original_id
    payload = mapping.to_dict()
    assert payload["size"] == 6_040
    assert int(next(iter(payload["id_to_index"]))) == payload["index_to_id"][0]


def test_movie_mapping_covers_all_rated_movies(matrix_bundle, cleaned) -> None:
    mapping = matrix_bundle.movie_mapping

    assert mapping.size == 3_706
    assert set(mapping.ids) == set(cleaned.ratings["movie_id"].astype(int))
    for original_id, index in mapping.id_to_index.items():
        assert mapping.index_to_id[index] == original_id


def test_matrix_shape_and_nonzero_counts(
    matrix_bundle, split_result, positive_splits
) -> None:
    assert matrix_bundle.train_interaction_matrix.shape == (
        matrix_bundle.user_mapping.size,
        matrix_bundle.movie_mapping.size,
    )
    assert matrix_bundle.train_positive_matrix.shape == (
        matrix_bundle.user_mapping.size,
        matrix_bundle.movie_mapping.size,
    )
    assert matrix_bundle.train_interaction_matrix.nnz == len(split_result.train)
    assert matrix_bundle.train_positive_matrix.nnz == len(positive_splits.train)
    assert np.all(matrix_bundle.train_interaction_matrix.data == 1.0)
    assert np.all(matrix_bundle.train_positive_matrix.data == 1.0)


def test_train_matrix_contains_only_train_not_holdout(
    matrix_bundle, split_result
) -> None:
    user_index = matrix_bundle.user_mapping.id_to_index
    movie_index = matrix_bundle.movie_mapping.id_to_index
    holdout = pd.concat([split_result.validation, split_result.test], ignore_index=True)
    rows = holdout["user_id"].map(user_index).to_numpy(dtype=np.int32)
    cols = holdout["movie_id"].map(movie_index).to_numpy(dtype=np.int32)

    values = np.asarray(matrix_bundle.train_interaction_matrix[rows, cols]).ravel()

    assert np.count_nonzero(values) == 0


def test_positive_matrix_only_train_positive(
    matrix_bundle, split_result, positive_splits
) -> None:
    user_index = matrix_bundle.user_mapping.id_to_index
    movie_index = matrix_bundle.movie_mapping.id_to_index
    negative_train = split_result.train.loc[split_result.train["rating"] < 4]
    rows = negative_train["user_id"].map(user_index).to_numpy(dtype=np.int32)
    cols = negative_train["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
    values = np.asarray(matrix_bundle.train_positive_matrix[rows, cols]).ravel()
    positive_rows = (
        positive_splits.train["user_id"].map(user_index).to_numpy(dtype=np.int32)
    )
    positive_cols = (
        positive_splits.train["movie_id"].map(movie_index).to_numpy(dtype=np.int32)
    )
    positive_values = np.asarray(
        matrix_bundle.train_positive_matrix[positive_rows, positive_cols]
    ).ravel()

    assert np.count_nonzero(values) == 0
    assert np.count_nonzero(positive_values) == len(positive_splits.train)


def test_user_history_has_train_only_history(user_history, split_result) -> None:
    assert len(user_history) == len(split_result.train)
    assert list(user_history.columns) == [
        "user_id",
        "movie_id",
        "rating",
        "timestamp",
        "is_positive",
        "split",
    ]
    assert (user_history["split"] == "train").all()
    assert user_history["timestamp"].max() <= split_result.train["timestamp"].max()
    assert user_history["is_positive"].equals(user_history["rating"] >= 4)


def test_empty_matrix_with_empty_mapping() -> None:
    user_mapping = build_id_mapping([], axis_name="user", scope="empty")
    movie_mapping = build_id_mapping([], axis_name="movie", scope="empty")
    empty = pd.DataFrame(columns=["user_id", "movie_id"])

    matrix = build_binary_matrix(
        empty,
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
    )

    assert matrix.shape == (0, 0)
    assert matrix.nnz == 0
    assert isinstance(matrix, csr_matrix)


def test_empty_frame_with_known_mapping_is_all_zero() -> None:
    user_mapping = build_id_mapping([1, 2], axis_name="user", scope="test")
    movie_mapping = build_id_mapping([10, 20], axis_name="movie", scope="test")
    empty = pd.DataFrame(columns=["user_id", "movie_id"])

    matrix = build_binary_matrix(
        empty,
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
    )

    assert matrix.shape == (2, 2)
    assert matrix.nnz == 0


def test_unknown_ids_are_rejected() -> None:
    user_mapping = build_id_mapping([1], axis_name="user", scope="test")
    movie_mapping = build_id_mapping([10], axis_name="movie", scope="test")
    frame = pd.DataFrame({"user_id": [2], "movie_id": [10]})

    with pytest.raises(MatrixBuildError, match="outside the mapping"):
        build_binary_matrix(
            frame,
            user_mapping=user_mapping,
            movie_mapping=movie_mapping,
        )


def test_duplicate_matrix_pairs_are_rejected() -> None:
    user_mapping = build_id_mapping([1], axis_name="user", scope="test")
    movie_mapping = build_id_mapping([10], axis_name="movie", scope="test")
    frame = pd.DataFrame({"user_id": [1, 1], "movie_id": [10, 10]})

    with pytest.raises(MatrixBuildError, match="Duplicate"):
        build_binary_matrix(
            frame,
            user_mapping=user_mapping,
            movie_mapping=movie_mapping,
        )


def test_matrix_stats(matrix_bundle) -> None:
    stats = matrix_stats(matrix_bundle.train_interaction_matrix)

    assert stats["shape"] == [6_040, 3_706]
    assert stats["nnz"] == len(matrix_bundle.train_interaction_matrix.data)
    assert 0 < stats["density"] < 1
    assert abs(stats["density"] + stats["sparsity"] - 1.0) < 1e-9
    assert stats["dtype"] == "float32"


def test_rated_test_only_movies_are_still_in_mapping(
    cleaned, split_result, matrix_bundle
) -> None:
    holdout_only = set(split_result.validation["movie_id"]) | set(
        split_result.test["movie_id"]
    )
    holdout_only -= set(split_result.train["movie_id"])
    assert holdout_only
    assert holdout_only <= set(matrix_bundle.movie_mapping.ids)


def test_build_matrix_bundle_with_small_real_frames() -> None:
    all_ratings = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "movie_id": [10, 11, 10, 12],
            "rating": [5, 2, 4, 3],
            "timestamp": [1, 2, 1, 2],
        }
    )
    train = all_ratings.iloc[[0, 2]]
    train_positive = train.loc[train["rating"] >= 4]

    bundle = build_matrix_bundle(
        all_ratings=all_ratings,
        train=train,
        train_positive=train_positive,
    )

    assert bundle.train_interaction_matrix.shape == (2, 3)
    assert bundle.train_interaction_matrix.nnz == 2
    assert bundle.train_positive_matrix.nnz == 2
