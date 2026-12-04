"""ItemCF and sparse cosine similarity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, issparse

from src.data.matrices import IdMapping
from src.recall.data import dataset_from_frames
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.similarity import (
    SimilarityError,
    build_item_similarity,
    item_cosine_similarity,
    truncate_top_k_neighbors,
)


def _dense_item_cosine(matrix) -> np.ndarray:
    dense = matrix.toarray().astype(np.float64)
    norms = np.linalg.norm(dense, axis=0)
    denominator = np.outer(norms, norms)
    similarity = np.divide(
        dense.T @ dense,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    np.fill_diagonal(similarity, 0.0)
    return similarity


def _custom_dataset(interaction_pairs, positive_pairs, *, n_users=1, movies=(10, 20)):
    user_mapping = IdMapping("user", "test", tuple(range(1, n_users + 1)))
    movie_mapping = IdMapping("movie", "test", tuple(movies))
    shape = (n_users, len(movies))

    def matrix(pairs):
        rows = [user - 1 for user, _ in pairs]
        cols = [movie_mapping.id_to_index[movie] for _, movie in pairs]
        return csr_matrix(
            (np.ones(len(cols), dtype=np.float32), (rows, cols)),
            shape=shape,
        )

    return dataset_from_frames(
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
        interaction=matrix(interaction_pairs),
        positive=matrix(positive_pairs),
        user_history=pd.DataFrame(
            columns=[
                "user_id",
                "movie_id",
                "rating",
                "timestamp",
                "is_positive",
                "split",
            ]
        ),
        movies=pd.DataFrame(
            {"movie_id": list(movies), "title": [str(m) for m in movies]}
        ),
    )


def test_item_similarity_matches_dense_reference(small_recall_dataset) -> None:
    matrix = small_recall_dataset.train_positive_matrix
    similarity, stats = item_cosine_similarity(matrix)
    expected = _dense_item_cosine(matrix)

    assert np.allclose(similarity.toarray(), expected, atol=1e-6)
    assert stats["symmetry_max_abs_diff"] == 0.0
    assert stats["diagonal_max_abs"] == 0.0


def test_item_similarity_is_symmetric(small_recall_dataset) -> None:
    similarity, _ = item_cosine_similarity(small_recall_dataset.train_positive_matrix)

    assert (similarity - similarity.T).nnz == 0


def test_item_similarity_diagonal_is_zero(small_recall_dataset) -> None:
    similarity, _ = item_cosine_similarity(small_recall_dataset.train_positive_matrix)

    assert np.allclose(similarity.diagonal(), 0.0)


def test_zero_vector_item_has_no_fake_similarity(small_recall_dataset) -> None:
    similarity, _ = item_cosine_similarity(small_recall_dataset.train_positive_matrix)
    index = small_recall_dataset.movie_index(40)

    assert index is not None
    assert similarity.getrow(index).nnz == 0
    assert similarity.getcol(index).nnz == 0


def test_min_cooccurrence_filters(small_recall_dataset) -> None:
    similarity, _ = item_cosine_similarity(
        small_recall_dataset.train_positive_matrix,
        min_cooccurrence=2,
    )

    assert similarity.nnz == 0


def test_similarity_threshold_filters(small_recall_dataset) -> None:
    similarity, _ = item_cosine_similarity(
        small_recall_dataset.train_positive_matrix,
        similarity_threshold=0.6,
    )

    assert similarity.nnz == 0


def test_top_k_neighbor_truncation(small_recall_dataset) -> None:
    full, _ = item_cosine_similarity(small_recall_dataset.train_positive_matrix)
    truncated = truncate_top_k_neighbors(full, top_k=1)

    assert truncated.shape == full.shape
    assert all(
        truncated.indptr[row + 1] - truncated.indptr[row] <= 1
        for row in range(truncated.shape[0])
    )
    first_index = small_recall_dataset.movie_index(10)
    assert first_index is not None
    neighbor_index = truncated.indices[truncated.indptr[first_index]]
    assert small_recall_dataset.movie_ids[neighbor_index] == 20


def test_invalid_similarity_parameters(small_recall_dataset) -> None:
    with pytest.raises(SimilarityError, match="min_cooccurrence"):
        item_cosine_similarity(
            small_recall_dataset.train_positive_matrix,
            min_cooccurrence=0,
        )
    with pytest.raises(SimilarityError, match="top_k"):
        truncate_top_k_neighbors(
            small_recall_dataset.train_positive_matrix,
            top_k=0,
        )


def test_itemcf_hand_recommendation(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset,
        config=ItemCFConfig(top_neighbors=10, min_cooccurrence=1),
    )

    outcome = model.recommend_with_details(1, top_k=1)

    assert [item.movie_id for item in outcome.recommendations] == [30]
    assert outcome.recommendations[0].score == pytest.approx(1.0)
    assert outcome.neighbor_count == 4


def test_itemcf_filters_seen(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset,
        config=ItemCFConfig(top_neighbors=10, min_cooccurrence=1),
    )

    outcome = model.recommend_with_details(1, top_k=5, exclude_seen=True)
    include_seen = model.recommend(1, top_k=5, exclude_seen=False)

    assert [item.movie_id for item in outcome.recommendations] == [30]
    assert [item.movie_id for item in include_seen] == [30, 10, 20]


def test_itemcf_cold_start_item_has_no_score(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset,
        config=ItemCFConfig(min_cooccurrence=1),
    )
    movie40_index = small_recall_dataset.movie_index(40)

    assert movie40_index is not None
    assert model.similarity.getrow(movie40_index).nnz == 0
    assert all(item.movie_id != 40 for item in model.recommend(2, top_k=10))


def test_similar_items_lookup(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset,
        config=ItemCFConfig(min_cooccurrence=1),
    )

    similar = model.similar_items(10, top_k=2)

    assert [item.movie_id for item in similar] == [20, 30]
    assert all(item.score == pytest.approx(0.5) for item in similar)
    assert all(item.rank in {1, 2} for item in similar)


def test_similar_items_unknown_and_cold_start(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset, config=ItemCFConfig(min_cooccurrence=1)
    )

    assert model.similar_items(999) == []
    assert model.similar_items(40) == []


def test_itemcf_no_positive_history() -> None:
    dataset = _custom_dataset(
        interaction_pairs=[(1, 10)],
        positive_pairs=[],
    )
    model = ItemCFRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_positive_history"


def test_itemcf_all_candidates_seen() -> None:
    dataset = _custom_dataset(
        interaction_pairs=[(1, 10), (1, 20)],
        positive_pairs=[(1, 10), (1, 20)],
    )
    model = ItemCFRecommender(dataset, config=ItemCFConfig(min_cooccurrence=1))

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason in {"no_similar_neighbors", "no_candidates"}


def test_itemcf_is_sparse_and_topk_is_bounded(small_recall_dataset) -> None:
    model = ItemCFRecommender(
        small_recall_dataset,
        config=ItemCFConfig(top_neighbors=1, min_cooccurrence=1),
    )

    assert issparse(model.similarity)
    assert isinstance(model.similarity, csr_matrix)
    assert all(
        model.similarity.indptr[row + 1] - model.similarity.indptr[row] <= 1
        for row in range(model.similarity.shape[0])
    )
    assert model.similarity_stats["top_k_neighbors"] == 1


def test_itemcf_repeatability(small_recall_dataset) -> None:
    first = ItemCFRecommender(
        small_recall_dataset, config=ItemCFConfig(min_cooccurrence=1)
    )
    second = ItemCFRecommender(
        small_recall_dataset, config=ItemCFConfig(min_cooccurrence=1)
    )

    assert [(item.movie_id, item.score) for item in first.recommend(1, 2)] == [
        (item.movie_id, item.score) for item in second.recommend(1, 2)
    ]


def test_build_item_similarity_stats(small_recall_dataset) -> None:
    model = build_item_similarity(
        small_recall_dataset.train_positive_matrix,
        top_neighbors=1,
        min_cooccurrence=1,
        similarity_threshold=0.0,
    )

    assert model.stats["symmetry_max_abs_diff"] == 0.0
    assert model.stats["top_k_nnz"] <= model.stats["similarity_nnz"]
    assert model.stats["top_k_memory_bytes"] > 0


def test_real_itemcf_recommendations(item_cf_recommender, recall_dataset) -> None:
    recommendations = item_cf_recommender.recommend(1, top_k=10)

    assert len(recommendations) == 10
    seen = set(recall_dataset.interaction_indices(0).tolist())
    assert all(item.rank == rank for rank, item in enumerate(recommendations, start=1))
    assert all(
        recall_dataset.movie_index(item.movie_id) not in seen
        for item in recommendations
    )
    assert all(
        item.movie_id in set(recall_dataset.movie_ids) for item in recommendations
    )
    assert recommendations[0].metadata["model"] == "sparse_cosine_item_cf"
    assert recommendations[0].metadata["history_size"] > 0
    scores = [item.score for item in recommendations]
    assert scores == sorted(scores, reverse=True)
