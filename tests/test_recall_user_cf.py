"""UserCF and on-demand sparse user similarity tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.recall.data import dataset_from_frames
from src.recall.similarity import normalize_rows_l2, user_similarity_scores
from src.recall.user_cf import UserCFConfig, UserCFRecommender


def _custom_dataset(
    interaction_pairs, positive_pairs, *, users=(1, 2), movies=(10, 20)
):
    user_mapping = IdMapping("user", "test", tuple(users))
    movie_mapping = IdMapping("movie", "test", tuple(movies))
    shape = (len(users), len(movies))

    def matrix(pairs):
        rows = [users.index(user) for user, _ in pairs]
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


def test_user_similarity_matches_hand_values(small_recall_dataset) -> None:
    normalized, norms = normalize_rows_l2(small_recall_dataset.train_positive_matrix)
    scores = user_similarity_scores(normalized, 0).toarray().ravel()

    assert np.isclose(scores[1], 0.5)
    assert np.isclose(scores[2], 0.5)
    assert scores[0] == pytest.approx(1.0)
    assert norms[3] == 0


def test_user_similarity_excludes_zero_histories(small_recall_dataset) -> None:
    normalized, _ = normalize_rows_l2(small_recall_dataset.train_positive_matrix)
    scores = user_similarity_scores(normalized, 0).toarray().ravel()

    assert scores[3] == 0.0


def test_similar_users_are_sorted_and_exclude_self(user_cf_recommender) -> None:
    neighbors = user_cf_recommender.similar_users(1, top_k=5)

    assert all(neighbor.user_id != 1 for neighbor in neighbors)
    assert [neighbor.rank for neighbor in neighbors] == list(
        range(1, len(neighbors) + 1)
    )
    assert all(
        neighbors[index].score >= neighbors[index + 1].score
        for index in range(len(neighbors) - 1)
    )


def test_similar_users_tie_break_by_user_id(small_recall_dataset) -> None:
    model = UserCFRecommender(small_recall_dataset)

    neighbors = model.similar_users(1, top_k=2)

    assert [neighbor.user_id for neighbor in neighbors] == [2, 3]
    assert [neighbor.score for neighbor in neighbors] == pytest.approx([0.5, 0.5])


def test_top_k_neighbor_limit(small_recall_dataset) -> None:
    model = UserCFRecommender(small_recall_dataset)

    assert len(model.similar_users(1, top_k=1)) == 1


def test_user_cf_hand_recommendation(small_recall_dataset) -> None:
    model = UserCFRecommender(
        small_recall_dataset,
        config=UserCFConfig(top_neighbors=2),
    )

    outcome = model.recommend_with_details(1, top_k=3)

    assert [item.movie_id for item in outcome.recommendations] == [30]
    assert outcome.recommendations[0].score == pytest.approx(1.0)
    assert outcome.neighbor_count == 2


def test_user_cf_exclude_seen_option(small_recall_dataset) -> None:
    model = UserCFRecommender(
        small_recall_dataset,
        config=UserCFConfig(top_neighbors=2),
    )

    filtered = model.recommend(1, top_k=3, exclude_seen=True)
    unfiltered = model.recommend(1, top_k=3, exclude_seen=False)

    assert [item.movie_id for item in filtered] == [30]
    assert [item.movie_id for item in unfiltered] == [30, 10, 20]


def test_user_cf_no_neighbors() -> None:
    dataset = _custom_dataset(
        interaction_pairs=[(1, 10), (2, 20)],
        positive_pairs=[(1, 10), (2, 20)],
    )
    model = UserCFRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_similar_neighbors"
    assert outcome.neighbor_count == 0


def test_user_cf_no_positive_history() -> None:
    dataset = _custom_dataset(
        interaction_pairs=[(1, 10)],
        positive_pairs=[],
    )
    model = UserCFRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_positive_history"


def test_user_cf_all_neighbor_items_seen() -> None:
    dataset = _custom_dataset(
        interaction_pairs=[(1, 10), (1, 20), (2, 10), (2, 20)],
        positive_pairs=[(1, 10), (1, 20), (2, 10), (2, 20)],
    )
    model = UserCFRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_candidates"


def test_user_cf_unknown_user(user_cf_recommender) -> None:
    outcome = user_cf_recommender.recommend_with_details(999_999, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "unknown_user"


def test_user_cf_cache_is_consistent(small_recall_dataset) -> None:
    model = UserCFRecommender(small_recall_dataset)

    first = model.similar_users(1, top_k=2)
    second = model.similar_users(1, top_k=2)

    assert first == second
    assert model.stats()["neighbor_cache_entries"] >= 1


def test_user_cf_invalid_top_k(small_recall_dataset) -> None:
    model = UserCFRecommender(small_recall_dataset, max_top_k=10)

    with pytest.raises(ValueError, match="top_k"):
        model.similar_users(1, top_k=11)


def test_user_cf_repeatability(small_recall_dataset) -> None:
    first = UserCFRecommender(
        small_recall_dataset, config=UserCFConfig(top_neighbors=2)
    )
    second = UserCFRecommender(
        small_recall_dataset, config=UserCFConfig(top_neighbors=2)
    )

    assert [(item.movie_id, item.score) for item in first.recommend(1, 3)] == [
        (item.movie_id, item.score) for item in second.recommend(1, 3)
    ]


def test_user_cf_does_not_create_dense_similarity(user_cf_recommender) -> None:
    stats = user_cf_recommender.stats()

    assert stats["dense_user_similarity_created"] is False
    assert stats["normalized_user_matrix"]["nnz"] > 0


def test_real_user_cf_recommendations(user_cf_recommender, recall_dataset) -> None:
    recommendations = user_cf_recommender.recommend(1, top_k=10)

    assert len(recommendations) == 10
    seen = set(recall_dataset.interaction_indices(0).tolist())
    assert all(
        recall_dataset.movie_index(item.movie_id) not in seen
        for item in recommendations
    )
    assert [item.rank for item in recommendations] == list(range(1, 11))
    assert all(item.score > 0 for item in recommendations)
    assert recommendations[0].metadata["model"] == "sparse_on_demand_user_cf"
    assert recommendations[0].metadata["neighbor_count"] == 50
