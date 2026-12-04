"""Popularity recall tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.recall.data import dataset_from_frames
from src.recall.popular import PopularConfig, PopularRecommender


def _blank_history() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["user_id", "movie_id", "rating", "timestamp", "is_positive", "split"]
    )


def _single_user_dataset(*, interaction_pairs, positive_pairs):
    users = IdMapping("user", "test", (1,))
    movies = IdMapping("movie", "test", (10, 20))
    shape = (1, 2)

    def matrix(pairs):
        rows = [0] * len(pairs)
        cols = [movies.id_to_index[movie] for _, movie in pairs]
        return csr_matrix(
            (np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=shape
        )

    return dataset_from_frames(
        user_mapping=users,
        movie_mapping=movies,
        interaction=matrix(interaction_pairs),
        positive=matrix(positive_pairs),
        user_history=_blank_history(),
        movies=pd.DataFrame({"movie_id": [10, 20], "title": ["Ten", "Twenty"]}),
    )


@pytest.fixture
def small_popular(small_recall_dataset):
    return PopularRecommender(small_recall_dataset)


def test_train_positive_user_counts(small_popular) -> None:
    assert small_popular.positive_users.tolist() == [2, 2, 2, 0]
    assert small_popular.supported_item_count == 3


def test_popular_tie_breaks_by_movie_id(small_popular) -> None:
    assert small_popular.top_items(3) == [(10, 2.0), (20, 2.0), (30, 2.0)]


def test_popular_top_items_limit(small_popular) -> None:
    assert len(small_popular.top_items(1)) == 1


def test_popular_invalid_top_items_limit(small_popular) -> None:
    with pytest.raises(ValueError, match="top_k"):
        small_popular.top_items(0)


def test_popular_excludes_seen_and_uses_positive_counts(
    small_popular,
) -> None:
    recommendations = small_popular.recommend(1, top_k=5)

    assert [item.movie_id for item in recommendations] == [30]
    assert recommendations[0].score == 2.0
    assert recommendations[0].metadata["positive_users"] == 2
    assert recommendations[0].metadata["score_source"] == "train_positive_users"


def test_popular_include_seen_option(small_popular) -> None:
    recommendations = small_popular.recommend(1, top_k=5, exclude_seen=False)

    assert [item.movie_id for item in recommendations] == [10, 20, 30]


def test_popular_never_scores_zero_support_item(small_popular) -> None:
    movie_ids = {item.movie_id for item in small_popular.recommend(1, top_k=10)}
    top_ids = {movie_id for movie_id, _score in small_popular.top_items(10)}

    assert 40 not in movie_ids
    assert 40 not in top_ids


def test_popular_no_supported_items() -> None:
    dataset = _single_user_dataset(
        interaction_pairs=[(1, 10)],
        positive_pairs=[],
    )
    model = PopularRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_supported_items"
    assert model.top_items(5) == []


def test_popular_all_supported_items_seen() -> None:
    dataset = _single_user_dataset(
        interaction_pairs=[(1, 10), (1, 20)],
        positive_pairs=[(1, 10), (1, 20)],
    )
    model = PopularRecommender(dataset)

    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.recommendations == ()
    assert outcome.reason == "all_supported_items_seen"
    assert outcome.candidate_count == 0


def test_popular_min_positive_users_config(small_recall_dataset) -> None:
    model = PopularRecommender(
        small_recall_dataset,
        config=PopularConfig(min_positive_users=3),
    )

    assert model.supported_item_count == 0


def test_popular_ranks_are_stable_for_equal_scores(small_popular) -> None:
    recommendations = small_popular.recommend(2, top_k=3, exclude_seen=False)

    assert [(item.movie_id, item.rank) for item in recommendations] == [
        (10, 1),
        (20, 2),
        (30, 3),
    ]


def test_popular_repeatability(small_recall_dataset) -> None:
    first = PopularRecommender(small_recall_dataset).recommend(1, top_k=5)
    second = PopularRecommender(small_recall_dataset).recommend(1, top_k=5)

    assert [(item.movie_id, item.score, item.rank) for item in first] == [
        (item.movie_id, item.score, item.rank) for item in second
    ]


def test_popular_stats(small_popular) -> None:
    stats = small_popular.stats()

    assert stats["algorithm"] == "popular"
    assert stats["supported_items"] == 3
    assert stats["unsupported_items"] == 1
