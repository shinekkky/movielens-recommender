"""Train-only leakage boundaries, edge cases, service, and reproducibility tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.recall.data import RecallDataset, dataset_from_frames
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.popular import PopularRecommender
from src.recall.user_cf import UserCFRecommender
from src.utils.io import load_parquet


def _empty_dataset(n_users: int = 1, n_movies: int = 1) -> RecallDataset:
    return dataset_from_frames(
        user_mapping=IdMapping("user", "test", tuple(range(1, n_users + 1))),
        movie_mapping=IdMapping("movie", "test", tuple(range(10, 10 + n_movies))),
        interaction=csr_matrix((n_users, n_movies), dtype=np.float32),
        positive=csr_matrix((n_users, n_movies), dtype=np.float32),
    )


def test_dataset_exposes_only_train_artifacts(recall_dataset) -> None:
    assert not hasattr(recall_dataset, "validation")
    assert not hasattr(recall_dataset, "test")
    assert set(recall_dataset.user_history["split"]) == {"train"}


def test_user_history_has_no_holdout_pairs(recall_dataset, config) -> None:
    test = load_parquet(config.path("split_dir") / "test.parquet")
    test_pairs = set(zip(test["user_id"].astype(int), test["movie_id"].astype(int)))
    history_pairs = set(
        zip(
            recall_dataset.user_history["user_id"].astype(int),
            recall_dataset.user_history["movie_id"].astype(int),
        )
    )

    assert history_pairs.isdisjoint(test_pairs)


def test_positive_counts_match_train_positive_parquet(recall_dataset, config) -> None:
    train_positive = load_parquet(config.path("split_dir") / "train_positive.parquet")
    counts = train_positive.groupby("movie_id").size()
    movie_ids = recall_dataset.movie_ids
    expected = counts.reindex(movie_ids, fill_value=0).to_numpy(dtype=np.int64)

    assert np.array_equal(recall_dataset.positive_counts, expected)


def test_test_only_movie_has_no_collaborative_support(recall_dataset, config) -> None:
    train = load_parquet(config.path("split_dir") / "train.parquet")
    test = load_parquet(config.path("split_dir") / "test.parquet")
    test_only = sorted(
        set(test["movie_id"].astype(int)) - set(train["movie_id"].astype(int))
    )
    assert test_only
    movie_id = test_only[0]
    index = recall_dataset.movie_index(movie_id)

    assert index is not None
    assert recall_dataset.positive_counts[index] == 0
    assert recall_dataset.supported_item_mask[index] == np.False_
    assert recall_dataset.item_has_train_positive(movie_id) is False


def test_mutating_holdout_frames_does_not_change_models(
    recall_dataset,
    recall_service,
    config,
) -> None:
    popular = recall_service.get_recommender("popular")
    item_cf = recall_service.get_recommender("item_cf")
    user_cf = recall_service.get_recommender("user_cf")
    before = {
        "popular": popular.recommend(1, top_k=5),
        "item_cf": item_cf.recommend(1, top_k=5),
        "user_cf": user_cf.recommend(1, top_k=5),
    }

    validation = load_parquet(config.path("split_dir") / "validation.parquet").copy()
    test = load_parquet(config.path("split_dir") / "test.parquet").copy()
    validation.loc[:, "rating"] = 1
    test.loc[:, "rating"] = 1
    validation.loc[:, "timestamp"] = 0
    test.loc[:, "timestamp"] = 0

    after = {
        "popular": popular.recommend(1, top_k=5),
        "item_cf": item_cf.recommend(1, top_k=5),
        "user_cf": user_cf.recommend(1, top_k=5),
    }
    for algorithm, before_value in before.items():
        assert [(item.movie_id, item.score, item.rank) for item in before_value] == [
            (item.movie_id, item.score, item.rank) for item in after[algorithm]
        ]


def test_holdout_mutation_does_not_change_similarities(
    recall_service,
    config,
) -> None:
    item_cf = recall_service.get_recommender("item_cf")
    user_cf = recall_service.get_recommender("user_cf")
    popular = recall_service.get_recommender("popular")
    item_before = item_cf.similarity.copy()
    user_before = user_cf.similar_users(1, top_k=10)
    popular_before = popular.positive_users.copy()

    validation = load_parquet(config.path("split_dir") / "validation.parquet").copy()
    test = load_parquet(config.path("split_dir") / "test.parquet").copy()
    validation.loc[:, "movie_id"] = validation["movie_id"].iloc[::-1].to_numpy()
    test.loc[:, "movie_id"] = test["movie_id"].iloc[::-1].to_numpy()

    assert (item_cf.similarity != item_before).nnz == 0
    assert user_cf.similar_users(1, top_k=10) == user_before
    assert np.array_equal(popular.positive_users, popular_before)


def test_popular_does_not_use_test_counts(
    recall_dataset, popular_recommender, config
) -> None:
    test = load_parquet(config.path("split_dir") / "test.parquet")
    test_only = sorted(
        set(test["movie_id"].astype(int)) - set(recall_dataset.movie_ids.tolist())
    )
    assert test_only == []
    pure_test_only = sorted(
        set(test["movie_id"].astype(int))
        - set(
            load_parquet(config.path("split_dir") / "train.parquet")["movie_id"].astype(
                int
            )
        )
    )
    index = recall_dataset.movie_index(pure_test_only[0])

    assert index is not None
    assert popular_recommender.positive_users[index] == 0


def test_unknown_algorithm_is_rejected(recall_service) -> None:
    with pytest.raises(ValueError, match="Unknown algorithm"):
        recall_service.get_recommender("als")


def test_sample_user_ids_are_deterministic(recall_service) -> None:
    first = recall_service.sample_user_ids(5)
    second = recall_service.sample_user_ids(5)

    assert first == second
    assert len(first) == 5
    assert all(
        user_id in set(recall_service.dataset.user_ids.tolist()) for user_id in first
    )


def test_explicit_user_ids_are_preserved(recall_service) -> None:
    assert recall_service.sample_user_ids(5, explicit_user_ids=[17, 3]) == [17, 3]


def test_empty_dataset_models_are_safe() -> None:
    dataset = _empty_dataset()
    popular = PopularRecommender(dataset)
    item_cf = ItemCFRecommender(dataset, config=ItemCFConfig(min_cooccurrence=1))
    user_cf = UserCFRecommender(dataset)

    for model in (popular, item_cf, user_cf):
        outcome = model.recommend_with_details(999, top_k=5)
        assert outcome.recommendations == ()
        assert outcome.reason == "unknown_user"
    assert popular.top_items(5) == []
    assert item_cf.similar_items(10) == []


def test_single_interaction_dataset_has_no_neighbors() -> None:
    dataset = dataset_from_frames(
        user_mapping=IdMapping("user", "test", (1,)),
        movie_mapping=IdMapping("movie", "test", (10,)),
        interaction=csr_matrix(([1.0], ([0], [0])), shape=(1, 1), dtype=np.float32),
        positive=csr_matrix(([1.0], ([0], [0])), shape=(1, 1), dtype=np.float32),
    )
    item_cf = ItemCFRecommender(dataset, config=ItemCFConfig(min_cooccurrence=1))
    user_cf = UserCFRecommender(dataset)

    item_outcome = item_cf.recommend_with_details(1, top_k=5)
    user_outcome = user_cf.recommend_with_details(1, top_k=5)

    assert item_outcome.recommendations == ()
    assert item_outcome.reason in {"no_similar_neighbors", "no_candidates"}
    assert user_outcome.recommendations == ()
    assert user_outcome.reason in {"no_similar_neighbors", "no_candidates"}


def test_unknown_user_behavior_is_consistent(small_recall_dataset) -> None:
    for model in (
        PopularRecommender(small_recall_dataset),
        ItemCFRecommender(
            small_recall_dataset, config=ItemCFConfig(min_cooccurrence=1)
        ),
        UserCFRecommender(small_recall_dataset),
    ):
        outcome = model.recommend_with_details(999, top_k=5)
        assert outcome.recommendations == ()
        assert outcome.reason == "unknown_user"


def test_candidate_shortage_returns_available_items(small_recall_dataset) -> None:
    model = PopularRecommender(small_recall_dataset)

    outcome = model.recommend_with_details(1, top_k=50)

    assert outcome.candidate_count == 1
    assert len(outcome.recommendations) == 1


def test_service_model_cache_returns_same_instance(recall_service) -> None:
    first = recall_service.get_recommender("popular")
    second = recall_service.get_recommender("popular")

    assert first is second
    assert recall_service.build_times_ms()["popular"] >= 0


def test_service_stats_include_all_models(recall_service) -> None:
    stats = recall_service.model_stats()

    assert set(stats) == {"popular", "item_cf", "user_cf"}
    assert stats["item_cf"]["similarity"]["symmetry_max_abs_diff"] == 0.0
    assert stats["user_cf"]["dense_user_similarity_created"] is False
