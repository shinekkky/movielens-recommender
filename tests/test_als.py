"""ALS recommender tests on small hand-controlled matrices."""

from __future__ import annotations

import numpy as np
import pytest

from src.recall.als import ALSConfig, ALSConfigError, ALSModelError, ALSRecommender


@pytest.fixture
def small_als(small_recall_dataset) -> ALSRecommender:
    model = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=4, alpha=2.0, random_state=42),
    )
    model.fit()
    return model


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"factors": 0}, "factors"),
        ({"iterations": 0}, "iterations"),
        ({"regularization": -1.0}, "regularization"),
        ({"alpha": 0.0}, "alpha"),
        ({"num_threads": 0}, "num_threads"),
    ],
)
def test_als_config_validation(overrides: dict, match: str) -> None:
    with pytest.raises(ALSConfigError, match=match):
        ALSConfig(**overrides).validate()


def test_als_fit_requires_sparse_matrix(small_recall_dataset) -> None:
    model = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=2),
    )

    with pytest.raises(ALSModelError, match="sparse"):
        model.fit(np.eye(4, dtype=np.float32))


def test_als_fit_small_matrix_shapes(small_als, small_recall_dataset) -> None:
    assert small_als.is_fitted
    assert small_als._user_factors.shape == (small_recall_dataset.n_users, 2)
    assert small_als._item_factors.shape == (small_recall_dataset.n_items, 2)
    assert small_als._training_stats.trained_interactions == 6


def test_als_factors_are_finite(small_als) -> None:
    assert np.isfinite(small_als._user_factors).all()
    assert np.isfinite(small_als._item_factors).all()
    assert small_als._training_stats.factors_finite is True


def test_als_fixed_seed_reproducible(small_recall_dataset) -> None:
    first = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=4, iterations=5, alpha=2.0, random_state=7),
    )
    second = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=4, iterations=5, alpha=2.0, random_state=7),
    )
    first.fit()
    second.fit()

    assert np.array_equal(first._user_factors, second._user_factors)
    assert np.array_equal(first._item_factors, second._item_factors)


def test_als_recommend_known_user(small_als, small_recall_dataset) -> None:
    outcome = small_als.recommend_with_details(1, top_k=3)

    assert outcome.reason is None
    assert 1 <= len(outcome.recommendations) <= 3
    assert [item.rank for item in outcome.recommendations] == list(
        range(1, len(outcome.recommendations) + 1)
    )
    assert outcome.candidate_count >= len(outcome.recommendations)


def test_als_recommend_respects_top_k(small_als) -> None:
    assert len(small_als.recommend(1, top_k=1)) == 1
    assert len(small_als.recommend(1, top_k=3)) <= 3


def test_als_excludes_seen(small_als, small_recall_dataset) -> None:
    recommendations = small_als.recommend(1, top_k=10)
    seen = set(small_recall_dataset.interaction_indices(0).tolist())
    seen_ids = {int(small_recall_dataset.movie_ids[index]) for index in seen}

    assert all(item.movie_id not in seen_ids for item in recommendations)


def test_als_scores_are_descending(small_als) -> None:
    recommendations = small_als.recommend(2, top_k=4)
    scores = [item.score for item in recommendations]

    assert scores == sorted(scores, reverse=True)


def test_als_ranking_is_stable_across_calls(small_als) -> None:
    first = [
        (item.movie_id, item.score, item.rank) for item in small_als.recommend(2, 4)
    ]
    second = [
        (item.movie_id, item.score, item.rank) for item in small_als.recommend(2, 4)
    ]

    assert first == second


def test_als_unknown_user(small_als) -> None:
    outcome = small_als.recommend_with_details(999)

    assert outcome.recommendations == ()
    assert outcome.reason == "unknown_user"


def test_als_no_positive_history(small_recall_dataset) -> None:
    model = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=3, alpha=2.0),
    )
    model.fit()

    # User 4 has no Train interactions at all; the base class reports it first.
    outcome = model.recommend_with_details(4)

    assert outcome.recommendations == ()
    assert outcome.reason == "no_train_history"


def test_als_not_fitted_raises(small_recall_dataset) -> None:
    model = ALSRecommender(small_recall_dataset)

    with pytest.raises(ALSModelError, match="not fitted"):
        model.recommend(1)


def test_als_rejects_non_binary_matrix(small_recall_dataset) -> None:
    model = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=2),
    )
    scaled = small_recall_dataset.train_positive_matrix.copy()
    scaled.data = scaled.data * 5.0

    with pytest.raises(ALSModelError, match="binary"):
        model.fit(scaled)


def test_als_rejects_empty_matrix(small_recall_dataset) -> None:
    from scipy.sparse import csr_matrix

    model = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=2),
    )
    empty = csr_matrix(
        (small_recall_dataset.n_users, small_recall_dataset.n_items), dtype=np.float32
    )

    with pytest.raises(ALSModelError, match="no positive interactions"):
        model.fit(empty)


def test_als_similar_items_excludes_self(small_als) -> None:
    similar = small_als.similar_items(10, top_k=3)

    assert all(movie_id != 10 for movie_id, _score in similar)


def test_als_similar_items_cold_start_and_unknown(small_als) -> None:
    assert small_als.similar_items(40) == []
    assert small_als.similar_items(999) == []


def test_als_similar_items_limit(small_als) -> None:
    assert len(small_als.similar_items(10, top_k=1)) <= 1
    with pytest.raises(ValueError, match="top_k"):
        small_als.similar_items(10, top_k=0)


def test_als_recommend_batch(small_als) -> None:
    outcomes = small_als.recommend_batch([1, 2], top_k=2)

    assert set(outcomes) == {1, 2}
    assert all(len(outcome.recommendations) <= 2 for outcome in outcomes.values())


def test_als_save_and_load_roundtrip(small_als, small_recall_dataset, tmp_path) -> None:
    saved = small_als.save(tmp_path / "als")

    assert saved["factors"].is_file()
    assert saved["metadata"].is_file()

    loaded = ALSRecommender.load(tmp_path / "als", small_recall_dataset)

    assert np.array_equal(loaded._user_factors, small_als._user_factors)
    assert np.array_equal(loaded._item_factors, small_als._item_factors)
    assert [(item.movie_id, item.score) for item in loaded.recommend(1, 3)] == [
        (item.movie_id, item.score) for item in small_als.recommend(1, 3)
    ]


def test_als_load_missing_artifacts(tmp_path, small_recall_dataset) -> None:
    with pytest.raises(ALSModelError, match="missing"):
        ALSRecommender.load(tmp_path / "nothing", small_recall_dataset)


def test_als_save_without_fit(tmp_path, small_recall_dataset) -> None:
    model = ALSRecommender(small_recall_dataset)

    with pytest.raises(ALSModelError, match="not fitted"):
        model.save(tmp_path / "als")


def test_als_holdout_frames_do_not_affect_training(small_recall_dataset) -> None:
    """Fit ALS twice with different (irrelevant) holdout payloads; factors match."""
    from src.data.matrices import IdMapping
    from src.recall.data import dataset_from_frames

    original = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=4, iterations=5, alpha=2.0, random_state=7),
    )
    original.fit()

    mutated_history = small_recall_dataset.user_history.copy()
    mutated_history.loc[:, "rating"] = 1
    alternate = dataset_from_frames(
        user_mapping=IdMapping(
            "user",
            "test",
            tuple(int(value) for value in small_recall_dataset.user_ids),
        ),
        movie_mapping=IdMapping(
            "movie",
            "test",
            tuple(int(value) for value in small_recall_dataset.movie_ids),
        ),
        interaction=small_recall_dataset.train_interaction_matrix,
        positive=small_recall_dataset.train_positive_matrix,
        user_history=mutated_history,
    )
    second = ALSRecommender(
        alternate,
        config=ALSConfig(factors=4, iterations=5, alpha=2.0, random_state=7),
    )
    second.fit()

    assert np.array_equal(original._user_factors, second._user_factors)


def test_als_stats_contents(small_als) -> None:
    stats = small_als.stats()

    assert stats["algorithm"] == "als"
    assert stats["model_version"] == "implicit-als-0.7.3-cpu"
    assert stats["config"]["factors"] == 2
    assert stats["training"]["factors_finite"] is True


def test_als_real_dataset_training(recall_dataset) -> None:
    model = ALSRecommender(
        recall_dataset,
        config=ALSConfig(factors=16, iterations=5, alpha=40.0, random_state=42),
    )
    stats = model.fit()

    assert stats.user_factor_shape == (6_040, 16)
    assert stats.item_factor_shape == (3_706, 16)
    assert stats.trained_interactions == 469_250
    assert stats.factors_finite is True
    assert stats.items_without_train_positive == 241
    recommendations = model.recommend(1, top_k=10)
    assert len(recommendations) == 10
    assert all(item.score > 0 for item in recommendations)
