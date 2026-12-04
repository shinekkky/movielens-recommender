"""Weighted and RRF fusion tests on small hand-controlled matrices."""

from __future__ import annotations

import pytest

from src.recall.als import ALSConfig, ALSRecommender
from src.recall.fusion import (
    FusionConfigError,
    FusionSourceResult,
    RRFFusionRecommender,
    WeightedFusionRecommender,
    fuse_rrf,
    fuse_weighted,
    validate_fusion_weights,
)
from src.recall.item_cf import ItemCFRecommender
from src.recall.popular import PopularRecommender
from src.recall.user_cf import UserCFRecommender


@pytest.fixture
def fusion_sources(small_recall_dataset):
    als = ALSRecommender(
        small_recall_dataset,
        config=ALSConfig(factors=2, iterations=4, alpha=2.0, random_state=42),
    )
    als.fit()
    return {
        "popular": PopularRecommender(small_recall_dataset),
        "item_cf": ItemCFRecommender(small_recall_dataset),
        "user_cf": UserCFRecommender(small_recall_dataset),
        "als": als,
    }


def _weights(**overrides) -> dict[str, float]:
    values = {"popular": 0.25, "item_cf": 0.25, "user_cf": 0.25, "als": 0.25}
    values.update(overrides)
    return values


def test_weight_validation_rejects_unknown_and_missing() -> None:
    with pytest.raises(FusionConfigError, match="Unknown"):
        validate_fusion_weights(_weights(extra=1.0))
    with pytest.raises(FusionConfigError, match="Missing"):
        validate_fusion_weights({"popular": 1.0})


@pytest.mark.parametrize("value", [-0.5, float("nan"), float("inf")])
def test_weight_validation_rejects_invalid_values(value: float) -> None:
    with pytest.raises(FusionConfigError, match="non-negative"):
        validate_fusion_weights(_weights(popular=value))


def test_weight_validation_rejects_zero_sum() -> None:
    with pytest.raises(FusionConfigError, match="positive value"):
        validate_fusion_weights(
            _weights(popular=0.0, item_cf=0.0, user_cf=0.0, als=0.0)
        )


def test_weighted_fusion_normalizes_weights(
    small_recall_dataset, fusion_sources
) -> None:
    model = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(popular=1.0, item_cf=3.0, user_cf=1.0, als=3.0),
    )

    assert model.normalized_weights["popular"] == pytest.approx(1 / 8)
    assert model.normalized_weights["item_cf"] == pytest.approx(3 / 8)


def test_weighted_fusion_records_metadata(small_recall_dataset, fusion_sources) -> None:
    model = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )
    outcome = model.recommend_with_details(1, top_k=5)

    assert outcome.reason is None
    assert outcome.recommendations
    top = outcome.recommendations[0]
    assert "recall_sources" in top.metadata
    assert "source_ranks" in top.metadata
    assert "source_scores" in top.metadata
    assert set(top.metadata["model_versions"]) == set(top.metadata["recall_sources"])


def test_weighted_fusion_is_scale_invariant(
    small_recall_dataset, fusion_sources
) -> None:
    baseline = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )
    scaled_popular = PopularRecommender(small_recall_dataset)
    scaled_popular.positive_users = scaled_popular.positive_users * 1000.0
    scaled_sources = dict(fusion_sources)
    scaled_sources["popular"] = scaled_popular
    scaled = WeightedFusionRecommender(
        small_recall_dataset,
        scaled_sources,
        weights=_weights(),
        per_source_candidates=10,
    )

    base_ids = [item.movie_id for item in baseline.recommend(2, top_k=5)]
    scaled_ids = [item.movie_id for item in scaled.recommend(2, top_k=5)]

    assert base_ids == scaled_ids


def test_rrf_hand_computation(small_recall_dataset, fusion_sources) -> None:
    model = RRFFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        rrf_constant=0.0,
        per_source_candidates=10,
    )
    outcome = model.recommend_with_details(2, top_k=3)

    assert outcome.recommendations
    for item in outcome.recommendations:
        expected = sum(
            1.0 / item.metadata["source_ranks"][source]
            for source in item.metadata["recall_sources"]
        )
        assert item.score == pytest.approx(expected)


def test_rrf_constant_changes_scores(small_recall_dataset, fusion_sources) -> None:
    small_c = RRFFusionRecommender(
        small_recall_dataset, fusion_sources, rrf_constant=0.0, per_source_candidates=10
    )
    large_c = RRFFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        rrf_constant=60.0,
        per_source_candidates=10,
    )

    small_scores = {item.movie_id: item.score for item in small_c.recommend(1, top_k=3)}
    large_scores = {item.movie_id: item.score for item in large_c.recommend(1, top_k=3)}

    shared = set(small_scores) & set(large_scores)
    assert shared
    assert all(small_scores[movie_id] > large_scores[movie_id] for movie_id in shared)


@pytest.mark.parametrize("constant", [-1.0, float("nan")])
def test_rrf_constant_validation(
    small_recall_dataset, fusion_sources, constant: float
) -> None:
    with pytest.raises(FusionConfigError, match="RRF constant"):
        RRFFusionRecommender(
            small_recall_dataset, fusion_sources, rrf_constant=constant
        )


def test_fusion_deduplicates_across_sources(
    small_recall_dataset, fusion_sources
) -> None:
    model = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )
    outcome = model.recommend_with_details(1, top_k=10)

    movie_ids = [item.movie_id for item in outcome.recommendations]
    assert len(movie_ids) == len(set(movie_ids))
    assert outcome.candidate_count >= len(movie_ids)


def test_fusion_excludes_seen(small_recall_dataset, fusion_sources) -> None:
    model = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )
    seen = {
        int(small_recall_dataset.movie_ids[index])
        for index in small_recall_dataset.interaction_indices(0)
    }
    outcome = model.recommend_with_details(1, top_k=10)

    assert all(item.movie_id not in seen for item in outcome.recommendations)


def test_fusion_skips_empty_source_but_keeps_others(
    small_recall_dataset,
) -> None:
    popular = PopularRecommender(small_recall_dataset)
    popular_results = FusionSourceResult(
        source="popular",
        recommendations=tuple(popular.recommend(2, top_k=5)),
        reason=None,
    )
    empty_results = (
        popular_results,
        FusionSourceResult("item_cf", (), "no_positive_history"),
        FusionSourceResult("user_cf", (), "no_similar_neighbors"),
        FusionSourceResult("als", (), "no_positive_history"),
    )
    fused = fuse_weighted(
        small_recall_dataset,
        empty_results,
        2,
        5,
        normalized_weights=_weights(),
    )
    rrf_fused = fuse_rrf(
        small_recall_dataset,
        empty_results,
        2,
        5,
        rrf_constant=60.0,
    )

    assert fused.recommendations
    assert fused.reason is None
    assert all(
        "popular" in item.metadata["recall_sources"] for item in fused.recommendations
    )
    assert rrf_fused.recommendations


def test_fusion_all_sources_empty(small_recall_dataset, fusion_sources) -> None:
    model = RRFFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        rrf_constant=1.0,
        per_source_candidates=10,
    )

    outcome = model.recommend_with_details(999)

    assert outcome.recommendations == ()
    assert outcome.reason == "unknown_user"


def test_fusion_missing_sources_rejected(small_recall_dataset) -> None:
    with pytest.raises(FusionConfigError, match="missing"):
        WeightedFusionRecommender(
            small_recall_dataset,
            {"popular": PopularRecommender(small_recall_dataset)},
            weights=_weights(),
        )


def test_fusion_unknown_source_rejected(small_recall_dataset, fusion_sources) -> None:
    extended = dict(fusion_sources)
    extended["bogus"] = fusion_sources["popular"]

    with pytest.raises(FusionConfigError, match="unknown"):
        RRFFusionRecommender(small_recall_dataset, extended, rrf_constant=1.0)


def test_fusion_invalid_per_source_candidates(
    small_recall_dataset,
    fusion_sources,
) -> None:
    with pytest.raises(FusionConfigError, match="per_source_candidates"):
        WeightedFusionRecommender(
            small_recall_dataset,
            fusion_sources,
            weights=_weights(),
            per_source_candidates=0,
        )


def test_fusion_unknown_user_and_no_history(
    small_recall_dataset, fusion_sources
) -> None:
    weighted = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )

    assert weighted.recommend_with_details(999).reason == "unknown_user"
    assert weighted.recommend_with_details(4).reason == "no_train_history"


def test_fuse_functions_match_recommender_results(
    small_recall_dataset,
    fusion_sources,
) -> None:
    weighted = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )
    source_results = weighted._collect_sources(2)

    direct = weighted.recommend(2, top_k=3)
    cached = fuse_weighted(
        small_recall_dataset,
        source_results,
        2,
        3,
        normalized_weights=weighted.normalized_weights,
    )

    assert [item.movie_id for item in cached.recommendations] == [
        item.movie_id for item in direct
    ]


def test_fusion_is_reproducible(small_recall_dataset, fusion_sources) -> None:
    model = RRFFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        rrf_constant=60.0,
        per_source_candidates=10,
    )

    first = model.recommend(2, top_k=3)
    second = model.recommend(2, top_k=3)

    assert [(item.movie_id, item.score, item.rank) for item in first] == [
        (item.movie_id, item.score, item.rank) for item in second
    ]


def test_fusion_scores_descending(small_recall_dataset, fusion_sources) -> None:
    model = WeightedFusionRecommender(
        small_recall_dataset,
        fusion_sources,
        weights=_weights(),
        per_source_candidates=10,
    )

    scores = [item.score for item in model.recommend(2, top_k=5)]

    assert scores == sorted(scores, reverse=True)
