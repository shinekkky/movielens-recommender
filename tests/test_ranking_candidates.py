"""Candidate generation and source-feature tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.ranking.candidates import build_candidates, build_source_recommenders
from src.ranking.config import RankingConfig
from src.ranking.feature_schema import CANDIDATE_GENERATION_VERSION
from src.utils.config import load_config


@pytest.fixture
def base_and_sources(small_recall_dataset):
    base_config = load_config()
    ranking_config = RankingConfig(
        top_k=5,
        per_source_candidates=10,
        random_seed=42,
    )
    sources = build_source_recommenders(
        small_recall_dataset, base_config, ranking_config
    )
    return base_config, ranking_config, sources


def _build(base_and_sources, small_recall_dataset, labels=None):
    base_config, ranking_config, sources = base_and_sources
    return build_candidates(
        dataset=small_recall_dataset,
        source_recommenders=sources,
        user_ids=[1, 2],
        ranking_config=ranking_config,
        base_config=base_config,
        labels=labels,
        window_id="test-window",
    )


def test_candidates_have_all_source_and_fusion_fields(
    base_and_sources, small_recall_dataset
) -> None:
    result = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})
    frame = result.candidates

    assert not frame.empty
    for column in (
        "popular_rank",
        "item_cf_rank",
        "user_cf_rank",
        "als_rank",
        "popular_score",
        "weighted_fusion_score",
        "rrf_fusion_score",
        "recall_source_count",
        "recall_sources",
        "candidate_generation_version",
        "label",
    ):
        assert column in frame.columns
    assert frame["candidate_id"].str.contains(":").all()
    assert set(frame["window_id"]) == {"test-window"}
    assert set(frame["candidate_generation_version"]) == {CANDIDATE_GENERATION_VERSION}


def test_candidates_are_unique_per_user_item(
    base_and_sources, small_recall_dataset
) -> None:
    result = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})
    pairs = list(zip(result.candidates.user_id, result.candidates.movie_id))

    assert len(pairs) == len(set(pairs))


def test_labels_are_derived_from_provided_label_sets(
    base_and_sources, small_recall_dataset
) -> None:
    unlabeled = _build(base_and_sources, small_recall_dataset, labels=None)
    user1_movie = int(
        unlabeled.candidates.loc[unlabeled.candidates.user_id == 1, "movie_id"].iloc[0]
    )
    user2_movie = int(
        unlabeled.candidates.loc[unlabeled.candidates.user_id == 2, "movie_id"].iloc[0]
    )
    result = _build(
        base_and_sources,
        small_recall_dataset,
        labels={1: {user1_movie}, 2: {user2_movie}},
    )
    frame = result.candidates

    user1 = frame.loc[frame.user_id == 1]
    user2 = frame.loc[frame.user_id == 2]
    assert int(user1.loc[user1.movie_id == user1_movie, "label"].iloc[0]) == 1
    assert int(user2.loc[user2.movie_id == user2_movie, "label"].iloc[0]) == 1
    assert set(frame["label"].unique()).issubset({0, 1})


def test_candidates_exclude_seen_items(base_and_sources, small_recall_dataset) -> None:
    result = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})

    user1_movies = set(
        result.candidates.loc[result.candidates.user_id == 1, "movie_id"]
    )
    assert user1_movies.isdisjoint({10, 20, 40})


def test_candidate_stats_include_all_queried_users(
    base_and_sources, small_recall_dataset
) -> None:
    result = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})
    stats = result.stats

    assert stats["users_queried"] == 2
    assert stats["users_with_candidates"] == 2
    assert stats["unique_candidates"] == len(result.candidates)
    assert stats["source_candidate_counts"]["popular"] >= 0
    assert "mean" in stats["candidate_count_summary"]
    assert stats["positive_candidate_count"] >= 1


def test_empty_user_list(base_and_sources, small_recall_dataset) -> None:
    base_config, ranking_config, sources = base_and_sources
    result = build_candidates(
        dataset=small_recall_dataset,
        source_recommenders=sources,
        user_ids=[],
        ranking_config=ranking_config,
        base_config=base_config,
        labels={},
        window_id="empty",
    )

    assert result.candidates.empty
    assert result.stats["users_queried"] == 0


def test_labels_none_removes_label_column(
    base_and_sources, small_recall_dataset
) -> None:
    result = _build(base_and_sources, small_recall_dataset, labels=None)

    assert "label" not in result.candidates.columns


def test_candidate_generation_repeatable(
    base_and_sources, small_recall_dataset
) -> None:
    first = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})
    second = _build(base_and_sources, small_recall_dataset, labels={1: {30}, 2: {10}})

    pd.testing.assert_frame_equal(
        first.candidates.reset_index(drop=True),
        second.candidates.reset_index(drop=True),
    )
