"""Real MovieLens recall, reporting, and reproducibility checks."""

from __future__ import annotations

import pandas as pd
from scipy.sparse import issparse

from src.recall.report import (
    SAMPLE_COLUMNS,
    SUMMARY_COLUMNS,
    build_markdown_report,
    build_summary_table,
)


def test_real_dataset_boundaries(recall_dataset) -> None:
    stats = recall_dataset.stats()

    assert stats["users"] == 6_040
    assert stats["items"] == 3_706
    assert stats["catalog_movies"] == 3_883
    assert stats["train_positives"] == 469_250
    assert stats["items_with_train_interaction"] == 3_667
    assert stats["items_without_train_interaction"] == 39
    assert stats["items_with_train_positive"] == 3_465
    assert stats["items_without_train_positive"] == 241


def test_popular_real_top_and_recommendations(
    popular_recommender, recall_dataset
) -> None:
    top = popular_recommender.top_items(10)
    scores = [score for _movie_id, score in top]
    assert scores == sorted(scores, reverse=True)
    assert top[0][0] == 2858

    recommendations = popular_recommender.recommend(1, top_k=10)
    seen = set(recall_dataset.interaction_indices(0).tolist())
    assert len(recommendations) == 10
    assert all(
        recall_dataset.movie_index(item.movie_id) not in seen
        for item in recommendations
    )


def test_itemcf_real_sparse_and_deterministic(item_cf_recommender) -> None:
    stats = item_cf_recommender.stats()
    assert issparse(item_cf_recommender.similarity)
    assert stats["similarity"]["symmetry_max_abs_diff"] == 0.0
    assert stats["similarity"]["diagonal_max_abs"] == 0.0
    assert stats["similarity"]["top_k_nnz"] <= 3_706 * 50

    first = item_cf_recommender.recommend(1, top_k=10)
    second = item_cf_recommender.recommend(1, top_k=10)
    assert [(item.movie_id, item.score) for item in first] == [
        (item.movie_id, item.score) for item in second
    ]


def test_usercf_real_neighbors_and_recommendations(
    user_cf_recommender, recall_dataset
) -> None:
    neighbors = user_cf_recommender.similar_users(1, top_k=10)
    assert len(neighbors) == 10
    assert all(neighbor.user_id != 1 for neighbor in neighbors)
    assert [neighbor.rank for neighbor in neighbors] == list(range(1, 11))

    recommendations = user_cf_recommender.recommend(1, top_k=10)
    seen = set(recall_dataset.interaction_indices(0).tolist())
    assert len(recommendations) == 10
    assert all(
        recall_dataset.movie_index(item.movie_id) not in seen
        for item in recommendations
    )


def test_real_three_algorithms_share_interface(recall_service, recall_dataset) -> None:
    for algorithm in ("popular", "item_cf", "user_cf"):
        recommendations = recall_service.recommend(
            algorithm, 1, top_k=5
        ).recommendations
        assert 1 <= len(recommendations) <= 5
        assert [item.rank for item in recommendations] == list(
            range(1, len(recommendations) + 1)
        )
        assert all(item.algorithm == algorithm for item in recommendations)
        assert all(
            item.movie_id in set(recall_dataset.movie_ids) for item in recommendations
        )


def test_test_only_movie_has_no_similarity(
    recall_dataset,
    popular_recommender,
    item_cf_recommender,
    config,
) -> None:
    train = pd.read_parquet(config.path("split_dir") / "train.parquet")
    test = pd.read_parquet(config.path("split_dir") / "test.parquet")
    pure_test_only = sorted(set(test.movie_id) - set(train.movie_id))
    assert pure_test_only

    for movie_id in pure_test_only[:3]:
        index = recall_dataset.movie_index(movie_id)
        assert index is not None
        assert popular_recommender.positive_users[index] == 0
        assert item_cf_recommender.similarity.getrow(index).nnz == 0
        assert item_cf_recommender.similar_items(movie_id) == []


def test_markdown_and_summary_from_real_outputs(recall_service, config) -> None:
    selected_users = [1, 2]
    request_rows: list[dict] = []
    sample_rows: list[dict] = []
    title_map = dict(
        zip(
            recall_service.dataset.movies["movie_id"].astype(int),
            recall_service.dataset.movies["title"].astype(str),
            strict=False,
        )
    )
    for algorithm in ("popular", "item_cf", "user_cf"):
        for user_id in selected_users:
            outcome = recall_service.recommend(algorithm, user_id, top_k=3)
            request_rows.append(
                {
                    "algorithm": algorithm,
                    "user_id": user_id,
                    "result_count": len(outcome.recommendations),
                    "candidate_count": outcome.candidate_count,
                    "neighbor_count": outcome.neighbor_count,
                    "runtime_ms": outcome.runtime_ms,
                    "reason": outcome.reason,
                }
            )
            for item in outcome.recommendations:
                sample_rows.append(
                    {
                        "algorithm": algorithm,
                        "user_id": item.user_id,
                        "movie_id": item.movie_id,
                        "title": title_map.get(item.movie_id, ""),
                        "score": item.score,
                        "rank": item.rank,
                        "runtime_ms": outcome.runtime_ms,
                        "candidate_count": outcome.candidate_count,
                        "neighbor_count": outcome.neighbor_count,
                    }
                )

    samples = pd.DataFrame(sample_rows, columns=SAMPLE_COLUMNS)
    summary = build_summary_table(request_rows, recall_service)
    model_stats = recall_service.model_stats()
    report = build_markdown_report(
        config=config,
        dataset_stats=recall_service.dataset.stats(),
        summary_table=summary,
        sample_table=samples,
        model_stats=model_stats,
        request_rows=request_rows,
        selected_users=selected_users,
        top_k=3,
        elapsed_seconds=1.0,
    )

    assert list(summary.columns) == SUMMARY_COLUMNS
    assert set(summary["algorithm"]) == {"popular", "item_cf", "user_cf"}
    assert (summary["users_requested"] == 2).all()
    assert "Batch 3 召回算法报告" in report
    assert "Popular" in report and "ItemCF" in report and "UserCF" in report
    assert "469,250" in report
    assert "Validation/Test" in report


def test_recall_results_are_reproducible(recall_service) -> None:
    first = recall_service.recommend("item_cf", 1, top_k=5)
    second = recall_service.recommend("item_cf", 1, top_k=5)

    assert [
        (item.movie_id, item.score, item.rank) for item in first.recommendations
    ] == [(item.movie_id, item.score, item.rank) for item in second.recommendations]
    assert first.candidate_count == second.candidate_count
