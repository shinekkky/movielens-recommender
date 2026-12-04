"""Ranking-candidate evaluation adapters and metric completeness."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.evaluation.recall_evaluator import EvaluationConfig, RecallEvaluator
from src.evaluation.report import evaluation_frame, user_segment_frame
from src.ranking.evaluation import (
    candidate_pool_recall,
    evaluate_lists,
    group_candidates,
    lists_from_rank,
    lists_from_score,
    ranker_lists,
)
from src.ranking.feature_schema import FEATURE_NAMES, FEATURE_VERSION
from src.ranking.lr_ranker import LRRanker
from src.recall.data import dataset_from_frames


def _dataset():
    user_mapping = IdMapping("user", "test", (1, 2))
    movie_mapping = IdMapping("movie", "test", (10, 20, 30, 40))
    interaction = csr_matrix(
        (np.ones(4, dtype=np.float32), ([0, 0, 1, 1], [0, 1, 0, 2])),
        shape=(2, 4),
    )
    positive = csr_matrix(
        (np.ones(3, dtype=np.float32), ([0, 1, 1], [0, 0, 2])),
        shape=(2, 4),
    )
    history = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "movie_id": [10, 20, 10, 30],
            "rating": [5, 4, 5, 5],
            "timestamp": [1, 2, 1, 2],
            "is_positive": [True, True, True, True],
            "split": ["train"] * 4,
        }
    )
    return dataset_from_frames(
        user_mapping=user_mapping,
        movie_mapping=movie_mapping,
        interaction=interaction,
        positive=positive,
        user_history=history,
        movies=pd.DataFrame({"movie_id": [10, 20, 30, 40]}),
    )


def _evaluator(tmp_path: Path) -> RecallEvaluator:
    validation = pd.DataFrame(
        {
            "user_id": [1, 1, 2, 2],
            "movie_id": [20, 40, 30, 40],
            "rating": [5, 5, 5, 4],
        }
    )
    path = tmp_path / "validation.parquet"
    validation.to_parquet(path, index=False)
    return RecallEvaluator(
        _dataset(),
        EvaluationConfig(
            k_list=(10, 20),
            min_validation_positives=1,
            segment_edges=(1, 2),
            segment_labels=("short", "medium", "long"),
        ),
        path,
        positive_threshold=4,
    )


def _candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "user_id": 1,
                "movie_id": 20,
                "popular_rank": 1,
                "item_cf_rank": np.nan,
                "weighted_fusion_score": 0.9,
            },
            {
                "user_id": 1,
                "movie_id": 40,
                "popular_rank": 2,
                "item_cf_rank": np.nan,
                "weighted_fusion_score": 0.8,
            },
            {
                "user_id": 1,
                "movie_id": 30,
                "popular_rank": 3,
                "item_cf_rank": 1,
                "weighted_fusion_score": 0.7,
            },
            {
                "user_id": 2,
                "movie_id": 30,
                "popular_rank": 1,
                "item_cf_rank": 1,
                "weighted_fusion_score": 0.9,
            },
            {
                "user_id": 2,
                "movie_id": 20,
                "popular_rank": 2,
                "item_cf_rank": np.nan,
                "weighted_fusion_score": 0.4,
            },
        ]
    )


def test_group_candidates() -> None:
    groups = group_candidates(_candidates())

    assert set(groups) == {1, 2}
    assert len(groups[1]) == 3


def test_lists_from_rank_and_score() -> None:
    groups = group_candidates(_candidates())
    by_rank = lists_from_rank(groups, "popular_rank", top_k=2, user_ids=[1, 2])
    by_score = lists_from_score(
        groups, "weighted_fusion_score", top_k=2, user_ids=[1, 2]
    )

    assert by_rank[1] == [20, 40]
    assert by_rank[2] == [30, 20]
    assert by_score[1] == [20, 40]
    assert by_score[2] == [30, 20]


def test_candidate_pool_recall(tmp_path: Path) -> None:
    groups = group_candidates(_candidates())
    evaluator = _evaluator(tmp_path)
    result = candidate_pool_recall(
        groups=groups,
        relevant=evaluator.relevant,
        user_ids=[1, 2, 3],
    )

    # user1 rel {20,40}: both present; user2 rel {30,40}: 30 present;
    # user3 has no relevant set, so it is not part of the denominator.
    assert result["mean_candidate_pool_recall"] == pytest.approx((1.0 + 0.5) / 2)
    assert result["evaluated_users"] == 2
    assert result["users_without_candidates"] == 0


def test_ranker_lists_scores_every_candidate(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    train_features = pd.DataFrame(
        rng.normal(size=(100, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )
    labels = pd.Series((rng.normal(size=100) > 0).astype(int))
    ranker = LRRanker(feature_version=FEATURE_VERSION, random_seed=42).fit(
        train_features, labels
    )

    candidates = _candidates()
    for feature in FEATURE_NAMES:
        candidates[feature] = rng.normal(size=len(candidates))
    lists = ranker_lists(ranker, candidates, top_k=2, user_ids=[1, 2])

    assert set(lists) == {1, 2}
    assert all(len(values) <= 2 for values in lists.values())


def test_evaluate_lists_returns_complete_k_metrics(tmp_path: Path) -> None:
    evaluator = _evaluator(tmp_path)
    groups = group_candidates(_candidates())
    lists = lists_from_rank(groups, "popular_rank", top_k=2, user_ids=[1, 2])

    summary = evaluate_lists(evaluator, lists, "candidate", user_ids=[1, 2])
    frame = evaluation_frame({"candidate": summary})
    segments = user_segment_frame({"candidate": summary})

    assert set(summary.metrics_by_k) == {10, 20}
    assert set(frame["k"]) == {10, 20}
    for column in ("recall", "precision", "ndcg", "hit_rate", "coverage"):
        assert column in frame.columns
        assert frame[column].notna().all()
    assert set(segments.columns) >= {"algorithm", "segment", "k", "recall"}


def test_evaluate_lists_empty_candidates(tmp_path: Path) -> None:
    evaluator = _evaluator(tmp_path)
    lists = {1: [], 2: []}

    summary = evaluate_lists(evaluator, lists, "empty", user_ids=[1, 2])

    assert summary.metrics_by_k[10]["recall"] == 0.0
    assert summary.metrics_by_k[20]["hit_rate"] == 0.0
