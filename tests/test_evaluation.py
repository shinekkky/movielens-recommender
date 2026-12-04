"""Recall evaluator tests with small hand-built validation data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.matrices import IdMapping
from src.evaluation.recall_evaluator import (
    EvaluationConfig,
    EvaluationError,
    RecallEvaluator,
    _universe_size,
)
from src.recall.data import dataset_from_frames


@pytest.fixture
def eval_dataset() -> object:
    """Users 1/2 have train positives; user 3 has only negative interactions."""
    user_ids = (1, 2, 3)
    movie_ids = (10, 20, 30)
    interaction = csr_matrix(
        (
            np.ones(5, dtype=np.float32),
            ([0, 0, 0, 1, 2], [0, 1, 2, 0, 1]),
        ),
        shape=(3, 3),
    )
    positive = csr_matrix(
        (np.ones(3, dtype=np.float32), ([0, 0, 1], [0, 1, 0])),
        shape=(3, 3),
    )
    history = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 3, 3],
            "movie_id": [10, 20, 30, 10, 20, 30],
            "rating": [5, 4, 2, 5, 2, 3],
            "timestamp": [1, 2, 3, 1, 1, 2],
            "is_positive": [True, True, False, True, False, False],
            "split": ["train"] * 6,
        }
    )
    movies = pd.DataFrame({"movie_id": list(movie_ids), "title": ["a", "b", "c"]})
    return dataset_from_frames(
        user_mapping=IdMapping("user", "test", user_ids),
        movie_mapping=IdMapping("movie", "test", movie_ids),
        interaction=interaction,
        positive=positive,
        user_history=history,
        movies=movies,
    )


@pytest.fixture
def validation_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": [1, 1, 2, 3, 3, 1, 2],
            "movie_id": [20, 99, 20, 10, 30, 10, 99],
            "rating": [5, 5, 5, 5, 5, 4, 5],
        }
    )


@pytest.fixture
def evaluator(eval_dataset, validation_frame, tmp_path: Path) -> RecallEvaluator:
    path = tmp_path / "validation.parquet"
    validation_frame.to_parquet(path, index=False)
    config = EvaluationConfig(
        k_list=(2,),
        min_validation_positives=1,
        coverage_universe="train_positive_items",
        segment_edges=(2, 4),
        segment_labels=("short", "medium", "long"),
    )
    return RecallEvaluator(eval_dataset, config, path, positive_threshold=4)


def _constant_recommend(items: list[int]):
    def _fn(user_id: int, k: int) -> list[int]:
        return items[:k]

    return _fn


def test_evaluator_builds_relevant_sets(evaluator) -> None:
    assert evaluator.relevant[1] == {10, 20}
    assert evaluator.relevant[2] == {20}
    assert evaluator.relevant[3] == {10, 30}
    assert evaluator.excluded == {}


def test_evaluator_user_accounting(evaluator, validation_frame) -> None:
    assert evaluator.total_validation_users == 3
    assert evaluator.unmapped_relevant_records == 2
    assert len(evaluator.relevant) == 3
    assert len(evaluator.excluded) == 0


def test_evaluator_unmapped_relevant_records_counted(
    eval_dataset, validation_frame, tmp_path: Path
) -> None:
    path = tmp_path / "validation.parquet"
    validation_frame.to_parquet(path, index=False)
    config = EvaluationConfig(k_list=(2,), min_validation_positives=1)
    evaluator = RecallEvaluator(eval_dataset, config, path, positive_threshold=4)

    assert evaluator.unmapped_relevant_records == 2
    assert 99 not in set(evaluator.dataset.movie_ids.tolist())


def test_evaluator_respects_min_positives(
    eval_dataset, validation_frame, tmp_path: Path
) -> None:
    path = tmp_path / "validation.parquet"
    validation_frame.to_parquet(path, index=False)
    config = EvaluationConfig(k_list=(2,), min_validation_positives=2)
    evaluator = RecallEvaluator(eval_dataset, config, path, positive_threshold=4)

    assert set(evaluator.relevant) == {1, 3}
    assert evaluator.excluded[2] == "fewer_than_2_mapped_positives"


def test_evaluate_computes_hand_metrics(evaluator) -> None:
    summary = evaluator.evaluate("constant", _constant_recommend([20, 10, 30]))

    metrics = summary.metrics_by_k[2]
    # user 1 rel {10,20}: hits 2 -> recall 1.0, precision 1.0
    # user 2 rel {20}:    hits 1 -> recall 1.0, precision 0.5
    # user 3 rel {10,30}: hits 1 -> recall 0.5, precision 0.5
    assert metrics["recall"] == pytest.approx((1.0 + 1.0 + 0.5) / 3)
    assert metrics["precision"] == pytest.approx((1.0 + 0.5 + 0.5) / 3)
    assert metrics["hit_rate"] == pytest.approx(1.0)
    assert metrics["evaluated_users"] == 3


def test_evaluate_handles_missing_hits(evaluator) -> None:
    summary = evaluator.evaluate("miss", _constant_recommend([30]))

    metrics = summary.metrics_by_k[2]
    # only user 3 (rel {10,30}) hits movie 30
    assert metrics["recall"] == pytest.approx(0.5 / 3)
    assert metrics["hit_rate"] == pytest.approx(1 / 3)


def test_evaluate_dedupes_recommended(evaluator) -> None:
    summary = evaluator.evaluate("dupes", _constant_recommend([20, 20, 20]))

    rows = summary.user_rows
    assert all(row["n_recommended"] == 1 for row in rows)


def test_evaluate_coverage_uses_supported_universe(evaluator, eval_dataset) -> None:
    summary = evaluator.evaluate("coverage", _constant_recommend([20, 30, 10]))

    assert summary.accounting["universe"] == "train_positive_items"
    assert summary.accounting["universe_size"] == _universe_size(
        eval_dataset, "train_positive_items"
    )
    assert summary.accounting["universe_size"] == 2
    assert summary.coverage[2] == pytest.approx(1.0)


def test_universe_options(eval_dataset) -> None:
    assert _universe_size(eval_dataset, "train_positive_items") == 2
    assert _universe_size(eval_dataset, "train_interaction_items") == 3
    assert _universe_size(eval_dataset, "rated_items") == 3
    with pytest.raises(EvaluationError, match="Unknown coverage universe"):
        _universe_size(eval_dataset, "bogus")


def test_segments_use_train_history_only(evaluator) -> None:
    # user 1 has 2 train positives -> medium ([2,4)); user 2 has 1 -> short (<2)
    assert evaluator.segment_of(1) == "medium"
    assert evaluator.segment_of(2) == "short"


def test_segment_metrics_grouped(evaluator) -> None:
    summary = evaluator.evaluate("segments", _constant_recommend([20, 10]))

    segments = summary.segment_metrics[2]
    assert set(segments) == {"short", "medium"}
    assert segments["medium"]["evaluated_users"] == 1
    assert segments["short"]["evaluated_users"] == 2


def test_evaluate_rejects_unknown_user_subset(evaluator) -> None:
    with pytest.raises(EvaluationError, match="without relevant sets"):
        evaluator.evaluate("bad", _constant_recommend([10]), user_ids=[3, 999])


def test_evaluate_user_subset_restricted(evaluator) -> None:
    summary = evaluator.evaluate("subset", _constant_recommend([20, 10]), user_ids=[1])

    assert summary.accounting["evaluated_users"] == 1
    assert summary.metrics_by_k[2]["evaluated_users"] == 1


def test_user_rows_include_train_counts(evaluator) -> None:
    summary = evaluator.evaluate("rows", _constant_recommend([20, 10]))

    row = summary.user_rows[0]
    assert row["algorithm"] == "rows"
    assert row["train_positive_count"] in {0, 1, 2}
    assert row["segment"] in {"short", "medium"}


def test_evaluation_config_validation(eval_dataset) -> None:
    with pytest.raises(EvaluationError, match="k_list"):
        EvaluationConfig(k_list=()).validate(eval_dataset)
    with pytest.raises(EvaluationError, match="k_list"):
        EvaluationConfig(k_list=(0,)).validate(eval_dataset)
    with pytest.raises(EvaluationError, match="min_validation_positives"):
        EvaluationConfig(min_validation_positives=0).validate(eval_dataset)
    with pytest.raises(EvaluationError, match="coverage_universe"):
        EvaluationConfig(coverage_universe="bogus").validate(eval_dataset)
    with pytest.raises(EvaluationError, match="segment_labels"):
        EvaluationConfig(segment_edges=(1, 2), segment_labels=("a", "b")).validate(
            eval_dataset
        )
    with pytest.raises(EvaluationError, match="segment_edges"):
        EvaluationConfig(segment_edges=(0, 5)).validate(eval_dataset)


def test_evaluator_requires_mapped_validation_columns(
    eval_dataset, tmp_path: Path
) -> None:
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"user_id": [1], "movie_id": [10]}).to_parquet(path, index=False)

    with pytest.raises(EvaluationError, match="rating"):
        RecallEvaluator(
            eval_dataset,
            EvaluationConfig(k_list=(1,)),
            path,
            positive_threshold=4,
        )


def test_holdout_mutation_does_not_change_relevant_sets(
    eval_dataset, validation_frame, tmp_path: Path
) -> None:
    path_a = tmp_path / "a.parquet"
    path_b = tmp_path / "b.parquet"
    validation_frame.to_parquet(path_a, index=False)
    mutated = validation_frame.copy()
    mutated.loc[:, "rating"] = 1
    mutated.loc[mutated["movie_id"] == 20, "movie_id"] = 30
    mutated.to_parquet(path_b, index=False)

    baseline = RecallEvaluator(
        eval_dataset, EvaluationConfig(k_list=(1,)), path_a, positive_threshold=4
    )
    other = RecallEvaluator(
        eval_dataset, EvaluationConfig(k_list=(1,)), path_b, positive_threshold=4
    )

    assert baseline.relevant != other.relevant
    # The evaluator consumes the frame it is given; the model input (dataset)
    # remains untouched, so train history and segments are identical.
    assert baseline.segment_of(1) == other.segment_of(1)
    assert baseline.user_positive_counts == other.user_positive_counts


def test_real_evaluator_accounts_all_validation_users(
    recall_dataset, config, tmp_path
) -> None:
    evaluator = RecallEvaluator(
        recall_dataset,
        EvaluationConfig.from_mapping(config["evaluation"]),
        config.path("split_dir") / "validation.parquet",
        positive_threshold=int(config["split"]["positive_rating_threshold"]),
    )

    assert evaluator.total_validation_users == 6_040
    assert len(evaluator.relevant) + len(evaluator.excluded) == 6_040
    # Every validation positive is a real rating on a mapped movie; cold-start
    # exclusions come from users with no positives, not unmapped records.
    assert evaluator.unmapped_relevant_records == 0
    assert evaluator.total_validation_positives == 53_006
    assert set(evaluator.excluded.values()) == {"no_mapped_validation_positives"}
