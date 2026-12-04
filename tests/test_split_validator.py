"""Leakage, matrix, mapping, and reconstruction validator tests."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.matrices import build_matrix_bundle
from src.data.split import SplitPolicy, build_positive_splits, split_ratings
from src.data.split_validator import (
    SplitLeakageError,
    assert_no_critical_failures,
    run_leakage_checks,
)


def _make_case(*, tied: bool = False, n_users: int = 5):
    rows = []
    for user_id in range(1, n_users + 1):
        for index in range(20):
            timestamp = 1_600_000_000 + ((index + 1) // 2 if tied else index)
            rows.append(
                {
                    "user_id": user_id,
                    "movie_id": 100 + index,
                    "rating": 5 if index % 2 == 0 else 3,
                    "timestamp": timestamp,
                }
            )
    ratings = pd.DataFrame(rows)
    policy = SplitPolicy(
        min_user_interactions=20,
        positive_rating_threshold=4,
        expected_total=len(ratings),
    )
    split = split_ratings(ratings, policy)
    positives = build_positive_splits(split, 4)
    matrices = build_matrix_bundle(
        all_ratings=ratings,
        train=split.train,
        train_positive=positives.train,
    )
    return ratings, split, positives, matrices


def _check(report, name):
    return next(check for check in report["checks"] if check["name"] == name)


def _validate(
    original,
    split,
    positives,
    matrices,
    *,
    train=None,
    train_matrix=None,
    train_positive_matrix=None,
    user_mapping=None,
    movie_mapping=None,
):
    return run_leakage_checks(
        original=original,
        train=split.train if train is None else train,
        validation=split.validation,
        test=split.test,
        train_positive=positives.train,
        validation_positive=positives.validation,
        test_positive=positives.test,
        train_matrix=(
            matrices.train_interaction_matrix if train_matrix is None else train_matrix
        ),
        train_positive_matrix=(
            matrices.train_positive_matrix
            if train_positive_matrix is None
            else train_positive_matrix
        ),
        user_mapping=(
            matrices.user_mapping.to_dict() if user_mapping is None else user_mapping
        ),
        movie_mapping=(
            matrices.movie_mapping.to_dict() if movie_mapping is None else movie_mapping
        ),
        threshold=split.policy.positive_rating_threshold,
    )


def test_valid_small_case_passes_all_critical_checks() -> None:
    original, split, positives, matrices = _make_case()

    report = _validate(original, split, positives, matrices)

    assert report["overall_status"] == "pass"
    assert report["critical_failures"] == []
    assert (
        _check(report, "exact_reconstruction_of_original_ratings")["status"] == "pass"
    )
    assert (
        _check(report, "train_matrix_contains_only_train_interactions")["status"]
        == "pass"
    )
    assert _check(report, "positive_matrix_is_train_positive_only")["status"] == "pass"


def test_boundary_ties_are_warned_not_failed() -> None:
    original, split, positives, matrices = _make_case(tied=True)

    report = _validate(original, split, positives, matrices)

    tie_check = _check(report, "same_timestamp_boundary_ties")
    assert tie_check["status"] == "warn"
    assert tie_check["actual"]["tie_breaker"] == "movie_id"
    assert report["overall_status"] == "pass"
    assert "same_timestamp_boundary_ties" in report["warnings"]


def test_cross_split_duplicate_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    train_with_holdout = pd.concat(
        [split.train, split.validation.iloc[[0]]], ignore_index=True
    )

    report = _validate(
        original,
        split,
        positives,
        matrices,
        train=train_with_holdout,
    )

    assert (
        _check(report, "no_duplicate_or_cross_split_interactions")["status"] == "fail"
    )
    assert report["overall_status"] == "fail"


def test_missing_record_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    truncated_train = split.train.iloc[:-1].copy()

    report = _validate(
        original,
        split,
        positives,
        matrices,
        train=truncated_train,
    )

    assert (
        _check(report, "exact_reconstruction_of_original_ratings")["status"] == "fail"
    )
    assert report["overall_status"] == "fail"


def test_validation_timestamp_before_train_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    bad_validation = split.validation.copy()
    bad_validation.loc[bad_validation.index[0], "timestamp"] = 1

    report = run_leakage_checks(
        original=original,
        train=split.train,
        validation=bad_validation,
        test=split.test,
        train_positive=positives.train,
        validation_positive=positives.validation,
        test_positive=positives.test,
        train_matrix=matrices.train_interaction_matrix,
        train_positive_matrix=matrices.train_positive_matrix,
        user_mapping=matrices.user_mapping.to_dict(),
        movie_mapping=matrices.movie_mapping.to_dict(),
        threshold=4,
    )

    assert (
        _check(report, "train_timestamp_not_after_validation_per_user")["status"]
        == "fail"
    )
    assert report["overall_status"] == "fail"


def test_holdout_cell_in_train_matrix_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    user_index = matrices.user_mapping.id_to_index
    movie_index = matrices.movie_mapping.id_to_index
    holdout = split.validation.iloc[0]
    tampered = matrices.train_interaction_matrix.tolil()
    tampered[
        user_index[int(holdout["user_id"])], movie_index[int(holdout["movie_id"])]
    ] = 1.0

    report = _validate(
        original,
        split,
        positives,
        matrices,
        train_matrix=tampered.tocsr(),
    )

    assert (
        _check(report, "train_matrix_contains_only_train_interactions")["status"]
        == "fail"
    )
    assert report["overall_status"] == "fail"


def test_nonpositive_cell_in_positive_matrix_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    negative = split.train.loc[split.train["rating"] < 4].iloc[0]
    user_index = matrices.user_mapping.id_to_index
    movie_index = matrices.movie_mapping.id_to_index
    tampered = matrices.train_positive_matrix.tolil()
    tampered[
        user_index[int(negative["user_id"])], movie_index[int(negative["movie_id"])]
    ] = 1.0

    report = _validate(
        original,
        split,
        positives,
        matrices,
        train_positive_matrix=tampered.tocsr(),
    )

    assert _check(report, "positive_matrix_is_train_positive_only")["status"] == "fail"
    assert report["overall_status"] == "fail"


def test_mapping_misalignment_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    bad_mapping = matrices.movie_mapping.to_dict()
    bad_mapping["index_to_id"][0], bad_mapping["index_to_id"][1] = (
        bad_mapping["index_to_id"][1],
        bad_mapping["index_to_id"][0],
    )

    report = _validate(
        original,
        split,
        positives,
        matrices,
        movie_mapping=bad_mapping,
    )

    assert _check(report, "id_mappings_roundtrip_and_matrix_shape")["status"] == "fail"
    assert (
        "movie_roundtrip_errors"
        in _check(report, "id_mappings_roundtrip_and_matrix_shape")["actual"]
    )


def test_unsorted_split_is_detected() -> None:
    original, split, positives, matrices = _make_case()
    shuffled_train = split.train.sample(frac=1.0, random_state=7).reset_index(drop=True)

    report = _validate(
        original,
        split,
        positives,
        matrices,
        train=shuffled_train,
    )

    assert _check(report, "deterministic_timestamp_ordering")["status"] == "fail"
    assert report["overall_status"] == "fail"


def test_assert_no_critical_failures_raises_for_failure() -> None:
    original, split, positives, matrices = _make_case()
    report = _validate(
        original,
        split,
        positives,
        matrices,
        train=split.train.iloc[:-1].copy(),
    )

    with pytest.raises(SplitLeakageError, match="Critical split checks failed"):
        assert_no_critical_failures(report)


def test_assert_no_critical_failures_accepts_valid_report() -> None:
    original, split, positives, matrices = _make_case()
    report = _validate(original, split, positives, matrices)

    assert_no_critical_failures(report)


def test_real_leakage_report_passes(leakage_report) -> None:
    assert leakage_report["overall_status"] == "pass"
    assert leakage_report["critical_failures"] == []
    assert (
        _check(leakage_report, "no_duplicate_or_cross_split_interactions")["status"]
        == "pass"
    )
    assert _check(leakage_report, "matrices_match_train_parquet")["status"] == "pass"
    assert _check(leakage_report, "same_timestamp_boundary_ties")["status"] == "warn"
    assert leakage_report["boundary_ties"]["train_validation"]["tie_users"] == 3_045
    assert leakage_report["boundary_ties"]["validation_test"]["tie_users"] == 2_860
