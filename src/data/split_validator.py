"""Independent leakage and consistency checks for Batch 2 split artifacts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

CRITICAL_SEVERITY = "error"
KEY_COLUMNS = ["user_id", "movie_id", "timestamp", "rating"]


class SplitLeakageError(RuntimeError):
    """Raised when a critical leakage or consistency check fails."""


def _check(
    name: str,
    *,
    status: str,
    severity: str,
    expected: Any,
    actual: Any,
    details: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "severity": severity,
        "expected": expected,
        "actual": actual,
        "details": details,
    }


def _mapping_parts(mapping: dict[str, Any]) -> tuple[dict[int, int], list[int]]:
    id_to_index = {
        int(key): int(value) for key, value in mapping["id_to_index"].items()
    }
    index_to_id = [int(value) for value in mapping["index_to_id"]]
    return id_to_index, index_to_id


def _concat_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    return pd.concat([train, validation, test], ignore_index=True)


def _overlap_count(left: pd.DataFrame, right: pd.DataFrame) -> int:
    merged = left.loc[:, ["user_id", "movie_id"]].merge(
        right.loc[:, ["user_id", "movie_id"]],
        on=["user_id", "movie_id"],
        how="inner",
    )
    return len(merged)


def _temporal_violation_count(left: pd.DataFrame, right: pd.DataFrame) -> int:
    left_max = left.groupby("user_id", sort=False)["timestamp"].max()
    right_min = right.groupby("user_id", sort=False)["timestamp"].min()
    common = left_max.index.union(right_min.index)
    left_aligned = left_max.reindex(common).fillna(-1)
    right_aligned = right_min.reindex(common).fillna(-1)
    return int((left_aligned > right_aligned).sum())


def _matrix_coordinates(
    frame: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
) -> tuple[np.ndarray, np.ndarray, int]:
    users = frame["user_id"].map(user_to_index)
    movies = frame["movie_id"].map(movie_to_index)
    unknown = int(users.isna().sum() + movies.isna().sum())
    return (
        users.to_numpy(dtype=np.int32),
        movies.to_numpy(dtype=np.int32),
        unknown,
    )


def _expected_csr(
    frame: pd.DataFrame,
    user_to_index: dict[int, int],
    movie_to_index: dict[int, int],
    shape: tuple[int, int],
) -> csr_matrix:
    rows, cols, unknown = _matrix_coordinates(frame, user_to_index, movie_to_index)
    if unknown:
        raise ValueError("Cannot reconstruct matrix with unknown IDs")
    data = np.ones(len(frame), dtype=np.float32)
    matrix = csr_matrix((data, (rows, cols)), shape=shape, dtype=np.float32)
    matrix.sort_indices()
    return matrix


def _matrices_equal(left: csr_matrix, right: csr_matrix) -> bool:
    return (
        left.shape == right.shape
        and np.array_equal(left.indptr, right.indptr)
        and np.array_equal(left.indices, right.indices)
        and np.array_equal(left.data, right.data)
    )


def _order_violations(frame: pd.DataFrame) -> int:
    if len(frame) < 2:
        return 0
    user_ids = frame["user_id"].to_numpy()
    timestamps = frame["timestamp"].to_numpy()
    movie_ids = frame["movie_id"].to_numpy()
    same_user = user_ids[1:] == user_ids[:-1]
    time_descending = same_user & (timestamps[1:] < timestamps[:-1])
    movie_descending_on_tie = (
        same_user
        & (timestamps[1:] == timestamps[:-1])
        & (movie_ids[1:] < movie_ids[:-1])
    )
    return int((time_descending | movie_descending_on_tie).sum())


def _boundary_ties(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    train_max = train.groupby("user_id", sort=False)["timestamp"].max()
    validation_min = validation.groupby("user_id", sort=False)["timestamp"].min()
    validation_max = validation.groupby("user_id", sort=False)["timestamp"].max()
    test_min = test.groupby("user_id", sort=False)["timestamp"].min()

    train_validation_users = train_max.index[
        train_max.to_numpy() == validation_min.reindex(train_max.index).to_numpy()
    ]
    validation_test_users = validation_max.index[
        validation_max.to_numpy() == test_min.reindex(validation_max.index).to_numpy()
    ]

    train_records = int(
        (
            train["user_id"].isin(train_validation_users)
            & (train["timestamp"] == train["user_id"].map(train_max))
        ).sum()
    )
    validation_train_records = int(
        (
            validation["user_id"].isin(train_validation_users)
            & (validation["timestamp"] == validation["user_id"].map(validation_min))
        ).sum()
    )
    validation_test_records = int(
        (
            validation["user_id"].isin(validation_test_users)
            & (validation["timestamp"] == validation["user_id"].map(validation_max))
        ).sum()
    )
    test_records = int(
        (
            test["user_id"].isin(validation_test_users)
            & (test["timestamp"] == test["user_id"].map(test_min))
        ).sum()
    )
    return {
        "train_validation": {
            "tie_users": len(train_validation_users),
            "train_records_at_timestamp": train_records,
            "validation_records_at_timestamp": validation_train_records,
        },
        "validation_test": {
            "tie_users": len(validation_test_users),
            "validation_records_at_timestamp": validation_test_records,
            "test_records_at_timestamp": test_records,
        },
        "deterministic_tie_breaker": "movie_id",
        "interpretation": (
            "Equal timestamps do not imply strict user preference order. "
            "Tie-crossing boundaries are counted, not treated as leakage."
        ),
    }


def run_leakage_checks(
    *,
    original: pd.DataFrame,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    train_positive: pd.DataFrame,
    validation_positive: pd.DataFrame,
    test_positive: pd.DataFrame,
    train_matrix: csr_matrix,
    train_positive_matrix: csr_matrix,
    user_mapping: dict[str, Any],
    movie_mapping: dict[str, Any],
    threshold: int,
) -> dict[str, Any]:
    """Run all critical split, matrix, mapping, and timestamp checks."""
    combined = _concat_splits(train, validation, test)
    checks: list[dict[str, Any]] = []

    duplicate_full = int(combined.duplicated(KEY_COLUMNS).sum())
    duplicate_pairs = int(combined.duplicated(["user_id", "movie_id"]).sum())
    overlaps = {
        "train_validation": _overlap_count(train, validation),
        "train_test": _overlap_count(train, test),
        "validation_test": _overlap_count(validation, test),
    }
    checks.append(
        _check(
            "no_duplicate_or_cross_split_interactions",
            status="pass"
            if duplicate_full == 0
            and duplicate_pairs == 0
            and sum(overlaps.values()) == 0
            else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "duplicate_full_rows": 0,
                "duplicate_user_movie_pairs": 0,
                "cross_split_pair_overlaps": 0,
            },
            actual={
                "duplicate_full_rows": duplicate_full,
                "duplicate_user_movie_pairs": duplicate_pairs,
                "cross_split_pair_overlaps": overlaps,
            },
        )
    )

    columns = list(original.columns)
    original_canonical = (
        original.loc[:, columns]
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )
    combined_canonical = (
        combined.loc[:, columns]
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )
    reconstruction_ok = original_canonical.equals(combined_canonical)
    checks.append(
        _check(
            "exact_reconstruction_of_original_ratings",
            status="pass" if reconstruction_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected=len(original),
            actual=len(combined),
            details=(
                "Concatenated split rows equal the original rating table"
                if reconstruction_ok
                else "Concatenated splits differ from the original rating table"
            ),
        )
    )

    train_validation_violations = _temporal_violation_count(train, validation)
    checks.append(
        _check(
            "train_timestamp_not_after_validation_per_user",
            status="pass" if train_validation_violations == 0 else "fail",
            severity=CRITICAL_SEVERITY,
            expected=0,
            actual=train_validation_violations,
            details="max(train.timestamp) <= min(validation.timestamp) for every user",
        )
    )
    validation_test_violations = _temporal_violation_count(validation, test)
    checks.append(
        _check(
            "validation_timestamp_not_after_test_per_user",
            status="pass" if validation_test_violations == 0 else "fail",
            severity=CRITICAL_SEVERITY,
            expected=0,
            actual=validation_test_violations,
            details="max(validation.timestamp) <= min(test.timestamp) for every user",
        )
    )

    user_to_index, user_ids = _mapping_parts(user_mapping)
    movie_to_index, movie_ids = _mapping_parts(movie_mapping)
    matrix_shape = (len(user_ids), len(movie_ids))

    holdout = pd.concat([validation, test], ignore_index=True)
    holdout_rows, holdout_cols, holdout_unknown = _matrix_coordinates(
        holdout, user_to_index, movie_to_index
    )
    holdout_nonzero = int(
        np.count_nonzero(np.asarray(train_matrix[holdout_rows, holdout_cols]).ravel())
    )
    train_rows, train_cols, train_unknown = _matrix_coordinates(
        train, user_to_index, movie_to_index
    )
    train_cell_values = np.asarray(train_matrix[train_rows, train_cols]).ravel()
    train_missing_cells = int(len(train) - np.count_nonzero(train_cell_values))
    matrix_nnz_consistent = int(train_matrix.nnz) == len(train)
    checks.append(
        _check(
            "train_matrix_contains_only_train_interactions",
            status="pass"
            if (
                holdout_unknown == 0
                and train_unknown == 0
                and holdout_nonzero == 0
                and train_missing_cells == 0
                and matrix_nnz_consistent
            )
            else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "holdout_cells_nonzero": 0,
                "train_cells_missing": 0,
                "matrix_nnz": len(train),
            },
            actual={
                "holdout_cells_nonzero": holdout_nonzero,
                "unmapped_holdout_ids": holdout_unknown,
                "train_cells_missing": train_missing_cells,
                "unmapped_train_ids": train_unknown,
                "matrix_nnz": int(train_matrix.nnz),
            },
        )
    )

    expected_positive_train = train.loc[train["rating"] >= threshold]
    expected_positive_validation = validation.loc[validation["rating"] >= threshold]
    expected_positive_test = test.loc[test["rating"] >= threshold]

    def _positive_frame_equal(actual: pd.DataFrame, expected: pd.DataFrame) -> bool:
        columns = list(expected.columns)
        return (
            actual.loc[:, columns]
            .sort_values(KEY_COLUMNS, kind="mergesort")
            .reset_index(drop=True)
            .equals(
                expected.sort_values(KEY_COLUMNS, kind="mergesort").reset_index(
                    drop=True
                )
            )
        )

    positive_sizes_ok = (
        len(train_positive) == len(expected_positive_train)
        and len(validation_positive) == len(expected_positive_validation)
        and len(test_positive) == len(expected_positive_test)
        and _positive_frame_equal(train_positive, expected_positive_train)
        and _positive_frame_equal(validation_positive, expected_positive_validation)
        and _positive_frame_equal(test_positive, expected_positive_test)
    )
    positive_holdout = pd.concat(
        [expected_positive_validation, expected_positive_test], ignore_index=True
    )
    pos_holdout_rows, pos_holdout_cols, pos_holdout_unknown = _matrix_coordinates(
        positive_holdout, user_to_index, movie_to_index
    )
    positive_holdout_nonzero = int(
        np.count_nonzero(
            np.asarray(
                train_positive_matrix[pos_holdout_rows, pos_holdout_cols]
            ).ravel()
        )
    )
    nonpositive_train = train.loc[train["rating"] < threshold]
    neg_rows, neg_cols, neg_unknown = _matrix_coordinates(
        nonpositive_train, user_to_index, movie_to_index
    )
    nonpositive_nonzero = int(
        np.count_nonzero(np.asarray(train_positive_matrix[neg_rows, neg_cols]).ravel())
    )
    positive_nnz_consistent = int(train_positive_matrix.nnz) == len(
        expected_positive_train
    )
    checks.append(
        _check(
            "positive_matrix_is_train_positive_only",
            status="pass"
            if (
                positive_sizes_ok
                and positive_holdout_nonzero == 0
                and nonpositive_nonzero == 0
                and positive_nnz_consistent
                and pos_holdout_unknown == 0
                and neg_unknown == 0
            )
            else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "positive_threshold": threshold,
                "train_positive_rows": len(expected_positive_train),
                "positive_matrix_nnz": len(expected_positive_train),
                "holdout_positive_cells_nonzero": 0,
            },
            actual={
                "train_positive_rows": len(train_positive),
                "validation_positive_rows": len(validation_positive),
                "test_positive_rows": len(test_positive),
                "positive_matrix_nnz": int(train_positive_matrix.nnz),
                "holdout_positive_cells_nonzero": positive_holdout_nonzero,
                "nonpositive_train_cells_nonzero": nonpositive_nonzero,
            },
        )
    )

    user_roundtrip_errors = sum(
        1
        for original_id, index in user_to_index.items()
        if index < 0 or index >= len(user_ids) or user_ids[index] != original_id
    )
    movie_roundtrip_errors = sum(
        1
        for original_id, index in movie_to_index.items()
        if index < 0 or index >= len(movie_ids) or movie_ids[index] != original_id
    )
    all_users_mapped = set(original["user_id"].astype(int)) <= set(user_ids)
    all_movies_mapped = set(original["movie_id"].astype(int)) <= set(movie_ids)
    shape_ok = (
        train_matrix.shape == matrix_shape
        and train_positive_matrix.shape == matrix_shape
    )
    mapping_ok = (
        user_roundtrip_errors == 0
        and movie_roundtrip_errors == 0
        and all_users_mapped
        and all_movies_mapped
        and shape_ok
        and len(user_to_index) == len(user_ids)
        and len(movie_to_index) == len(movie_ids)
        and sorted(user_to_index.values()) == list(range(len(user_ids)))
        and sorted(movie_to_index.values()) == list(range(len(movie_ids)))
    )
    checks.append(
        _check(
            "id_mappings_roundtrip_and_matrix_shape",
            status="pass" if mapping_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "matrix_shape": [len(user_ids), len(movie_ids)],
                "user_roundtrip_errors": 0,
                "movie_roundtrip_errors": 0,
            },
            actual={
                "matrix_shape": list(train_matrix.shape),
                "user_roundtrip_errors": user_roundtrip_errors,
                "movie_roundtrip_errors": movie_roundtrip_errors,
                "all_original_users_mapped": all_users_mapped,
                "all_original_movies_mapped": all_movies_mapped,
            },
        )
    )

    expected_interaction_csr = _expected_csr(
        train,
        user_to_index,
        movie_to_index,
        train_matrix.shape,
    )
    expected_positive_csr = _expected_csr(
        expected_positive_train,
        user_to_index,
        movie_to_index,
        train_positive_matrix.shape,
    )
    matrix_parquet_ok = _matrices_equal(
        train_matrix, expected_interaction_csr
    ) and _matrices_equal(train_positive_matrix, expected_positive_csr)
    checks.append(
        _check(
            "matrices_match_train_parquet",
            status="pass" if matrix_parquet_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "interaction_nnz": len(train),
                "positive_nnz": len(expected_positive_train),
            },
            actual={
                "interaction_nnz": int(train_matrix.nnz),
                "positive_nnz": int(train_positive_matrix.nnz),
            },
            details="CSR indptr/indices/data reconstructed independently from Train",
        )
    )

    matrix_pairs = set(
        zip(train_matrix.tocoo().row.tolist(), train_matrix.tocoo().col.tolist())
    )
    mapped_train_pairs = {
        (user_to_index[int(user)], movie_to_index[int(movie)])
        for user, movie in train.loc[:, ["user_id", "movie_id"]].itertuples(
            index=False, name=None
        )
    }
    positive_pairs = set(
        zip(
            train_positive_matrix.tocoo().row.tolist(),
            train_positive_matrix.tocoo().col.tolist(),
        )
    )
    mapped_positive_pairs = {
        (user_to_index[int(user)], movie_to_index[int(movie)])
        for user, movie in expected_positive_train.loc[
            :, ["user_id", "movie_id"]
        ].itertuples(index=False, name=None)
    }
    alignment_ok = (
        matrix_pairs == mapped_train_pairs and positive_pairs == mapped_positive_pairs
    )
    checks.append(
        _check(
            "matrix_coordinates_align_with_original_ids",
            status="pass" if alignment_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "interaction_coordinate_count": len(mapped_train_pairs),
                "positive_coordinate_count": len(mapped_positive_pairs),
            },
            actual={
                "interaction_coordinate_count": len(matrix_pairs),
                "positive_coordinate_count": len(positive_pairs),
            },
        )
    )

    split_users = {
        name: set(frame["user_id"].astype(int))
        for name, frame in {
            "train": train,
            "validation": validation,
            "test": test,
        }.items()
    }
    all_users = set(original["user_id"].astype(int))
    coverage_ok = all(users == all_users for users in split_users.values())
    checks.append(
        _check(
            "every_user_in_all_three_splits",
            status="pass" if coverage_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected=len(all_users),
            actual={name: len(users) for name, users in split_users.items()},
        )
    )

    order_violations = {
        "train": _order_violations(train),
        "validation": _order_violations(validation),
        "test": _order_violations(test),
    }
    timestamp_ok = sum(order_violations.values()) == 0
    checks.append(
        _check(
            "deterministic_timestamp_ordering",
            status="pass" if timestamp_ok else "fail",
            severity=CRITICAL_SEVERITY,
            expected={
                "ordering_violations": 0,
                "sort": ["user_id", "timestamp", "movie_id"],
            },
            actual={"ordering_violations": order_violations},
            details=(
                "Each split must be sorted by user_id, timestamp, movie_id with "
                "movie_id as the deterministic tie-breaker."
            ),
        )
    )

    boundary_ties = _boundary_ties(train, validation, test)
    tie_count = (
        boundary_ties["train_validation"]["tie_users"]
        + boundary_ties["validation_test"]["tie_users"]
    )
    checks.append(
        _check(
            "same_timestamp_boundary_ties",
            status="warn" if tie_count else "pass",
            severity="warning",
            expected="reported, not interpreted as strict precedence",
            actual={
                "train_validation_tie_users": boundary_ties["train_validation"][
                    "tie_users"
                ],
                "validation_test_tie_users": boundary_ties["validation_test"][
                    "tie_users"
                ],
                "tie_breaker": "movie_id",
            },
            details=(
                "Equal timestamps crossing split boundaries are counted and reported; "
                "they are not treated as leakage or strict user-preference order."
            ),
        )
    )

    failures = [
        check["name"]
        for check in checks
        if check["status"] == "fail" and check["severity"] == CRITICAL_SEVERITY
    ]
    warnings = [check["name"] for check in checks if check["status"] == "warn"]
    return {
        "batch": "batch2_split",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "overall_status": "fail" if failures else "pass",
        "critical_failures": failures,
        "warnings": warnings,
        "boundary_ties": boundary_ties,
        "checks": checks,
    }


def assert_no_critical_failures(report: dict[str, Any]) -> None:
    """Abort the pipeline when any critical leakage check failed."""
    if report["critical_failures"]:
        names = ", ".join(report["critical_failures"])
        raise SplitLeakageError(f"Critical split checks failed: {names}")
