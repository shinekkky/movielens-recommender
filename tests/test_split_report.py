"""Batch 2 summary tables and Markdown report tests."""

from __future__ import annotations

from pathlib import Path

from src.data.matrices import matrix_stats
from src.data.split_report import (
    build_coverage_summary,
    build_item_coverage_table,
    build_markdown_report,
    build_split_summary_table,
    build_user_split_stats,
)


def test_split_summary_counts(split_tables) -> None:
    summary = split_tables["summary"]

    assert list(summary["split"]) == ["train", "validation", "test"]
    assert summary["n_records"].tolist() == [797_758, 99_692, 102_759]
    assert summary["n_records"].sum() == 1_000_209
    assert (summary["n_users"] == 6_040).all()
    assert summary["positive_count"].sum() == 575_281
    assert summary["share"].sum() == 1.0


def test_user_split_stats_cover_all_users(split_tables) -> None:
    users = split_tables["users"]

    assert len(users) == 6_040
    assert users["all_three_splits"].all()
    assert users["total_interactions"].sum() == 1_000_209
    assert users["history_count"].sum() == 797_758
    assert (users["history_count"] == users["train_count"]).all()
    assert users["history_positive_count"].sum() == 469_250
    assert users["train_validation_boundary_tie"].sum() == 3_045
    assert users["validation_test_boundary_tie"].sum() == 2_860


def test_item_coverage_retains_catalog_and_cold_start(split_tables, cleaned) -> None:
    coverage = split_tables["items"]

    assert len(coverage) == 3_883
    assert coverage["movie_id"].is_unique
    train_movies = cleaned.ratings.groupby("movie_id").size()
    assert int((coverage["train_count"] > 0).sum()) == 3_667
    assert int(coverage["validation_unseen_train"].sum()) == 16
    assert int(coverage["test_unseen_train"].sum()) == 27
    assert int(coverage["unrated_catalog_movie"].sum()) == 177
    assert train_movies.sum() == 1_000_209


def test_coverage_summary(split_tables) -> None:
    coverage = split_tables["coverage"]

    assert coverage["train_movies"] == 3_667
    assert coverage["validation_unseen_train_movies"] == 16
    assert coverage["test_unseen_train_movies"] == 27
    assert coverage["validation_unseen_train_positive_interactions"] == 5
    assert coverage["test_unseen_train_positive_interactions"] == 13
    assert coverage["validation_unseen_train_positive_users"] == 5
    assert coverage["test_unseen_train_positive_users"] == 12
    assert coverage["long_tail_movies_le_10_train"] == 542
    assert coverage["long_tail_interactions_le_10_train"] == 2_241
    assert coverage["rated_movies"] == 3_706
    assert coverage["catalog_movies"] == 3_883


def test_build_tables_are_reproducible(split_result, cleaned) -> None:
    threshold = split_result.policy.positive_rating_threshold
    first_summary = build_split_summary_table(split_result, threshold)
    second_summary = build_split_summary_table(split_result, threshold)
    first_users = build_user_split_stats(split_result, threshold)
    second_users = build_user_split_stats(split_result, threshold)
    first_items = build_item_coverage_table(split_result, cleaned.movies)
    second_items = build_item_coverage_table(split_result, cleaned.movies)
    first_coverage = build_coverage_summary(split_result, first_items)
    second_coverage = build_coverage_summary(split_result, second_items)

    assert first_summary.equals(second_summary)
    assert first_users.equals(second_users)
    assert first_items.equals(second_items)
    assert first_coverage == second_coverage


def test_markdown_report_generation(
    config,
    split_result,
    matrix_bundle,
    leakage_report,
    split_tables,
    tmp_path: Path,
) -> None:
    matrix_meta = {
        "train_interaction_matrix": matrix_stats(
            matrix_bundle.train_interaction_matrix
        ),
        "train_positive_matrix": matrix_stats(matrix_bundle.train_positive_matrix),
    }
    artifacts = {
        "train": tmp_path / "train.parquet",
        "validation": tmp_path / "validation.parquet",
        "test": tmp_path / "test.parquet",
        "user_history": tmp_path / "user_history.parquet",
        "train_interaction_matrix": tmp_path / "train_interaction_matrix.npz",
        "train_positive_matrix": tmp_path / "train_positive_matrix.npz",
        "leakage": tmp_path / "batch2_leakage_checks.json",
    }

    report = build_markdown_report(
        config=config,
        split=split_result,
        matrices=matrix_bundle,
        matrix_stats=matrix_meta,
        leakage_report=leakage_report,
        summary_table=split_tables["summary"],
        user_stats=split_tables["users"],
        item_coverage=split_tables["items"],
        coverage_summary=split_tables["coverage"],
        artifact_paths=artifacts,
    )

    for section in (
        "# Batch 2 时间切分与数据泄漏检查报告",
        "## 1. 切分概况",
        "## 2. 稀疏矩阵",
        "## 3. 用户覆盖与历史",
        "## 4. 电影覆盖与冷启动",
        "## 5. 相同时间戳边界",
        "## 6. 数据泄漏检查",
        "## 7. 产物清单",
        "## 8. 结论与 Batch 3 前置条件",
    ):
        assert section in report
    assert "797,758" in report
    assert "99,692" in report
    assert "102,759" in report
    assert "1,000,209" in report
    assert "469,250" in report
    assert "3,045" in report
    assert "2,860" in report
    assert "总体状态：**pass**" in report
    assert "❌ fail" not in report
    assert "user_history.parquet" in report
    assert "未使用" in report
