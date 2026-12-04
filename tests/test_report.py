"""Markdown report builder tests."""

from __future__ import annotations

from pathlib import Path

from src.data.report import build_markdown_report
from src.utils.env import collect_environment


def test_report_contains_required_sections(
    config, raw_data, checks, stats_and_tables, tmp_path
):
    stats, tables = stats_and_tables
    processed = {
        "ratings": tmp_path / "ratings.parquet",
        "movies": tmp_path / "movies.parquet",
        "users": tmp_path / "users.parquet",
    }
    table_paths = {name: tmp_path / f"{name}.csv" for name in tables}
    report = build_markdown_report(
        config=config,
        environment=collect_environment(),
        raw_meta=raw_data.meta,
        checks=checks,
        stats=stats,
        tables=tables,
        figure_paths=[Path("figures/fig01_rating_distribution.png")],
        processed_paths=processed,
        table_paths=table_paths,
        json_path=tmp_path / "batch1_data_quality.json",
    )

    for section in (
        "# Batch 1 数据质量与统计报告",
        "## 1. 运行环境",
        "## 2. 数据文件与行数",
        "## 3. 数据质量检查",
        "## 4. 数据概览",
        "## 5. 关键分布",
        "## 6. 数据统计图",
        "## 7. 结论与 Batch 2 注意事项",
        "## 8. 复现方式",
    ):
        assert section in report

    assert "❌ fail" not in report
    assert "positive_label_rule" in report
    assert "zip_format" in report
    assert "figures/fig01_rating_distribution.png" in report
    assert "1,000,209" in report
    assert "57.52%" in report
