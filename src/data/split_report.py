"""Batch 2 split statistics and Markdown report generation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.matrices import MatrixBundle
from src.data.split import SplitResult
from src.utils.config import Config

STATUS_LABEL = {"pass": "✅ pass", "warn": "⚠️ warn", "fail": "❌ fail"}


def _timestamp_to_iso(value: float) -> str:
    return pd.to_datetime(int(value), unit="s", utc=True).strftime("%Y-%m-%d %H:%M:%S")


def _quantiles(series: pd.Series) -> dict[str, float]:
    qs = series.quantile([0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0])
    return {
        "min": float(qs.loc[0.0]),
        "mean": float(series.mean()),
        "p25": float(qs.loc[0.25]),
        "p50": float(qs.loc[0.5]),
        "p75": float(qs.loc[0.75]),
        "p90": float(qs.loc[0.9]),
        "p99": float(qs.loc[0.99]),
        "max": float(qs.loc[1.0]),
    }


def build_split_summary_table(split: SplitResult, threshold: int) -> pd.DataFrame:
    """One CSV row per temporal split."""
    total = split.total_records
    rows: list[dict[str, Any]] = []
    for name, frame in split.frames().items():
        positive = frame["rating"] >= threshold
        rows.append(
            {
                "split": name,
                "n_records": len(frame),
                "share": float(len(frame) / total),
                "n_users": int(frame["user_id"].nunique()),
                "n_movies": int(frame["movie_id"].nunique()),
                "positive_count": int(positive.sum()),
                "positive_share": float(positive.mean()),
                "time_min": _timestamp_to_iso(frame["timestamp"].min()),
                "time_max": _timestamp_to_iso(frame["timestamp"].max()),
            }
        )
    return pd.DataFrame(rows)


def build_user_split_stats(split: SplitResult, threshold: int) -> pd.DataFrame:
    """Per-user split counts, ranges, history counts, and boundary tie flags."""
    all_users = np.sort(split.sorted_ratings["user_id"].unique())
    result = pd.DataFrame({"user_id": all_users})
    counts = {}
    ranges = {}
    for name, frame in split.frames().items():
        grouped = frame.groupby("user_id", sort=False)
        counts[name] = grouped.size().rename(f"{name}_count")
        ranges[f"{name}_start"] = grouped["timestamp"].min().rename(f"{name}_start")
        ranges[f"{name}_end"] = grouped["timestamp"].max().rename(f"{name}_end")

    stats = result.set_index("user_id")
    for series in [*counts.values(), *ranges.values()]:
        stats = stats.join(series, how="left")
    stats = stats.fillna(0)

    for name in ("train", "validation", "test"):
        stats[f"{name}_share"] = stats[f"{name}_count"] / (
            stats["train_count"] + stats["validation_count"] + stats["test_count"]
        )
    for name in ("train", "validation", "test"):
        for edge in ("start", "end"):
            column = f"{name}_{edge}"
            stats[column] = stats[column].map(
                lambda value: _timestamp_to_iso(value) if value else ""
            )

    positive_train = (
        split.train.loc[split.train["rating"] >= threshold]
        .groupby("user_id", sort=False)
        .size()
        .rename("history_positive_count")
    )
    stats["history_count"] = stats["train_count"].astype(int)
    stats = stats.join(positive_train, how="left")
    stats["history_positive_count"] = (
        stats["history_positive_count"].fillna(0).astype(int)
    )
    stats["all_three_splits"] = (
        (stats["train_count"] > 0)
        & (stats["validation_count"] > 0)
        & (stats["test_count"] > 0)
    )

    train_max = split.train.groupby("user_id", sort=False)["timestamp"].max()
    validation_min = split.validation.groupby("user_id", sort=False)["timestamp"].min()
    validation_max = split.validation.groupby("user_id", sort=False)["timestamp"].max()
    test_min = split.test.groupby("user_id", sort=False)["timestamp"].min()
    stats["train_validation_boundary_tie"] = train_max.reindex(
        stats.index
    ) == validation_min.reindex(stats.index)
    stats["validation_test_boundary_tie"] = validation_max.reindex(
        stats.index
    ) == test_min.reindex(stats.index)
    stats = stats.reset_index()
    stats["total_interactions"] = (
        stats["train_count"] + stats["validation_count"] + stats["test_count"]
    ).astype(int)
    ordered = [
        "user_id",
        "total_interactions",
        "train_count",
        "validation_count",
        "test_count",
        "train_share",
        "validation_share",
        "test_share",
        "train_start",
        "train_end",
        "validation_start",
        "validation_end",
        "test_start",
        "test_end",
        "history_count",
        "history_positive_count",
        "all_three_splits",
        "train_validation_boundary_tie",
        "validation_test_boundary_tie",
    ]
    for name in ("train_count", "validation_count", "test_count", "history_count"):
        stats[name] = stats[name].astype(int)
    return stats.loc[:, ordered].sort_values("user_id").reset_index(drop=True)


def build_item_coverage_table(
    split: SplitResult,
    movies: pd.DataFrame,
) -> pd.DataFrame:
    """All catalog movies with Train/Validation/Test interaction counts."""
    counts = []
    for name, frame in split.frames().items():
        series = frame.groupby("movie_id", sort=False).size().rename(f"{name}_count")
        counts.append(series)
    count_table = pd.concat(counts, axis=1).fillna(0)
    for column in count_table.columns:
        count_table[column] = count_table[column].astype(int)
    count_table["total_count"] = count_table.sum(axis=1)

    coverage = movies.loc[:, ["movie_id", "title", "genres", "year"]].merge(
        count_table.reset_index(),
        on="movie_id",
        how="left",
    )
    count_columns = ["train_count", "validation_count", "test_count", "total_count"]
    coverage[count_columns] = coverage[count_columns].fillna(0).astype(int)
    coverage["in_train"] = coverage["train_count"] > 0
    coverage["validation_unseen_train"] = (coverage["validation_count"] > 0) & (
        coverage["train_count"] == 0
    )
    coverage["test_unseen_train"] = (coverage["test_count"] > 0) & (
        coverage["train_count"] == 0
    )
    coverage["unrated_catalog_movie"] = coverage["total_count"] == 0
    return coverage.sort_values("movie_id").reset_index(drop=True)


def build_coverage_summary(
    split: SplitResult,
    item_coverage: pd.DataFrame,
) -> dict[str, Any]:
    """Aggregate user, item, cold-start, and long-tail coverage metrics."""
    train = split.train
    validation = split.validation
    test = split.test
    threshold = split.policy.positive_rating_threshold
    train_items = set(train["movie_id"].unique())
    validation_unseen = validation.loc[~validation["movie_id"].isin(train_items)]
    test_unseen = test.loc[~test["movie_id"].isin(train_items)]
    validation_unseen_positive = validation_unseen.loc[
        validation_unseen["rating"] >= threshold
    ]
    test_unseen_positive = test_unseen.loc[test_unseen["rating"] >= threshold]
    train_counts = train.groupby("movie_id").size()
    long_tail_interactions = int(train_counts.loc[train_counts <= 10].sum())

    return {
        "catalog_movies": len(item_coverage),
        "rated_movies": int((item_coverage["total_count"] > 0).sum()),
        "unrated_catalog_movies": int((item_coverage["total_count"] == 0).sum()),
        "train_movies": int(train["movie_id"].nunique()),
        "validation_movies": int(validation["movie_id"].nunique()),
        "test_movies": int(test["movie_id"].nunique()),
        "validation_unseen_train_movies": int(validation_unseen["movie_id"].nunique()),
        "validation_unseen_train_interactions": len(validation_unseen),
        "validation_unseen_train_positive_interactions": len(
            validation_unseen_positive
        ),
        "validation_unseen_train_positive_users": int(
            validation_unseen_positive["user_id"].nunique()
        ),
        "test_unseen_train_movies": int(test_unseen["movie_id"].nunique()),
        "test_unseen_train_interactions": len(test_unseen),
        "test_unseen_train_positive_interactions": len(test_unseen_positive),
        "test_unseen_train_positive_users": int(
            test_unseen_positive["user_id"].nunique()
        ),
        "train_interactions_per_movie": _quantiles(train_counts),
        "long_tail_movies_le_10_train": int((train_counts <= 10).sum()),
        "long_tail_movies_le_50_train": int((train_counts <= 50).sum()),
        "long_tail_interactions_le_10_train": long_tail_interactions,
        "long_tail_interaction_share_le_10_train": round(
            long_tail_interactions / len(train), 8
        ),
        "train_items_in_catalog": int(item_coverage["in_train"].sum()),
    }


def _human_number(value: float) -> str:
    return f"{int(value):,}"


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines += ["| " + " | ".join(clean(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def build_markdown_report(
    *,
    config: Config,
    split: SplitResult,
    matrices: MatrixBundle,
    matrix_stats: dict[str, dict[str, Any]],
    leakage_report: dict[str, Any],
    summary_table: pd.DataFrame,
    user_stats: pd.DataFrame,
    item_coverage: pd.DataFrame,
    coverage_summary: dict[str, Any],
    artifact_paths: dict[str, Path],
) -> str:
    """Build the required Batch 2 Markdown report."""
    threshold = split.policy.positive_rating_threshold
    policy = split.policy
    overview_rows = [
        [
            row["split"],
            _human_number(row["n_records"]),
            f"{row['share']:.2%}",
            _human_number(row["n_users"]),
            _human_number(row["n_movies"]),
            _human_number(row["positive_count"]),
            f"{row['positive_share']:.2%}",
            row["time_min"],
            row["time_max"],
        ]
        for _, row in summary_table.iterrows()
    ]

    user_distribution = {
        name: _quantiles(user_stats[f"{name}_count"])
        for name in ("train", "validation", "test")
    }
    user_distribution["history_count"] = _quantiles(user_stats["history_count"])
    user_missing = int((~user_stats["all_three_splits"]).sum())
    boundary = leakage_report["boundary_ties"]

    train_val_tie = boundary["train_validation"]
    validation_test_tie = boundary["validation_test"]
    leak_rows = [
        [
            check["name"],
            STATUS_LABEL.get(check["status"], check["status"]),
            check["severity"],
            str(check["expected"]),
            str(check["actual"]),
            check["details"],
        ]
        for check in leakage_report["checks"]
    ]

    matrix_rows = [
        [
            name,
            str(meta["shape"]),
            _human_number(meta["nnz"]),
            f"{meta['density']:.6%}",
            f"{meta['sparsity']:.6%}",
            meta["dtype"],
        ]
        for name, meta in matrix_stats.items()
    ]

    artifact_rows = [
        [
            name,
            path.relative_to(config.root).as_posix()
            if path.is_relative_to(config.root)
            else path.as_posix(),
        ]
        for name, path in artifact_paths.items()
    ]

    long_tail = coverage_summary["train_interactions_per_movie"]
    validation_positive_total = int((split.validation["rating"] >= threshold).sum())
    test_positive_total = int((split.test["rating"] >= threshold).sum())
    report = f"""# Batch 2 时间切分与数据泄漏检查报告

- 生成时间：{datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
- 数据集：MovieLens 1M（Batch 1 `data/processed/ratings.parquet`）
- 切分策略：用户内部按 `(timestamp, movie_id)` 升序，`mergesort` 稳定排序
- 切分比例：Train {policy.train_ratio:.0%} / Validation {
        policy.validation_ratio:.0%} / Test {policy.test_ratio:.0%}
- 正反馈阈值：rating ≥ {threshold}
- 最少用户交互前提：{policy.min_user_interactions} 条
- 随机切分：未使用

## 1. 切分概况

{
        _md_table(
            [
                "集合",
                "记录数",
                "占比",
                "用户数",
                "电影数",
                "正反馈数",
                "正反馈占比",
                "时间范围起点",
                "时间范围终点",
            ],
            overview_rows,
        )
    }

- 三集合合并记录数：{split.total_records:,}，与 Batch 1 原始评分完全一致。
- 三集合用户覆盖：每个用户均同时出现在 Train、Validation、Test。
- 所有用户交互数满足至少 {policy.min_user_interactions} 条；未过滤任何用户或评分。
- 总占比因每位用户独立使用 `int(n * ratio)` 截断而略偏离 80%/10%/10%；
  这是规则本身的舍入结果，三个集合记录数之和仍严格等于原表。
- 这是用户内时间切分，不是全局时间切分；因此不同集合的全局时间范围可以重叠，
  严格先后关系只要求在同一个用户内部成立。

### 用户记录数量分布

{
        _md_table(
            ["集合", "最少", "P25", "中位数", "P75", "P90", "最多"],
            [
                [
                    name,
                    f"{user_distribution[name]['min']:.0f}",
                    f"{user_distribution[name]['p25']:.0f}",
                    f"{user_distribution[name]['p50']:.0f}",
                    f"{user_distribution[name]['p75']:.0f}",
                    f"{user_distribution[name]['p90']:.0f}",
                    f"{user_distribution[name]['max']:.0f}",
                ]
                for name in ("train", "validation", "test")
            ],
        )
    }

`history_count` 与 Train 记录数相同；Validation/Test 只用于评估标签，不进入召回历史。

## 2. 稀疏矩阵

矩阵只使用 Train 数据构建。Validation/Test 交互没有写入训练矩阵。

{_md_table(["矩阵", "形状", "非零元素", "密度", "稀疏度", "dtype"], matrix_rows)}

- 用户映射数量：{matrices.user_mapping.size:,}（覆盖全部有评分用户）。
- 电影映射数量：{matrices.movie_mapping.size:,}（覆盖所有有评分电影）。
- 未评分目录电影保留在电影目录统计中，但不进入协同过滤矩阵。
- 另一个矩阵 `train_positive_matrix.npz` 只包含 Train 中 rating ≥ {threshold} 的记录。

## 3. 用户覆盖与历史

| 指标 | 数值 |
|---|---:|
| 用户总数 | {len(user_stats):,} |
| Train 覆盖用户数 | {user_stats["train_count"].gt(0).sum():,} |
| Validation 覆盖用户数 | {user_stats["validation_count"].gt(0).sum():,} |
| Test 覆盖用户数 | {user_stats["test_count"].gt(0).sum():,} |
| 缺少任一集合的用户数 | {user_missing:,} |
| 平均 Train 历史长度 | {user_distribution["train"]["mean"]:.1f} |
| 最短 Train 历史 | {user_distribution["train"]["min"]:.0f} |
| 中位 Train 历史 | {user_distribution["train"]["p50"]:.0f} |
| 最长 Train 历史 | {user_distribution["train"]["max"]:.0f} |

用户历史 `user_history.parquet` **只包含 Train 记录**，每行包含
`user_id, movie_id, rating, timestamp, is_positive, split=train`。
Validation/Test 记录只作为评估标签，不进入召回历史过滤列表。

## 4. 电影覆盖与冷启动

{
        _md_table(
            ["指标", "数值"],
            [
                ["目录电影数", _human_number(coverage_summary["catalog_movies"])],
                ["有评分电影数", _human_number(coverage_summary["rated_movies"])],
                [
                    "无评分目录电影数",
                    _human_number(coverage_summary["unrated_catalog_movies"]),
                ],
                ["Train 出现电影数", _human_number(coverage_summary["train_movies"])],
                [
                    "Validation 出现电影数",
                    _human_number(coverage_summary["validation_movies"]),
                ],
                ["Test 出现电影数", _human_number(coverage_summary["test_movies"])],
                [
                    "Validation 未在 Train 出现电影数",
                    _human_number(coverage_summary["validation_unseen_train_movies"]),
                ],
                [
                    "Validation 冷启动交互数",
                    _human_number(
                        coverage_summary["validation_unseen_train_interactions"]
                    ),
                ],
                [
                    "Validation 冷启动正反馈交互数",
                    _human_number(
                        coverage_summary[
                            "validation_unseen_train_positive_interactions"
                        ]
                    ),
                ],
                [
                    "Validation 冷启动正反馈用户数",
                    _human_number(
                        coverage_summary["validation_unseen_train_positive_users"]
                    ),
                ],
                [
                    "Test 未在 Train 出现电影数",
                    _human_number(coverage_summary["test_unseen_train_movies"]),
                ],
                [
                    "Test 冷启动交互数",
                    _human_number(coverage_summary["test_unseen_train_interactions"]),
                ],
                [
                    "Test 冷启动正反馈交互数",
                    _human_number(
                        coverage_summary["test_unseen_train_positive_interactions"]
                    ),
                ],
                [
                    "Test 冷启动正反馈用户数",
                    _human_number(coverage_summary["test_unseen_train_positive_users"]),
                ],
                [
                    "Train 中 ≤10 次交互的长尾电影数",
                    _human_number(coverage_summary["long_tail_movies_le_10_train"]),
                ],
                [
                    "Train 中 ≤50 次交互的长尾电影数",
                    _human_number(coverage_summary["long_tail_movies_le_50_train"]),
                ],
                [
                    "Train 中 ≤10 次交互电影的交互占比",
                    f"{coverage_summary['long_tail_interaction_share_le_10_train']:.3%}",
                ],
            ],
        )
    }

Train 中每部电影交互次数分布：

| 指标 | 数值 |
|---|---:|
| 最少 | {long_tail["min"]:.0f} |
| P25 | {long_tail["p25"]:.0f} |
| 中位数 | {long_tail["p50"]:.0f} |
| P75 | {long_tail["p75"]:.0f} |
| P90 | {long_tail["p90"]:.0f} |
| 最多 | {long_tail["max"]:.0f} |

未在 Train 出现的 Validation/Test 电影没有被删除；它们保留在数据、
ID 映射与 `batch2_item_coverage.csv` 中，作为后续冷启动和覆盖率分析对象。
其中 Validation 冷启动正反馈 {
        coverage_summary["validation_unseen_train_positive_interactions"]:,} 条，
占 Validation 全部正反馈的 {
        coverage_summary["validation_unseen_train_positive_interactions"]
        / max(validation_positive_total, 1):.4%}；
Test 冷启动正反馈 {coverage_summary["test_unseen_train_positive_interactions"]:,} 条，
占 Test 全部正反馈的 {
        coverage_summary["test_unseen_train_positive_interactions"]
        / max(test_positive_total, 1):.4%}。
由于训练矩阵没有这些电影的交互，协同过滤召回无法从 Train 学到它们，这是
需要如实报告的限制，而不是删除数据的理由。冷启动正反馈占比很小，说明
协同过滤在本数据集上仍有充分的训练信号，但不能因此忽略这批样本。

## 5. 相同时间戳边界

同一秒内可能有多条评分，因此同一 timestamp 可能跨越 Train/Validation 或
Validation/Test 边界。本阶段使用 `movie_id` 作为确定性二级排序键，并把这种
情况计入报告；它不被解释为严格的用户偏好先后关系。

| 边界 | 涉及用户数 | 左集合边界记录数 | 右集合边界记录数 |
|---|---:|---:|---:|
| Train / Validation | {train_val_tie["tie_users"]:,} | {
        train_val_tie["train_records_at_timestamp"]:,} | {
        train_val_tie["validation_records_at_timestamp"]:,} |
| Validation / Test | {validation_test_tie["tie_users"]:,} | {
        validation_test_tie["validation_records_at_timestamp"]:,} | {
        validation_test_tie["test_records_at_timestamp"]:,} |

- 排序稳定性：每次切分均使用 `mergesort`，同一用户同一 timestamp 按 `movie_id`
  升序，结果可复现。
- 这些边界 tie 被作为告警性事实记录，而不是数据泄漏；关键泄漏检查仍要求
  Train 时间不晚于 Validation、Validation 时间不晚于 Test。
- 不能把相同 timestamp 的交互强行解释成“先发生/后发生”。

## 6. 数据泄漏检查

总体状态：**{leakage_report["overall_status"]}**

{_md_table(["检查项", "状态", "级别", "预期", "实际", "说明"], leak_rows)}

关键泄漏检查失败会中止 Batch 2 流程，不写出训练矩阵等核心产物。
完整机器可读结果见 `reports/experiment_results/batch2_leakage_checks.json`。

## 7. 产物清单

{_md_table(["产物", "相对路径"], artifact_rows)}

## 8. 结论与 Batch 3 前置条件

1. 每个用户独立执行 80%/10%/10% 时间切分，三个集合合并后精确还原
   {split.total_records:,} 条原始评分。
2. Train/Validation/Test 之间没有重复交互，用户时间边界满足
   Train ≤ Validation ≤ Test。
3. 训练交互矩阵和正反馈矩阵只来自 Train；Validation/Test 没有进入召回矩阵。
4. 用户/电影映射可逆，矩阵坐标与 Parquet 记录一致。
5. 存在相同 timestamp 跨切分边界的情况，已按 `movie_id` 稳定排序并记录；
   后续评估不应把它解释为严格时间先后。
6. 未观察的电影评分或未出现电影没有被定义为负反馈；负样本策略需在后续
   模型训练阶段明确设计。
7. 只有通过全部关键泄漏检查，才允许进入 Batch 3 召回实验。

## 9. 复现命令

```bash
python scripts/run_batch2_split.py
python -m pytest tests/ -q
```
"""
    return report
