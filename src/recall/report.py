"""Batch 3 recall summary tables and Markdown report."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.recall.service import RecallService
from src.utils.config import Config

SUMMARY_COLUMNS = [
    "algorithm",
    "users_requested",
    "users_with_results",
    "coverage_rate",
    "total_recommendations",
    "avg_recommendations",
    "avg_candidate_count",
    "avg_neighbor_count",
    "mean_runtime_ms",
    "p95_runtime_ms",
    "build_ms",
    "build_peak_mb",
    "model_nnz",
    "model_memory_mb",
    "reason_counts",
]

SAMPLE_COLUMNS = [
    "algorithm",
    "user_id",
    "movie_id",
    "title",
    "score",
    "rank",
    "runtime_ms",
    "candidate_count",
    "neighbor_count",
]


def _model_metrics(model_stats: dict[str, Any]) -> tuple[int, int]:
    algorithm = model_stats.get("algorithm")
    if algorithm == "item_cf":
        similarity = model_stats["similarity"]
        return int(similarity["top_k_nnz"]), int(similarity["top_k_memory_bytes"])
    if algorithm == "user_cf":
        normalized = model_stats["normalized_user_matrix"]
        return int(normalized["nnz"]), int(normalized["memory_bytes"])
    return int(model_stats.get("supported_items", 0)), 0


def build_summary_table(
    request_rows: list[dict[str, Any]],
    service: RecallService,
) -> pd.DataFrame:
    """Aggregate recall request outcomes and model metadata by algorithm."""
    requests = pd.DataFrame(request_rows)
    if requests.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    build_times = service.build_times_ms()
    build_peaks = service.build_peak_bytes()
    models = service.model_stats()

    rows: list[dict[str, Any]] = []
    for algorithm in ("popular", "item_cf", "user_cf"):
        subset = requests.loc[requests["algorithm"] == algorithm]
        if subset.empty:
            continue
        runtimes = subset["runtime_ms"].to_numpy(dtype=float)
        result_counts = subset["result_count"].to_numpy(dtype=int)
        reasons = (
            subset.loc[subset["reason"].notna(), "reason"].value_counts().to_dict()
        )
        model_stats = models[algorithm]
        model_nnz, model_bytes = _model_metrics(model_stats)
        rows.append(
            {
                "algorithm": algorithm,
                "users_requested": len(subset),
                "users_with_results": int((result_counts > 0).sum()),
                "coverage_rate": float((result_counts > 0).mean()),
                "total_recommendations": int(result_counts.sum()),
                "avg_recommendations": float(result_counts.mean()),
                "avg_candidate_count": float(subset["candidate_count"].mean()),
                "avg_neighbor_count": float(subset["neighbor_count"].mean()),
                "mean_runtime_ms": float(np.mean(runtimes)),
                "p95_runtime_ms": float(np.percentile(runtimes, 95)),
                "build_ms": float(build_times.get(algorithm, 0.0)),
                "build_peak_mb": round(
                    build_peaks.get(algorithm, 0) / (1024 * 1024), 4
                ),
                "model_nnz": model_nnz,
                "model_memory_mb": round(model_bytes / (1024 * 1024), 4),
                "reason_counts": "; ".join(
                    f"{reason}={count}" for reason, count in sorted(reasons.items())
                ),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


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
    dataset_stats: dict[str, Any],
    summary_table: pd.DataFrame,
    sample_table: pd.DataFrame,
    model_stats: dict[str, Any],
    request_rows: list[dict[str, Any]],
    selected_users: list[int],
    top_k: int,
    elapsed_seconds: float,
) -> str:
    """Build an honest Batch 3 report from actual recall outputs."""
    rec_cfg = config["recommendation"]
    summary_rows = [
        [
            row["algorithm"],
            f"{row['users_requested']}",
            f"{row['users_with_results']}",
            f"{row['coverage_rate']:.2%}",
            f"{row['total_recommendations']}",
            f"{row['avg_candidate_count']:.2f}",
            f"{row['avg_neighbor_count']:.2f}",
            f"{row['mean_runtime_ms']:.3f}",
            f"{row['p95_runtime_ms']:.3f}",
            f"{row['build_ms']:.2f}",
            f"{row['build_peak_mb']:.2f}",
            f"{row['model_nnz']:,}",
            f"{row['model_memory_mb']:.2f}",
        ]
        for _, row in summary_table.iterrows()
    ]
    sample_rows = [
        [
            row["algorithm"],
            row["user_id"],
            row["movie_id"],
            row["title"],
            f"{row['score']:.6f}",
            row["rank"],
            f"{row['runtime_ms']:.3f}",
            row["candidate_count"],
            row["neighbor_count"],
        ]
        for _, row in sample_table.head(30).iterrows()
    ]
    requested_reasons = pd.DataFrame(request_rows)
    reason_summary = (
        requested_reasons.groupby(["algorithm", "reason"], dropna=False)
        .size()
        .reset_index(name="count")
        if not requested_reasons.empty
        else pd.DataFrame(columns=["algorithm", "reason", "count"])
    )
    reason_rows = [
        [
            row["algorithm"],
            row["reason"] if pd.notna(row["reason"]) else "ok",
            row["count"],
        ]
        for _, row in reason_summary.iterrows()
    ]
    item_cf_stats = model_stats["item_cf"]["similarity"]
    user_cf_stats = model_stats["user_cf"]
    unsupported = int(dataset_stats["items_without_train_positive"])
    catalog_movies = int(dataset_stats["catalog_movies"])

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = f"""# Batch 3 召回算法报告

- 生成时间：{now}
- 数据集：MovieLens 1M，Batch 1 清洗、Batch 2 用户内时间切分
- 训练输入：`data/split/train_positive_matrix.npz` 与 `data/split/train_interaction_matrix.npz`
- 用户历史：仅 Train
- Validation/Test：不参与 Popular 统计、相似度计算、用户历史或候选构建
- 请求用户数：{len(selected_users)}
- 每个用户 Top-K：{top_k}
- 完整运行耗时：{elapsed_seconds:.2f}s（不含 pytest）

## 1. 数据边界

| 指标 | 数值 |
|---|---:|
| 用户数 | {dataset_stats["users"]:,} |
| 有评分电影映射 | {dataset_stats["items"]:,} |
| Train 全交互 | {dataset_stats["train_interactions"]:,} |
| Train 正反馈交互 | {dataset_stats["train_positives"]:,} |
| Train 有交互电影 | {dataset_stats["items_with_train_interaction"]:,} |
| Train 无交互电影（有评分但仅 Validation/Test） | {
        dataset_stats["items_without_train_interaction"]:,} |
| Train 有正反馈电影（CF 可支持） | {dataset_stats["items_with_train_positive"]:,} |
| Train 无正反馈电影（CF 不可支持） | {
        dataset_stats["items_without_train_positive"]:,} |
| 目录电影（Batch 1） | {catalog_movies:,} |
| 用户历史行数 | {dataset_stats["train_history_rows"]:,} |

- Popular、ItemCF、UserCF 均只读取 Train 矩阵。
- 用户已看过滤使用 Train 全交互矩阵，不使用 Validation/Test。
- 冷启动电影保留在电影映射中，但 Train 无正反馈时相似度为 0，不伪造分数。
- 同一 timestamp 的跨集合 tie 不作为严格时间先后；本阶段没有构建时间感知评估历史。

## 2. 算法定义

### Popular

- 分数为 Train Positive 中对该电影产生正反馈的**唯一用户数**。
- `positive_interactions` 同时记录；由于 Batch 2 矩阵是二值矩阵，两者在数值上相同。
- 排序：分数降序，原始 `movie_id` 升序。
- 只统计 Train；Validation/Test-only 电影热度为 0。
- 对每个用户过滤 Train 已交互电影。

### ItemCF

- Train Positive 二值矩阵 `X`，物品共现 `C = X.T @ X`。
- 最小共现过滤：`C_ij >= {item_cf_stats["min_cooccurrence"]}`。
- Cosine 相似度：`sim(i,j) = C_ij / sqrt(n_i * n_j)`；零范数物品保持零相似度。
- 相似度显式对称化，对角线清零。
- 相似度阈值：`{item_cf_stats["similarity_threshold"]}`。
- 每个物品保留 Top-{rec_cfg["item_cf"]["top_neighbors"]} 个邻居。
- 推荐分数：`score(u, i) = Σ_{{j ∈ history(u)}} sim(j, i)`。
- 只对用户 Train 正反馈历史累加；已看过滤使用 Train 全交互。
- 单电影相似物品查询：`ItemCFRecommender.similar_items(movie_id, top_k)`。

### UserCF

- 用户向量 L2 归一化，按需计算 `sim(u, v) = x_u · x_v / (||x_u|| ||x_v||)`。
- 不创建 6,040 × 6,040 dense 用户相似度矩阵；使用稀疏矩阵-向量乘法。
- 排除自身邻居，按相似度降序、用户 ID 升序取 Top-{rec_cfg["user_cf"]["top_neighbors"]}。
- 推荐分数：`score(u, i) = Σ_{{v ∈ neighbors(u)}} sim(u, v) * 1[v interacted i in Train Positive]`。
- 邻居列表按用户/邻居数缓存，重复请求结果一致。
- 已看过滤使用 Train 全交互。

## 3. 实际召回结果

{
        _md_table(
            [
                "算法",
                "请求用户",
                "有结果",
                "覆盖率",
                "推荐数",
                "平均候选数",
                "平均邻居数",
                "平均 ms",
                "P95 ms",
                "构建 ms",
                "峰值 MB",
                "模型 NNZ",
                "模型 MB",
            ],
            summary_rows,
        )
    }

请求原因分布：

{_md_table(["算法", "原因", "次数"], reason_rows)}

## 4. 样例推荐

{
        _md_table(
            [
                "算法",
                "用户",
                "电影",
                "标题",
                "分数",
                "排名",
                "请求 ms",
                "候选数",
                "邻居数",
            ],
            sample_rows,
        )
    }

## 5. 稀疏与内存情况

| 指标 | 数值 |
|---|---:|
| ItemCF 共现 NNZ（过滤前） | {item_cf_stats["cooccurrence_nnz"]:,} |
| ItemCF 完整相似度 NNZ（Top-K 前） | {item_cf_stats["similarity_nnz"]:,} |
| ItemCF Top-K 相似度 NNZ | {item_cf_stats["top_k_nnz"]:,} |
| ItemCF Top-K 内存 | {item_cf_stats["top_k_memory_bytes"] / (1024 * 1024):.2f} MB |
| ItemCF 对称性最大误差 | {item_cf_stats["symmetry_max_abs_diff"]:.3e} |
| UserCF 归一化用户矩阵 NNZ | {user_cf_stats["normalized_user_matrix"]["nnz"]:,} |
| UserCF 归一化矩阵内存 | {
        user_cf_stats["normalized_user_matrix"]["memory_bytes"]
        / (1024 * 1024):.2f} MB |
| UserCF 是否创建 dense 用户相似矩阵 | {
        user_cf_stats["dense_user_similarity_created"]
    } |

ItemCF/UserCF 的核心计算均使用 SciPy 稀疏矩阵；没有把完整用户/物品相似度矩阵转为 dense。
UserCF 不构建完整 User×User 相似度矩阵，而是对请求用户按需计算稀疏相似度行。

ItemCF 在截断前对完整 Cosine 相似度显式对称化，对角线清理；截断后的邻居列表是
按物品方向保存的 Top-K，不保证每条邻居关系都反向出现。`similar_items()` 按当前
物品的 Top-K 方向返回。

## 6. 冷启动与边界行为

- Train 无正反馈电影：{unsupported} 部；它们不产生 Popular 热度或协同过滤相似度。
- 未知用户、无 Train 历史、无正反馈、无相似邻居、无候选等情况返回空结果，并在请求原因中记录。
- 不实现复杂冷启动策略、Popular fallback、ALS、多路融合、排序、MMR 或前端。
- 本阶段尚未计算 Recall/NDCG 等离线指标；这些属于后续评估阶段。

## 7. 测试

测试覆盖统一接口、Popular 热度与并列、ItemCF 手算与 dense 参考、UserCF 手算、稀疏性、Top-K、缓存、数据泄漏、冷启动、重复运行和真实数据召回。具体 pytest 输出见 Batch 3 验收报告。

## 8. 复现

```bash
python scripts/run_batch3_recall.py
python -m pytest -q
```

随机种子：{config["project"]["seed"]}。用户抽样为确定性等间隔抽样，不使用随机召回切分。
"""
    return report
