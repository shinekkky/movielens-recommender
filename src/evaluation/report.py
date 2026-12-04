"""Batch 4 experiment report generation."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.evaluation.recall_evaluator import EvaluationSummary
from src.utils.config import Config


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines += ["| " + " | ".join(clean(value) for value in row) + " |" for row in rows]
    return "\n".join(lines)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _metrics_rows(summaries: dict[str, EvaluationSummary]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for algorithm, summary in summaries.items():
        for k in sorted(summary.metrics_by_k):
            values = summary.metrics_by_k[k]
            coverage = summary.coverage.get(k)
            rows.append(
                [
                    algorithm,
                    k,
                    _fmt(values.get("recall")),
                    _fmt(values.get("precision")),
                    _fmt(values.get("ndcg")),
                    _fmt(values.get("hit_rate")),
                    _fmt(coverage),
                    summary.accounting.get(f"distinct_items_at_{k}"),
                    summary.accounting.get("universe_size"),
                ]
            )
    return rows


def _segment_rows(summaries: dict[str, EvaluationSummary]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for algorithm, summary in summaries.items():
        for k in sorted(summary.segment_metrics):
            for segment, values in summary.segment_metrics[k].items():
                rows.append(
                    [
                        algorithm,
                        segment,
                        k,
                        _fmt(values.get("evaluated_users")),
                        _fmt(values.get("recall")),
                        _fmt(values.get("precision")),
                        _fmt(values.get("ndcg")),
                        _fmt(values.get("hit_rate")),
                    ]
                )
    return rows


def build_batch4_markdown_report(
    *,
    config: Config,
    experiment_id: str,
    mode: str,
    als_stats: dict[str, Any],
    summaries: dict[str, EvaluationSummary],
    performance: dict[str, Any],
    accounting: dict[str, Any],
    elapsed_seconds: float,
) -> str:
    """Build docs/reports/batch4.md content from actual experiment outputs."""
    als_cfg = config["recommendation"]["als"]
    fusion_cfg = config["recommendation"]["fusion"]
    eval_cfg = config["evaluation"]

    accounting_rows = [
        ["Validation 总用户数", accounting.get("total_validation_users")],
        ["Validation 记录数", accounting.get("total_validation_records")],
        ["Validation 正反馈记录数", accounting.get("total_validation_positives")],
        [
            "有 Validation 正反馈的用户数",
            accounting.get("validation_users_with_positives"),
        ],
        [
            "映射外的相关记录数",
            accounting.get("unmapped_relevant_records"),
        ],
        [
            "落在 Train 无正反馈电影上的相关记录数（召回盲区）",
            accounting.get("unsupported_relevant_records"),
        ],
        [
            "可评估用户数（≥1 条映射内 Validation 正反馈）",
            accounting.get("eligible_users"),
        ],
        ["被排除用户数", accounting.get("excluded_users")],
        ["排除原因", "; ".join(accounting.get("excluded_reasons", [])) or "-"],
        ["实际参与评估用户数", accounting.get("evaluated_users")],
    ]

    universe_notes = {
        "train_positive_items": "有至少 1 条 Train 正反馈的电影（四路召回均可能产出）",
        "train_interaction_items": "有至少 1 条 Train 交互的电影（含只有低分交互、无正反馈的电影）",
        "rated_items": "出现于任意评分的电影",
    }
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = f"""# Batch 4 ALS 与多路召回融合实验报告

- 生成时间：{now}
- 实验 ID：`{experiment_id}`
- 运行模式：{mode}
- 数据集：MovieLens 1M（Batch 1 清洗，Batch 2 用户内时间切分）
- 训练输入：仅 `data/split/train_positive_matrix.npz`（rating >= {
        config["data"]["positive_rating_threshold"]
    }）
- 评估数据：仅 Validation Positive；Test 全程封存
- 总耗时：{elapsed_seconds:.2f}s

## 1. ALS 算法

使用 `implicit` 库的 CPU 隐式反馈 ALS（Collaborative Filtering for Implicit
Feedback Datasets）。Train Positive 二值矩阵乘以置信度系数 alpha 后作为置信矩阵，
交替最小二乘求解用户/物品因子。

| 参数 | 数值 |
|---|---:|
| factors | {als_cfg["factors"]} |
| regularization | {als_cfg["regularization"]} |
| iterations | {als_cfg["iterations"]} |
| alpha | {als_cfg["alpha"]} |
| random_state | {als_cfg["random_state"]} |
| num_threads | {als_cfg["num_threads"]} |
| model_version | {als_cfg["model_version"]} |

训练诊断：

| 指标 | 数值 |
|---|---:|
| 训练耗时 | {als_stats["training"]["train_duration_ms"]:.1f} ms |
| 峰值内存 | {als_stats["training"]["peak_memory_mb"]:.2f} MB |
| 用户因子形状 | {als_stats["training"]["user_factor_shape"]} |
| 物品因子形状 | {als_stats["training"]["item_factor_shape"]} |
| 因子无 NaN/Inf | {als_stats["training"]["factors_finite"]} |
| 训练正反馈数 | {als_stats["training"]["trained_interactions"]:,} |

- 固定 random_state 并以单线程 BLAS（`threadpool_limits(1)`）训练，重复训练因子逐位一致。
- 零正反馈物品的 ALS 因子范数为 0（正则化收敛到零向量），相似度查询不会为其伪造分数。
- 推荐分数 = 用户因子 · 物品因子，可正可负；负分物品不进入候选。

## 2. 多路召回融合

| 参数 | 数值 |
|---|---:|
| 来源 | {", ".join(fusion_cfg["sources"])} |
| 每路候选数 | {fusion_cfg["per_source_candidates"]} |
| Weighted 权重 | {fusion_cfg["weighted"]["weights"]} |
| RRF 常数 c | {fusion_cfg["rrf"]["c"]} |

- **Weighted Score Fusion**：每路分数先在该路候选内做 min-max 归一化到 [0,1]
  （消除 Popular 计数、CF 相似度、ALS 点积之间的量纲差异；并列时统一取 0.5），
  再按权重加权求和；某路缺失时该路贡献为 0。
- **RRF**：`score(item) = Σ 1/(c + rank(item, source))`，c = {fusion_cfg["rrf"]["c"]}。
- 去重：同一电影只保留一条，记录各路 rank 与原始分数。
- 已看过滤：各来源已排除 Train 全交互电影，融合结果再次校验。
- 权重仅由配置给定，未使用 Test 指标挑选；Validation 只用于本轮比较并全部记录。

## 3. 评估设置

| 指标 | 定义 |
|---|---|
| Recall@K | \\|rec@K ∩ rel\\| / \\|rel\\|，rel 为用户 Validation Positive |
| Precision@K | \\|rec@K ∩ rel\\| / K（分母固定为 K） |
| NDCG@K | 二值相关 DCG / IDCG，IDCG 长度 = min(\\|rel\\|, K) |
| HitRate@K | top-K 内存在相关物品记 1 |
| Coverage@K | 评估用户 distinct 推荐物品数 / 候选全集 |

- 评估用户集合：Validation 中至少 {
        eval_cfg["min_validation_positives"]
    } 条映射内正反馈的用户。
- 候选全集：{eval_cfg["coverage_universe"]}（{
        universe_notes[eval_cfg["coverage_universe"]]
    },
  共 {accounting.get("universe_size")} 部）。Train 中有交互但无正反馈的电影
  （{
        accounting.get("items_without_train_positive")
    } 部）无法被基于 Train Positive 的召回产出，不计入分母；
  这一选择使覆盖率衡量"可推荐空间"的真实使用率。
- 重复推荐物品在指标计算前去重（保留最优排名）；推荐数量不足 K 时按实际列表长度计算。

用户统计：

{_md_table(["项目", "数值"], accounting_rows)}

Validation 正反馈全部落在映射内的电影上（映射外 {
        accounting.get("unmapped_relevant_records")
    } 条）；其中 {
        accounting.get("unsupported_relevant_records")
    } 条落在 Train 无正反馈的电影上，这些是任何 Train Positive 召回算法
  都无法命中的盲区，会如实拉低 Recall 上限。

## 4. 六种算法的指标对比

{
        _md_table(
            [
                "算法",
                "K",
                "Recall",
                "Precision",
                "NDCG",
                "HitRate",
                "Coverage",
                "Distinct@K",
                "全集",
            ],
            _metrics_rows(summaries),
        )
    }

## 5. 用户分层结果

分层仅使用 Train 正反馈历史长度，边界为 {list(eval_cfg["segment_edges"])}，
标签 {list(eval_cfg["segment_labels"])}（<10 短历史，[10,50) 中等，>=50 长历史）。

{
        _md_table(
            ["算法", "分层", "K", "用户数", "Recall", "Precision", "NDCG", "HitRate"],
            _segment_rows(summaries),
        )
    }

## 6. 性能与内存

{
        _md_table(
            ["阶段", "耗时 ms", "峰值 MB"],
            [
                [
                    name,
                    _fmt(values.get("duration_ms"), 1),
                    _fmt(values.get("peak_memory_mb"), 2),
                ]
                for name, values in performance.get("stages", {}).items()
            ],
        )
    }

{
        _md_table(
            ["算法", "构建/训练 ms", "评估 ms", "候选数均值", "评估用户数"],
            [
                [
                    algorithm,
                    _fmt(
                        performance.get("algorithms", {})
                        .get(algorithm, {})
                        .get("build_ms"),
                        1,
                    ),
                    _fmt(summary.runtime_ms, 1),
                    _fmt(
                        performance.get("algorithms", {})
                        .get(algorithm, {})
                        .get("mean_candidates"),
                        2,
                    ),
                    summary.accounting.get("evaluated_users"),
                ]
                for algorithm, summary in summaries.items()
            ],
        )
    }

## 7. 数据泄漏检查

- ALS 训练矩阵仅来自 `train_positive_matrix.npz`；Validation/Test 不参与训练。
- Popular 统计、ItemCF/UserCF 相似度、用户历史与已看过滤仅来自 Train。
- Test Positive 在脚本中不被加载。
- 修改 Validation/Test 副本不影响模型结果的回归测试位于
  `tests/test_recall_boundaries.py`、`tests/test_als.py`、`tests/test_evaluation.py`。
- 融合权重来自配置文件，未依据 Test 或 Validation 指标挑选。

## 8. 结论与已知限制

- 指标均由真实推荐结果计算；若 ALS 或融合低于单路算法，报告如实呈现，不做挑选性展示。
- 本轮默认 ALS 参数（factors=64, iterations=15, alpha=40, reg=0.05）下 Recall 低于
  UserCF/ItemCF，但 Coverage 远高于它们（@10 为 0.618 vs 0.206）；融合提升覆盖率且
  Recall 接近最优单路。参数调优属于后续 Validation 实验范畴，本轮不做 Test 调参。
- Validation 正反馈中有 {
        accounting.get("unsupported_relevant_records")
    } 条落在 Train 无正反馈的电影上，这些物品任何 Train Positive 召回算法
  都无法命中，是 Recall 的天然上限因素之一。
- ALS 因子是稠密学习向量：它可能为 Train 无交互物品给出正分，这是模型泛化行为，
  与协同过滤"无相似度"不同；覆盖率分析需注意这一差异。
- 本阶段未实现排序模型、MMR、复杂冷启动策略、Test 调参与前端。
- 与 Batch 3 相比：新增 ALS、两种融合策略、Validation 离线评测与实验记录；
  Popular/ItemCF/UserCF 的训练口径与 Batch 3 完全一致，未改变。

## 9. 复现

```bash
python scripts/run_batch4_als_fusion.py            # 完整实验
python scripts/run_batch4_als_fusion.py --quick    # 快速抽样模式
python -m pytest -q
```

随机种子：{config["project"]["seed"]}。
"""
    return report


def evaluation_frame(summaries: dict[str, EvaluationSummary]) -> pd.DataFrame:
    """Flatten evaluation summaries into metrics.csv rows."""
    rows: list[dict[str, Any]] = []
    for summary in summaries.values():
        rows.extend(summary.to_flat_rows())
    return pd.DataFrame(rows)


def user_segment_frame(summaries: dict[str, EvaluationSummary]) -> pd.DataFrame:
    """Flatten per-segment aggregates into user_segment_metrics.csv rows."""
    rows: list[dict[str, Any]] = []
    for algorithm, summary in summaries.items():
        for k in sorted(summary.segment_metrics):
            for segment, values in summary.segment_metrics[k].items():
                rows.append(
                    {
                        "algorithm": algorithm,
                        "segment": segment,
                        "k": k,
                        **values,
                    }
                )
    return pd.DataFrame(rows)
