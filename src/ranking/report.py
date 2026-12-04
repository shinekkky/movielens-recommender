"""Batch 5 ranking experiment report."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.evaluation.recall_evaluator import EvaluationSummary
from src.ranking.config import RankingConfig
from src.ranking.dataset import GlobalWindow
from src.ranking.feature_schema import FEATURE_NAMES
from src.ranking.train_data import TrainingDataset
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
            rows.append(
                [
                    algorithm,
                    k,
                    _fmt(values.get("recall")),
                    _fmt(values.get("precision")),
                    _fmt(values.get("ndcg")),
                    _fmt(values.get("hit_rate")),
                    _fmt(summary.coverage.get(k)),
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
                        values.get("evaluated_users"),
                        _fmt(values.get("recall")),
                        _fmt(values.get("precision")),
                        _fmt(values.get("ndcg")),
                        _fmt(values.get("hit_rate")),
                    ]
                )
    return rows


def build_batch5_markdown_report(
    *,
    config: Config,
    ranking_config: RankingConfig,
    windows: list[GlobalWindow],
    training: TrainingDataset,
    candidate_stats: dict[str, Any],
    candidate_user_stats: pd.DataFrame,
    feature_stats: dict[str, Any],
    summaries: dict[str, EvaluationSummary],
    candidate_pool: dict[str, Any],
    ranker_metadata: dict[str, dict[str, Any]],
    experiment_id: str,
    elapsed_seconds: float,
    performance: dict[str, Any],
) -> str:
    """Render a truthful report from actual Batch 5 outputs."""
    window_rows = [
        [
            window.window_id,
            window.cutoff_timestamp,
            window.window_end_timestamp,
            window.stats["history_rows"],
            window.stats["label_rows"],
            window.stats["trainable_users"],
            window.stats["excluded_users"],
            window.stats["excluded_reason_counts"],
        ]
        for window in windows
    ]
    candidate_summary = candidate_stats.get("candidate_count_summary", {})
    source_counts = candidate_stats.get("source_candidate_counts", {})
    metrics_rows = _metrics_rows(summaries)
    segment_rows = _segment_rows(summaries)
    feature_rows = [
        [
            name,
            _fmt(feature_stats.get("features", {}).get(name, {}).get("missing_rate")),
            _fmt(feature_stats.get("features", {}).get(name, {}).get("mean")),
            _fmt(feature_stats.get("features", {}).get(name, {}).get("std")),
            _fmt(feature_stats.get("features", {}).get(name, {}).get("min")),
            _fmt(feature_stats.get("features", {}).get(name, {}).get("max")),
        ]
        for name in FEATURE_NAMES
    ]
    model_rows = [
        [
            name,
            metadata.get("model_version"),
            metadata.get("feature_version"),
            metadata.get("training_sample_count"),
            metadata.get("positive_sample_count"),
            metadata.get("negative_sample_count"),
            _fmt(metadata.get("training_duration_ms"), 1),
            _fmt(
                performance.get("rankers", {})
                .get(name, {})
                .get("training_peak_memory_mb"),
                2,
            ),
            metadata.get("model_size_bytes"),
        ]
        for name, metadata in ranker_metadata.items()
    ]
    candidate_stats_rows = [
        ["用户数", candidate_stats.get("users_queried")],
        ["有候选用户数", candidate_stats.get("users_with_candidates")],
        ["无候选用户数", candidate_stats.get("users_without_candidates")],
        ["唯一候选数", candidate_stats.get("unique_candidates")],
        ["去重前候选数", candidate_stats.get("candidates_before_dedup")],
        ["去重移除数", candidate_stats.get("deduplicated_removed")],
        ["每用户候选数均值", _fmt(candidate_summary.get("mean"), 2)],
        ["每用户候选数中位数", _fmt(candidate_summary.get("median"), 2)],
        ["每用户候选数 P90", _fmt(candidate_summary.get("p90"), 2)],
        ["每用户候选数 P95", _fmt(candidate_summary.get("p95"), 2)],
        [
            "每用户候选数最小/最大",
            f"{candidate_summary.get('min')} / {candidate_summary.get('max')}",
        ],
        ["各召回源候选数", source_counts],
        [
            "候选来源数量分布",
            candidate_stats.get("candidate_source_count_distribution"),
        ],
        [
            "有 Validation 正反馈但候选集未命中的用户数",
            candidate_stats.get("users_without_label_positive"),
        ],
        [
            "候选池 Recall（均值）",
            _fmt(candidate_pool.get("mean_candidate_pool_recall")),
        ],
    ]
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"""# Batch 5 特征工程与排序实验报告

- 生成时间：{now}
- 实验 ID：`{experiment_id}`
- 数据集：MovieLens 1M（Batch 1 清洗、Batch 2 用户内时间切分）
- 训练边界：Batch 2 的 **Train** 内全局滚动窗口；Test 全程封存
- 特征版本：`{ranking_config.feature_version}`
- 随机种子：{ranking_config.random_seed}
- 总耗时：{elapsed_seconds:.2f}s

## 1. 完成内容

本阶段实现：全局滚动时间窗口、内部召回候选生成、用户/物品/交互/召回特征、候选内负采样、Logistic Regression 与 LightGBM 排序器、统一排序服务、复用 Batch 4 指标的离线评测、完整候选统计与实验记录。

## 2. 全局时间边界与防泄漏

这不是逐用户切分：每个窗口的 cutoff 是全局时间点，所有用户的 history 都严格满足
`timestamp < cutoff`，标签只来自 `[cutoff, cutoff + {
        ranking_config.label_window_days
    }d)`
且仍在 Train 内。因此用户 A 的特征/召回模型不会使用任何晚于其预测截止点的用户 B 行为。

{
        _md_table(
            [
                "窗口",
                "cutoff (unix)",
                "label_end (unix)",
                "history 行",
                "label 行",
                "可训练用户",
                "排除用户",
                "排除原因",
            ],
            window_rows,
        )
    }

- 所有候选在 window.history 快照上生成；特征统计只从该快照计算。
- 标签只从 label_window 的 rating>=4 构造；label_window 的行不进入特征或召回。
- Validation 仅在完整 Train 召回后用于评估；Test 未被加载。
- 候选内负样本是“未观测候选”，不是用户明确不喜欢；负采样比例
  {ranking_config.negative_sampling_ratio}。
- 代码边界：`src/ranking/dataset.py`、`src/ranking/features.py`、
  `src/ranking/train_data.py`；测试 `tests/test_ranking_leakage.py`。

## 3. 训练数据与正负样本

- 训练窗口数：{len(windows)}
- 训练样本数：{len(training.features):,}
- 正样本数：{int(training.labels.sum()):,}
- 负样本数：{int((training.labels == 0).sum()):,}
- 正样本比例：{float(training.labels.mean()):.2%}
- 用户组数：{int(training.groups.nunique()):,}

窗口级候选/采样统计：

{
        _md_table(
            ["窗口", "候选数", "去重前", "正候选", "负候选", "采样后", "无正候选用户"],
            [
                [
                    row.get("window_id"),
                    row.get("unique_candidates"),
                    row.get("candidates_before_dedup"),
                    row.get("positive_candidate_count"),
                    row.get("negative_candidate_count"),
                    sampling.get("rows_after"),
                    sampling.get("users_without_positive_candidates"),
                ]
                for row, sampling in zip(
                    training.candidate_stats, training.sampling_stats, strict=False
                )
            ],
        )
    }

## 4. 特征清单与统计

共 {len(FEATURE_NAMES)} 个特征，固定顺序，版本 `{ranking_config.feature_version}`。

{_md_table(["特征", "缺失率", "均值", "标准差", "最小", "最大"], feature_rows)}

缺失处理：召回来源缺失保留 NaN 并同时输出 `*_present` 指示位；用户/物品/交互缺失按
schema 中的规则处理（0 或 NaN），树模型直接使用 NaN，LR 使用常数 0 缺失填补并附加
缺失指示列。特征矩阵不包含 label、user_id、movie_id 或未来字段。

## 5. 排序模型

{
        _md_table(
            [
                "模型",
                "版本",
                "特征版本",
                "训练样本",
                "正样本",
                "负样本",
                "训练 ms",
                "峰值 MB",
                "模型字节",
            ],
            model_rows,
        )
    }

模型参数来自 `configs/ranking.yaml`；模型保存于 `artifacts/ranking/models/`。
LR 参数：`{ranking_config.lr}`。
LightGBM 参数：`{ranking_config.lightgbm}`。
LR 使用类别权重和固定随机种子；LightGBM 使用固定随机种子和固定参数，
输出概率作为排序分数。保存/加载测试验证预测结果一致。

## 6. 排序前后指标对比

候选集合固定后，单路/融合基线与排序模型使用相同或各自的候选来源；Ranker 只在已有
候选集合内重排，不会扩大候选覆盖范围。候选池 Recall（所有召回来源并集）
= {_fmt(candidate_pool.get("mean_candidate_pool_recall"))}。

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
            metrics_rows,
        )
    }

## 7. 用户分层结果

分层仅使用 Train 正反馈历史长度（短/中/长），不使用 Validation/Test。

{
        _md_table(
            ["算法", "分层", "K", "用户数", "Recall", "Precision", "NDCG", "HitRate"],
            segment_rows,
        )
    }

## 8. 候选集统计（完整评估用户）

{_md_table(["项目", "数值"], candidate_stats_rows)}

每用户候选统计保存在实验目录的 `candidate_user_stats.csv`，候选来源数量、去重前后
数量和来源贡献均来自实际评估用户，不是单用户探针。

Batch 4 的 `metrics.csv` 已经完整包含 @10/@20 的 Recall/Precision/NDCG/HitRate/
Coverage；Batch 4 的 candidate_count 只是探针用户值的问题，已由本阶段的完整
评估用户候选统计补齐，未修改 Batch 4 历史实验结果。

## 9. 性能

{
        _md_table(
            ["阶段", "耗时 ms", "峰值 MB"],
            [
                [
                    name,
                    _fmt(value.get("duration_ms"), 1),
                    _fmt(value.get("peak_memory_mb"), 2),
                ]
                for name, value in performance.get("stages", {}).items()
            ],
        )
    }

模型训练/推理详情见 `performance.json` 和 `experiment.json`。

## 10. 数据泄漏检查结论

- 训练候选只由 window.history 快照的 Popular/ItemCF/UserCF/ALS 生成。
- 训练特征的用户、物品、交互统计只由 window.history 计算；label_window 不进入特征。
- 负样本只从候选集合中抽取，不使用全目录随机负样本。
- Validation 标签只用于评估；Test 不参与训练、特征、模型选择或调参。
- 对窗口边界有显式断言：history.max(timestamp) < cutoff，label_window 的 timestamp
  均落在 [cutoff, end)。
- 若排序模型效果不如 Weighted/UserCF，报告如实展示，不隐藏较差结果。

## 11. 已知限制

- 全局窗口取 Train 时间范围分位点；窗口数量、标签窗长度和最小历史数由配置决定。
- 冷门物品的特征统计稀疏，LR 的缺失填补可能弱于树模型处理 NaN 的能力。
- 候选集合来自 Batch 3/4 的四路召回；排序无法召回候选集合之外的物品，候选池 Recall
  是排序指标的上界参考。
- 本阶段不实现 LightGBMRanker group-wise、多路融合调参、MMR、复杂冷启动或前端。
- 未使用 Test 数据进行模型选择或最终汇报。

## 12. 复现

```bash
python scripts/run_batch5_ranking.py
python -m pytest -q
```

输出：`artifacts/ranking/models/`、`artifacts/ranking/datasets/`、
`reports/experiments/batch5/`、`docs/reports/batch5.md`。
"""
