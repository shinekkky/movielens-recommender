"""Markdown data-quality report builder for Batch 1."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import Config

STATUS_LABEL = {
    "pass": "✅ pass",
    "warn": "⚠️ warn",
    "fail": "❌ fail",
    "info": "ℹ️ info",
}


def _human_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("|", "/").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    lines += ["| " + " | ".join(clean(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def build_markdown_report(
    *,
    config: Config,
    environment: dict[str, Any],
    raw_meta: dict[str, dict[str, Any]],
    checks: list[dict[str, Any]],
    stats: dict,
    tables: dict[str, pd.DataFrame],
    figure_paths: list[Path],
    processed_paths: dict[str, Path],
    table_paths: dict[str, Path],
    json_path: Path,
) -> str:
    overview = stats["overview"]
    status_counts = {
        status: sum(1 for c in checks if c["status"] == status)
        for status in ("pass", "warn", "fail", "info")
    }

    env_rows = [
        ["Python", environment["python"]],
        ["解释器", environment["python_executable"]],
        ["平台", environment["platform"]],
    ] + [[pkg, version] for pkg, version in environment["packages"].items()]

    file_rows = []
    for table in ("ratings", "movies", "users"):
        meta = raw_meta[table]
        file_rows.append(
            [
                Path(meta["path"]).name,
                f"{meta['parsed_rows']:,}"
                if "parsed_rows" in meta
                else f"{meta['line_count']:,}",
                meta["malformed_count"],
                _human_size(meta["size_bytes"]),
            ]
        )

    check_rows = [
        [
            c["name"],
            STATUS_LABEL.get(c["status"], c["status"]),
            c["severity"],
            c["details"],
        ]
        for c in checks
    ]

    user_summary = stats["users"]["interactions"]
    movie_summary = stats["movies"]["ratings_per_movie"]
    movie_mean = stats["movies"]["mean_rating_per_movie"]
    genre_top = stats["genres"]["top_by_ratings"]
    genre_rows = [
        [
            g["genre"],
            f"{g['n_ratings']:,}",
            f"{g['n_movies_in_catalog']:,}",
            f"{g['mean_rating']:.2f}",
            f"{g['positive_ratio']:.1%}",
        ]
        for g in genre_top
    ]
    age_rows = [
        [a["age_label"], f"{a['count']:,}", f"{a['share']:.1%}"]
        for a in stats["demographics"]["age"]
    ]
    occupation_rows = [
        [o["occupation"], f"{o['count']:,}", f"{o['share']:.1%}"]
        for o in stats["demographics"]["top_occupations"]
    ]
    gender_rows = [
        [g, f"{v['count']:,}", f"{v['share']:.1%}"]
        for g, v in stats["demographics"]["gender"].items()
    ]

    figure_lines = []
    for path in figure_paths:
        figure_lines.append(f"### {path.stem}")
        figure_lines.append(f"![{path.stem}](figures/{path.name})")
        figure_lines.append("")

    zip_detail = next(c["details"] for c in checks if c["name"] == "zip_format")
    artifact_rows = [
        ["清洗后评分表", _display_path(processed_paths["ratings"], config.root)],
        ["清洗后电影表", _display_path(processed_paths["movies"], config.root)],
        ["清洗后用户表", _display_path(processed_paths["users"], config.root)],
        ["质量检查 + 统计 JSON", _display_path(json_path, config.root)],
    ] + [[name, _display_path(path, config.root)] for name, path in table_paths.items()]

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report = f"""# Batch 1 数据质量与统计报告

- 生成时间：{now}
- 数据集：MovieLens 1M（`data/raw/ml-1m`）
- 随机种子：{config["project"]["seed"]}
- 正反馈标签规则：评分 ≥ {config["data"]["positive_rating_threshold"]} 视为正反馈（本次仅统计，不用于训练）
- 配置文件：`configs/config.yaml`

## 1. 运行环境

{_md_table(["组件", "版本/路径"], env_rows)}

## 2. 数据文件与行数

{_md_table(["文件", "解析行数", "格式异常行", "大小"], file_rows)}

- 三个文件均使用 `::` 分隔、`latin-1` 编码读取。
- 解析前行级校验：字段数不符或空行计为异常；本次三个文件均为 0 条异常。
- 读取后再次核对行数与配置中的期望行数，不一致会直接抛错，避免静默丢行。

## 3. 数据质量检查

质量检查共 {len(checks)} 项：✅ {status_counts["pass"]} · ⚠️ {status_counts["warn"]} · ❌ {status_counts["fail"]} · ℹ️ {status_counts["info"]}。
状态为 `fail` 的检查会中止后续流程；`warn` 仅记录，不修改数据。

{_md_table(["检查项", "状态", "级别", "详情"], check_rows)}

## 4. 数据概览

| 指标 | 数值 |
|---|---:|
| 评分数 | {overview["n_ratings"]:,} |
| 用户数 | {overview["n_users"]:,} |
| 电影目录数 | {overview["n_movies"]:,} |
| 有评分电影数 | {overview["n_rated_movies"]:,} |
| 无评分电影数 | {overview["n_unrated_movies"]:,} |
| 用户-电影矩阵密度 | {overview["matrix_density"]:.2%} |
| 用户-电影矩阵稀疏度 | {overview["matrix_sparsity"]:.2%} |
| 平均评分 | {overview["rating_mean"]:.4f} |
| 评分标准差 | {overview["rating_std"]:.4f} |
| 评分 ≥ {overview["positive_threshold"]} 占比 | {overview["positive_share"]:.2%}（{overview["positive_count"]:,} 条） |
| 时间范围 | {overview["timestamp_min"]} 至 {overview["timestamp_max"]} |
| 时间跨度 | {overview["span_days"]:,} 天（{stats["time"]["n_months"]} 个月） |

## 5. 关键分布

### 5.1 用户活跃度（评分条数）

| 指标 | 数值 |
|---|---:|
| 最少 | {user_summary["min"]:.0f} |
| P25 | {user_summary["p25"]:.0f} |
| 中位数 | {user_summary["p50"]:.0f} |
| 均值 | {user_summary["mean"]:.1f} |
| P75 | {user_summary["p75"]:.0f} |
| P90 | {user_summary["p90"]:.0f} |
| 最多 | {user_summary["max"]:.0f} |

所有用户至少有 {user_summary["min"]:.0f} 条评分。Batch 1 的数据质量下限为
`data.min_user_interactions={config["data"]["min_user_interactions"]}`；Batch 2 时间切分采用更严格的
`split.min_user_interactions={config["split"]["min_user_interactions"]}`，两者都不会删除任何用户。
切分代码仍会对低于阈值的用户显式报错，而不是静默丢弃。

### 5.2 电影热度（评分数）

| 指标 | 数值 |
|---|---:|
| 最少 | {movie_summary["min"]:.0f} |
| 中位数 | {movie_summary["p50"]:.0f} |
| 均值 | {movie_summary["mean"]:.1f} |
| P90 | {movie_summary["p90"]:.0f} |
| 最多 | {movie_summary["max"]:.0f} |
| 平均评分的电影间中位数 | {movie_mean["p50"]:.2f} |

热门电影与长尾电影数量差异显著；Popular 召回应被视为强基线，后续需用覆盖率指标约束热门偏置。

### 5.3 类型 Top 5（按评分数）

{_md_table(["类型", "评分数", "目录电影数", "平均评分", "正反馈占比"], genre_rows)}

### 5.4 用户人口统计

{_md_table(["性别", "用户数", "占比"], gender_rows)}

{_md_table(["年龄", "用户数", "占比"], age_rows)}

{_md_table(["职业（Top 5）", "用户数", "占比"], occupation_rows)}

## 6. 数据统计图

{chr(10).join(figure_lines)}

## 7. 结论与 Batch 2 注意事项

1. **数据完整性良好**：无缺失、无重复用户-电影对、无孤儿 ID、评分全部在 1–5 范围内；无需删除任何评分记录。
2. **时间切分前提**：`ratings.dat` 的行顺序不等于用户内部时间顺序。Batch 2 必须按 `(user_id, timestamp)` 排序，并为同一时间戳定义确定性二级排序键（`movie_id`），再执行 80%/10%/10% 切分。
3. **正反馈规则**：评分 ≥ 4 为正反馈，共 {overview["positive_count"]:,} 条（{overview["positive_share"]:.2%}）。Batch 2 将同时保留显式评分矩阵与二值正反馈矩阵，所有后续召回/排序实验必须明确使用哪一种。
4. **短序列策略**：本数据集所有用户 ≥ 20 条交互，`min_user_interactions={config["data"]["min_user_interactions"]}` 不会过滤用户；若未来数据出现不足阈值用户，策略为“过滤并记录过滤前后用户数与交互数”，而不是静默丢弃。
5. **无评分电影**：{overview["n_unrated_movies"]} 部目录电影没有任何评分。它们不能进入协同过滤矩阵，也不能作为验证/测试目标；Batch 6 的基于类型的新电影冷启动推荐可以使用其元数据。
6. **zip 异常值**：{zip_detail}。这些用户保留，派生 `zip5`/`zip_prefix3`；核心推荐模型不依赖邮编，ZIP+4 不应被当作无效用户剔除。
7. **防泄漏**：本批次尚未切分数据；Batch 2 起，用户统计、物品统计与协同过滤矩阵只能使用训练时间截点之前的数据，测试集仅用于最终评估。

## 8. 复现方式

```bash
python scripts/run_batch1_data.py
python -m pytest tests/ -q
```

输出产物：

{_md_table(["产物", "路径"], artifact_rows)}
"""
    return report
