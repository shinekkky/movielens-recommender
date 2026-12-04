"""Static report figures for Batch 1 (light surface, validated palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from src.data.cleaning import CleanedData

# Reference categorical palette (validated), light surface.
SERIES_1 = "#257de0"  # blue
SERIES_2 = "#f47230"  # orange
SURFACE = "#ffffff"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
BASELINE = "#c2c2c2"

# Ordinal blue ramp; on light surface start no lighter than step 250.
ORDINAL = ["#84b9f3", "#6aabf1", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]


def setup_matplotlib() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    cjk_candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
    ]
    chosen = [name for name in cjk_candidates if name in available]
    plt.rcParams.update(
        {
            "font.sans-serif": chosen + ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "axes.grid": True,
            "axes.axisbelow": True,
        }
    )


def _style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BASELINE)
    ax.spines["bottom"].set_color(BASELINE)
    ax.tick_params(axis="both", length=0)
    ax.grid(axis=grid_axis)
    ax.grid(axis="x" if grid_axis == "y" else "y", visible=False)


def _thousands(value: float, _pos: int) -> str:
    if abs(value) >= 1000:
        scaled = value / 1000
        return f"{scaled:.0f}k" if scaled.is_integer() else f"{scaled:.1f}k"
    return f"{value:.0f}"


def _bar_labels(
    ax: plt.Axes,
    bars,
    labels: list[str],
    horizontal: bool = False,
    padding_ratio: float = 0.012,
    fontsize: float = 8.2,
) -> None:
    if horizontal:
        xmax = max(bar.get_width() for bar in bars) or 1
        pad = xmax * padding_ratio
        for bar, label in zip(bars, labels):
            ax.text(
                bar.get_width() + pad,
                bar.get_y() + bar.get_height() / 2,
                label,
                va="center",
                ha="left",
                fontsize=fontsize,
                color=INK_SECONDARY,
            )
    else:
        ymax = max(bar.get_height() for bar in bars) or 1
        pad = ymax * padding_ratio
        for bar, label in zip(bars, labels):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + pad,
                label,
                va="bottom",
                ha="center",
                fontsize=fontsize,
                color=INK_SECONDARY,
            )


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def _fig_rating_distribution(
    tables: dict[str, pd.DataFrame], stats: dict, out_dir: Path
) -> Path:
    dist = tables["rating_distribution"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    colors = ORDINAL[: len(dist)]
    bars = ax.bar(
        dist["rating"].astype(str),
        dist["count"],
        color=colors,
        width=0.64,
        edgecolor=SURFACE,
        linewidth=2,
    )
    _bar_labels(
        ax, bars, [f"{c:,}\n{s:.1%}" for c, s in zip(dist["count"], dist["share"])]
    )
    overview = stats["overview"]
    ax.set_title("评分分值分布", loc="left", pad=12)
    ax.set_xlabel("评分（1–5 星）")
    ax.set_ylabel("评分数")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.set_ylim(0, dist["count"].max() * 1.22)
    ax.text(
        0.995,
        0.96,
        f"均值 {overview['rating_mean']:.2f}｜≥4 分占比 {overview['positive_share']:.1%}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
    )
    _style_axes(ax)
    return _save(fig, out_dir / "fig01_rating_distribution.png")


def _fig_monthly_activity(
    tables: dict[str, pd.DataFrame], stats: dict, out_dir: Path
) -> Path:
    monthly = tables["monthly_activity"]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(monthly))
    ax.bar(
        x,
        monthly["n_ratings"],
        color=SERIES_1,
        width=0.72,
        edgecolor=SURFACE,
        linewidth=1.2,
    )
    peak_idx = int(monthly["n_ratings"].idxmax())
    ax.annotate(
        f"峰值 {monthly.loc[peak_idx, 'month']}\n{monthly.loc[peak_idx, 'n_ratings']:,} 条",
        xy=(peak_idx, monthly.loc[peak_idx, "n_ratings"]),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        fontsize=8.5,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK_SECONDARY, "linewidth": 0.8},
    )
    tick_idx = list(range(0, len(monthly), 6))
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([monthly.loc[i, "month"] for i in tick_idx], rotation=0)
    ax.set_title("月度评分量变化", loc="left", pad=12)
    ax.set_xlabel("月份")
    ax.set_ylabel("评分数")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.set_ylim(0, monthly["n_ratings"].max() * 1.24)
    ax.text(
        0.995,
        0.96,
        f"覆盖 {stats['time']['n_months']} 个月｜{stats['time']['first_month']} 至 "
        f"{stats['time']['last_month']}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
    )
    _style_axes(ax)
    return _save(fig, out_dir / "fig02_monthly_activity.png")


def _fig_user_activity(
    tables: dict[str, pd.DataFrame], stats: dict, out_dir: Path
) -> Path:
    table = tables["user_activity_bins"]
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    colors = ORDINAL[: len(table)]
    bars = ax.bar(
        table["interactions_bin"],
        table["count"],
        color=colors,
        width=0.68,
        edgecolor=SURFACE,
        linewidth=2,
    )
    _bar_labels(
        ax, bars, [f"{c:,}\n{s:.1%}" for c, s in zip(table["count"], table["share"])]
    )
    summary = stats["users"]["interactions"]
    ax.set_title("用户活跃度分布（按评分条数分箱）", loc="left", pad=12)
    ax.set_xlabel("用户评分数区间")
    ax.set_ylabel("用户数")
    ax.yaxis.set_major_formatter(FuncFormatter(_thousands))
    ax.set_ylim(0, table["count"].max() * 1.22)
    ax.text(
        0.995,
        0.96,
        f"中位数 {summary['p50']:.0f}｜均值 {summary['mean']:.1f}｜最大 {summary['max']:.0f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
    )
    _style_axes(ax)
    return _save(fig, out_dir / "fig03_user_activity.png")


def _fig_movie_popularity(
    data: CleanedData, tables: dict[str, pd.DataFrame], out_dir: Path
) -> Path:
    ratings = data.ratings
    per_movie = (
        ratings.groupby("movie_id")
        .agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean"))
        .reset_index()
    )
    table = tables["movie_popularity_bins"]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    ax1, ax2 = axes
    bars = ax1.bar(
        table["ratings_bin"],
        table["count"],
        color=SERIES_1,
        width=0.66,
        edgecolor=SURFACE,
        linewidth=2,
    )
    _bar_labels(ax1, bars, [f"{c:,}" for c in table["count"]])
    ax1.set_title("电影热度分箱", loc="left", pad=10)
    ax1.set_xlabel("电影评分数区间")
    ax1.set_ylabel("电影数")
    ax1.set_ylim(0, table["count"].max() * 1.18)
    _style_axes(ax1)

    ax2.scatter(
        per_movie["n_ratings"],
        per_movie["mean_rating"],
        s=10,
        color=SERIES_1,
        alpha=0.32,
        linewidths=0.4,
        edgecolors=SURFACE,
    )
    corr = per_movie["n_ratings"].corr(per_movie["mean_rating"])
    ax2.set_xscale("log")
    ax2.set_title("热度与平均评分", loc="left", pad=10)
    ax2.set_xlabel("电影评分数（对数轴）")
    ax2.set_ylabel("平均评分")
    ax2.set_ylim(0.8, 5.2)
    ax2.text(
        0.03,
        0.95,
        f"Pearson r = {corr:.2f}（n={len(per_movie):,}）",
        transform=ax2.transAxes,
        va="top",
        fontsize=9,
        color=INK_SECONDARY,
    )
    _style_axes(ax2, grid_axis="both")
    fig.suptitle(
        "电影热度与口碑分布",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
        y=1.02,
    )
    return _save(fig, out_dir / "fig04_movie_popularity.png")


def _fig_genre_distribution(tables: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    table = tables["genre_stats"].sort_values("n_ratings", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.4), sharey=True)
    ax1, ax2 = axes
    colors = SERIES_1
    bars1 = ax1.barh(
        table["genre"],
        table["n_movies_in_catalog"],
        color=colors,
        height=0.66,
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    _bar_labels(
        ax1,
        bars1,
        [f"{v:,}" for v in table["n_movies_in_catalog"]],
        horizontal=True,
        fontsize=7.8,
    )
    ax1.set_title("各类型电影数量（目录）", loc="left", pad=10)
    ax1.set_xlabel("电影数")
    ax1.set_xlim(0, table["n_movies_in_catalog"].max() * 1.18)
    _style_axes(ax1, grid_axis="x")

    bars2 = ax2.barh(
        table["genre"],
        table["n_ratings"],
        color=colors,
        height=0.66,
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    _bar_labels(
        ax2,
        bars2,
        [f"{v / 1000:.0f}k" for v in table["n_ratings"]],
        horizontal=True,
        fontsize=7.8,
    )
    ax2.set_title("各类型评分数（含多类型重复计数）", loc="left", pad=10)
    ax2.set_xlabel("评分数")
    ax2.xaxis.set_major_formatter(FuncFormatter(_thousands))
    ax2.set_xlim(0, table["n_ratings"].max() * 1.16)
    _style_axes(ax2, grid_axis="x")
    fig.suptitle(
        "电影类型分布",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
        y=1.01,
    )
    return _save(fig, out_dir / "fig05_genre_distribution.png")


def _fig_genre_quality(
    tables: dict[str, pd.DataFrame], stats: dict, out_dir: Path
) -> Path:
    table = tables["genre_stats"].sort_values("mean_rating", ascending=True)
    overall = stats["overview"]["rating_mean"]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    y = np.arange(len(table))
    ax.axvline(overall, color=INK_SECONDARY, linewidth=1.0, zorder=1)
    ax.scatter(
        table["mean_rating"],
        y,
        s=44,
        color=SERIES_1,
        zorder=3,
        edgecolors=SURFACE,
        linewidths=1.4,
    )
    for yi, mean, count in zip(y, table["mean_rating"], table["n_ratings"]):
        ax.text(
            mean + 0.035,
            yi,
            f"{mean:.2f}  (n={count:,})",
            va="center",
            ha="left",
            fontsize=8,
            color=INK_SECONDARY,
            zorder=4,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.0},
        )
    ax.set_yticks(y)
    ax.set_yticklabels(table["genre"])
    ax.set_xlim(3.0, 4.5)
    ax.text(
        overall,
        1.01,
        f"整体均值 {overall:.2f}",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8.5,
        color=INK_SECONDARY,
    )
    ax.set_title("各类型平均评分（横线为整体均值）", loc="left", pad=18)
    ax.set_xlabel("平均评分")
    _style_axes(ax, grid_axis="x")
    return _save(fig, out_dir / "fig06_genre_mean_rating.png")


def _fig_demographics(tables: dict[str, pd.DataFrame], out_dir: Path) -> Path:
    gender = tables["gender_distribution"]
    age = tables["age_distribution"]
    occupation = tables["occupation_distribution"].head(10)

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.5))
    ax1, ax2, ax3 = axes

    bars1 = ax1.bar(
        gender["gender"],
        gender["count"],
        color=SERIES_1,
        width=0.55,
        edgecolor=SURFACE,
        linewidth=2,
    )
    _bar_labels(
        ax1,
        bars1,
        [f"{c:,}\n{s:.1%}" for c, s in zip(gender["count"], gender["share"])],
    )
    ax1.set_title("性别", loc="left", pad=10)
    ax1.set_ylabel("用户数")
    ax1.set_ylim(0, gender["count"].max() * 1.2)
    ax1.yaxis.set_major_formatter(FuncFormatter(_thousands))
    _style_axes(ax1)

    colors = ORDINAL[: len(age)]
    bars2 = ax2.bar(
        age["age_label"],
        age["count"],
        color=colors,
        width=0.68,
        edgecolor=SURFACE,
        linewidth=2,
    )
    _bar_labels(ax2, bars2, [f"{s:.0%}" for s in age["share"]], fontsize=7.6)
    ax2.set_title("年龄", loc="left", pad=10)
    ax2.set_ylim(0, age["count"].max() * 1.2)
    ax2.tick_params(axis="x", rotation=35)
    ax2.yaxis.set_major_formatter(FuncFormatter(_thousands))
    _style_axes(ax2)

    occ = occupation.sort_values("count", ascending=True)
    bars3 = ax3.barh(
        occ["occupation_label"],
        occ["count"],
        color=SERIES_1,
        height=0.66,
        edgecolor=SURFACE,
        linewidth=1.5,
    )
    _bar_labels(
        ax3, bars3, [f"{c:,}" for c in occ["count"]], horizontal=True, fontsize=7.4
    )
    ax3.set_title("职业 Top 10", loc="left", pad=10)
    ax3.set_xlim(0, occ["count"].max() * 1.2)
    _style_axes(ax3, grid_axis="x")

    fig.suptitle(
        "用户人口统计分布",
        x=0.012,
        ha="left",
        fontsize=13,
        fontweight="bold",
        color=INK,
        y=1.02,
    )
    return _save(fig, out_dir / "fig07_user_demographics.png")


def generate_figures(
    data: CleanedData, stats: dict, tables: dict[str, pd.DataFrame], out_dir: str | Path
) -> list[Path]:
    setup_matplotlib()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        _fig_rating_distribution(tables, stats, out_dir),
        _fig_monthly_activity(tables, stats, out_dir),
        _fig_user_activity(tables, stats, out_dir),
        _fig_movie_popularity(data, tables, out_dir),
        _fig_genre_distribution(tables, out_dir),
        _fig_genre_quality(tables, stats, out_dir),
        _fig_demographics(tables, out_dir),
    ]
    return paths
