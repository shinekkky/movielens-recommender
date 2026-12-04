"""Batch 1 entry point: load -> clean/validate -> stats -> figures -> report."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.cleaning import clean_and_validate
from src.data.loader import load_raw_data
from src.data.plots import generate_figures
from src.data.report import build_markdown_report
from src.data.stats import compute_statistics
from src.utils.config import ensure_directories, load_config, set_global_seed
from src.utils.env import collect_environment
from src.utils.io import save_csv, save_json, save_parquet
from src.utils.logging_utils import get_logger

logger = get_logger("batch1")


def main() -> dict:
    started = time.perf_counter()
    config = load_config()
    set_global_seed(int(config["project"]["seed"]))
    ensure_directories(config)
    logger.info(
        "Config loaded: %s (seed=%s)",
        config.root / "configs/config.yaml",
        config["project"]["seed"],
    )

    logger.info("Loading raw MovieLens files ...")
    raw = load_raw_data(config)
    logger.info(
        "Loaded ratings=%d, movies=%d, users=%d",
        len(raw.ratings),
        len(raw.movies),
        len(raw.users),
    )

    logger.info("Cleaning and running data-quality checks ...")
    cleaned, checks = clean_and_validate(raw, config)
    status_counts = {
        status: sum(1 for c in checks if c["status"] == status)
        for status in ("pass", "warn", "fail", "info")
    }
    logger.info("Quality checks: %s", status_counts)

    processed_dir = config.path("processed_dir")
    processed_paths = {
        "ratings": save_parquet(cleaned.ratings, processed_dir / "ratings.parquet"),
        "movies": save_parquet(cleaned.movies, processed_dir / "movies.parquet"),
        "users": save_parquet(cleaned.users, processed_dir / "users.parquet"),
    }
    for name, path in processed_paths.items():
        logger.info("Saved %s -> %s (%d rows)", name, path, len(cleaned.__dict__[name]))

    logger.info("Computing descriptive statistics ...")
    stats, tables = compute_statistics(cleaned, config)
    results_dir = config.path("results_dir")
    table_paths = {
        name: save_csv(table, results_dir / f"batch1_{name}.csv")
        for name, table in tables.items()
    }
    logger.info("Saved %d statistics tables", len(table_paths))

    logger.info("Rendering %d figures ...", 7)
    figure_paths = generate_figures(cleaned, stats, tables, config.path("figures_dir"))
    for path in figure_paths:
        logger.info("Figure -> %s", path)

    environment = collect_environment()
    json_path = save_json(
        {
            "batch": "batch1_data",
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "config": dict(config),
            "environment": environment,
            "raw_files": raw.meta,
            "quality_checks": checks,
            "checks_summary": status_counts,
            "statistics": stats,
            "artifacts": {
                "processed": {k: str(v) for k, v in processed_paths.items()},
                "tables": {k: str(v) for k, v in table_paths.items()},
                "figures": [str(p) for p in figure_paths],
            },
        },
        results_dir / "batch1_data_quality.json",
    )
    logger.info("Saved quality/statistics JSON -> %s", json_path)

    report = build_markdown_report(
        config=config,
        environment=environment,
        raw_meta=raw.meta,
        checks=checks,
        stats=stats,
        tables=tables,
        figure_paths=figure_paths,
        processed_paths=processed_paths,
        table_paths=table_paths,
        json_path=json_path,
    )
    report_path = config.root / "reports" / "data_quality_report.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info("Saved markdown report -> %s", report_path)

    elapsed = time.perf_counter() - started
    overview = stats["overview"]
    print("\n===== Batch 1 summary =====")
    print(f"elapsed: {elapsed:.2f}s")
    print(
        f"ratings={overview['n_ratings']:,} users={overview['n_users']:,} "
        f"movies={overview['n_movies']:,} rated_movies={overview['n_rated_movies']:,}"
    )
    print(
        f"sparsity={overview['matrix_sparsity']:.2%} "
        f"positive(>={overview['positive_threshold']})={overview['positive_share']:.2%}"
    )
    print("checks: " + ", ".join(f"{k}={v}" for k, v in status_counts.items()))
    print("outputs:")
    for path in [*processed_paths.values(), *figure_paths, json_path, report_path]:
        print(f"  - {path.relative_to(config.root)}")

    return {
        "config": config,
        "cleaned": cleaned,
        "checks": checks,
        "stats": stats,
        "tables": tables,
        "figures": figure_paths,
        "report_path": report_path,
        "json_path": json_path,
    }


if __name__ == "__main__":
    main()
