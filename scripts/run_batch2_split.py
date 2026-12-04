"""Batch 2 entry point: temporal split -> matrices -> leakage checks -> reports."""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.matrices import build_matrix_bundle, matrix_stats
from src.data.split import (
    SplitPolicy,
    build_positive_splits,
    build_user_history,
    split_ratings,
)
from src.data.split_report import (
    build_coverage_summary,
    build_item_coverage_table,
    build_markdown_report,
    build_split_summary_table,
    build_user_split_stats,
)
from src.data.split_validator import (
    assert_no_critical_failures,
    run_leakage_checks,
)
from src.utils.config import load_config, set_global_seed
from src.utils.env import collect_environment
from src.utils.io import (
    load_parquet,
    save_csv,
    save_json,
    save_parquet,
)
from src.utils.logging_utils import get_logger

logger = get_logger("batch2")


def main() -> dict:
    started = time.perf_counter()
    config = load_config()
    set_global_seed(int(config["project"]["seed"]))
    split_dir = config.path("split_dir")
    split_dir.mkdir(parents=True, exist_ok=True)
    results_dir = config.path("results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = config.root / "reports" / "split_report.md"

    processed_dir = config.path("processed_dir")
    logger.info("Loading Batch 1 processed tables from %s ...", processed_dir)
    ratings = load_parquet(processed_dir / "ratings.parquet")
    movies = load_parquet(processed_dir / "movies.parquet")
    users = load_parquet(processed_dir / "users.parquet")

    expected = config["data"]["expected_rows"]
    actual = {"ratings": len(ratings), "movies": len(movies), "users": len(users)}
    if actual != dict(expected):
        raise RuntimeError(
            f"Processed row counts mismatch: actual={actual}, expected={dict(expected)}"
        )
    logger.info(
        "Loaded ratings=%d, movies=%d, users=%d",
        len(ratings),
        len(movies),
        len(users),
    )

    split_cfg = config["split"]
    threshold = int(split_cfg["positive_rating_threshold"])
    policy = SplitPolicy(
        train_ratio=float(split_cfg["train_ratio"]),
        validation_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        min_user_interactions=int(split_cfg["min_user_interactions"]),
        positive_rating_threshold=threshold,
        expected_total=int(expected["ratings"]),
    )

    logger.info("Splitting per user by (user_id, timestamp, movie_id) ...")
    split = split_ratings(ratings, policy)
    positives = build_positive_splits(split, threshold)
    user_history = build_user_history(split.train, threshold)
    logger.info(
        "Split rows: train=%d, validation=%d, test=%d; total=%d",
        len(split.train),
        len(split.validation),
        len(split.test),
        split.total_records,
    )
    logger.info(
        "Positive rows: train=%d, validation=%d, test=%d",
        len(positives.train),
        len(positives.validation),
        len(positives.test),
    )

    logger.info("Building ID mappings and sparse train matrices ...")
    matrices = build_matrix_bundle(
        all_ratings=ratings,
        train=split.train,
        train_positive=positives.train,
    )
    matrix_meta = {
        "train_interaction_matrix": matrix_stats(matrices.train_interaction_matrix),
        "train_positive_matrix": matrix_stats(matrices.train_positive_matrix),
    }

    user_mapping_payload = matrices.user_mapping.to_dict()
    movie_mapping_payload = matrices.movie_mapping.to_dict()
    logger.info("Running independent leakage checks ...")
    leakage_report = run_leakage_checks(
        original=ratings,
        train=split.train,
        validation=split.validation,
        test=split.test,
        train_positive=positives.train,
        validation_positive=positives.validation,
        test_positive=positives.test,
        train_matrix=matrices.train_interaction_matrix,
        train_positive_matrix=matrices.train_positive_matrix,
        user_mapping=user_mapping_payload,
        movie_mapping=movie_mapping_payload,
        threshold=threshold,
    )
    leakage_path = save_json(
        leakage_report,
        results_dir / "batch2_leakage_checks.json",
    )
    logger.info(
        "Leakage status=%s warnings=%s -> %s",
        leakage_report["overall_status"],
        leakage_report["warnings"],
        leakage_path,
    )
    assert_no_critical_failures(leakage_report)

    logger.info("Writing split data artifacts ...")
    artifact_paths: dict[str, Path] = {
        "train": save_parquet(split.train, split_dir / "train.parquet"),
        "validation": save_parquet(split.validation, split_dir / "validation.parquet"),
        "test": save_parquet(split.test, split_dir / "test.parquet"),
        "train_positive": save_parquet(
            positives.train, split_dir / "train_positive.parquet"
        ),
        "validation_positive": save_parquet(
            positives.validation, split_dir / "validation_positive.parquet"
        ),
        "test_positive": save_parquet(
            positives.test, split_dir / "test_positive.parquet"
        ),
        "user_history": save_parquet(user_history, split_dir / "user_history.parquet"),
    }
    sp.save_npz(
        split_dir / "train_interaction_matrix.npz",
        matrices.train_interaction_matrix,
        compressed=True,
    )
    sp.save_npz(
        split_dir / "train_positive_matrix.npz",
        matrices.train_positive_matrix,
        compressed=True,
    )
    artifact_paths["train_interaction_matrix"] = (
        split_dir / "train_interaction_matrix.npz"
    )
    artifact_paths["train_positive_matrix"] = split_dir / "train_positive_matrix.npz"
    artifact_paths["user_id_mapping"] = save_json(
        user_mapping_payload,
        split_dir / "user_id_mapping.json",
    )
    artifact_paths["movie_id_mapping"] = save_json(
        movie_mapping_payload,
        split_dir / "movie_id_mapping.json",
    )

    logger.info("Building user/item coverage tables ...")
    summary_table = build_split_summary_table(split, threshold)
    user_stats = build_user_split_stats(split, threshold)
    item_coverage = build_item_coverage_table(split, movies)
    coverage_summary = build_coverage_summary(split, item_coverage)

    artifact_paths["split_summary_csv"] = save_csv(
        summary_table,
        results_dir / "batch2_split_summary.csv",
    )
    artifact_paths["user_split_stats_csv"] = save_csv(
        user_stats,
        results_dir / "batch2_user_split_stats.csv",
    )
    artifact_paths["item_coverage_csv"] = save_csv(
        item_coverage,
        results_dir / "batch2_item_coverage.csv",
    )
    artifact_paths["leakage_checks_json"] = leakage_path

    metadata = {
        "batch": "batch2_split",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "MovieLens 1M processed by Batch 1",
        "policy": policy.to_dict(),
        "counts": {
            "ratings": len(ratings),
            "users": int(ratings["user_id"].nunique()),
            "rated_movies": int(ratings["movie_id"].nunique()),
            "catalog_movies": len(movies),
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
            "train_positive": len(positives.train),
            "validation_positive": len(positives.validation),
            "test_positive": len(positives.test),
            "user_history": len(user_history),
        },
        "boundary_stats": split.boundary_stats,
        "matrices": matrix_meta,
        "coverage": coverage_summary,
        "leakage": {
            "overall_status": leakage_report["overall_status"],
            "critical_failures": leakage_report["critical_failures"],
            "warnings": leakage_report["warnings"],
        },
        "artifacts": {
            name: (
                str(path.relative_to(config.root))
                if path.is_relative_to(config.root)
                else str(path)
            )
            for name, path in artifact_paths.items()
        },
        "environment": collect_environment(),
    }
    artifact_paths["metadata"] = save_json(metadata, split_dir / "split_metadata.json")

    report = build_markdown_report(
        config=config,
        split=split,
        matrices=matrices,
        matrix_stats=matrix_meta,
        leakage_report=leakage_report,
        summary_table=summary_table,
        user_stats=user_stats,
        item_coverage=item_coverage,
        coverage_summary=coverage_summary,
        artifact_paths=artifact_paths,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    logger.info("Saved split report -> %s", report_path)

    elapsed = time.perf_counter() - started
    train_meta = matrix_meta["train_interaction_matrix"]
    positive_meta = matrix_meta["train_positive_matrix"]
    print("\n===== Batch 2 split summary =====")
    print(f"elapsed: {elapsed:.2f}s")
    print(
        f"train={len(split.train):,} ({len(split.train) / len(ratings):.2%}) "
        f"validation={len(split.validation):,} ({len(split.validation) / len(ratings):.2%}) "
        f"test={len(split.test):,} ({len(split.test) / len(ratings):.2%})"
    )
    print(
        f"positive: train={len(positives.train):,} "
        f"({len(positives.train) / len(split.train):.2%}) "
        f"validation={len(positives.validation):,} "
        f"({len(positives.validation) / len(split.validation):.2%}) "
        f"test={len(positives.test):,} "
        f"({len(positives.test) / len(split.test):.2%})"
    )
    print(
        f"train_interaction_matrix: shape={train_meta['shape']} nnz={train_meta['nnz']:,} "
        f"density={train_meta['density']:.6%}"
    )
    print(
        f"train_positive_matrix: shape={positive_meta['shape']} nnz={positive_meta['nnz']:,} "
        f"density={positive_meta['density']:.6%}"
    )
    print(
        f"leakage: {leakage_report['overall_status']} "
        f"warnings={leakage_report['warnings']}"
    )
    print(f"report: {report_path.relative_to(config.root)}")
    print(f"split directory: {split_dir.relative_to(config.root)}")

    return {
        "config": config,
        "split": split,
        "positives": positives,
        "matrices": matrices,
        "leakage": leakage_report,
        "artifacts": artifact_paths,
        "report_path": report_path,
    }


if __name__ == "__main__":
    main()
