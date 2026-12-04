"""Batch 3 entry point: build Popular/ItemCF/UserCF and generate recall samples."""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.recall.report import (
    SAMPLE_COLUMNS,
    build_markdown_report,
    build_summary_table,
)
from src.recall.service import ALGORITHMS, RecallService
from src.utils.config import load_config, set_global_seed
from src.utils.env import collect_environment
from src.utils.io import save_csv, save_json, save_parquet
from src.utils.logging_utils import get_logger

logger = get_logger("batch3")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch 3 recall experiment")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--user-id", type=int, action="append", default=None)
    return parser.parse_args()


def main() -> dict[str, Any]:
    args = _parse_args()
    started = time.perf_counter()
    config = load_config()
    set_global_seed(int(config["project"]["seed"]))
    rec_cfg = config["recommendation"]
    top_k = int(args.top_k if args.top_k is not None else rec_cfg["default_top_k"])
    sample_users = int(
        args.sample_users if args.sample_users is not None else rec_cfg["sample_users"]
    )
    if not 1 <= top_k <= int(rec_cfg["max_top_k"]):
        raise ValueError(f"top_k must be between 1 and {rec_cfg['max_top_k']}")

    recommendations_dir = config.path("recommendations_dir")
    recommendations_dir.mkdir(parents=True, exist_ok=True)
    results_dir = config.path("results_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    docs_reports = config.root / "docs" / "reports"
    docs_reports.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Train-only recall artifacts ...")
    service = RecallService.from_config(config)
    dataset_stats = service.dataset.stats()
    logger.info(
        "Dataset users=%d items=%d train_interactions=%d train_positives=%d supported_items=%d",
        dataset_stats["users"],
        dataset_stats["items"],
        dataset_stats["train_interactions"],
        dataset_stats["train_positives"],
        dataset_stats["items_with_train_positive"],
    )

    selected_users = service.sample_user_ids(
        sample_users,
        explicit_user_ids=args.user_id,
    )
    logger.info("Selected users (%d): %s", len(selected_users), selected_users)
    title_map = dict(
        zip(
            service.dataset.movies["movie_id"].astype(int),
            service.dataset.movies["title"].astype(str),
            strict=False,
        )
    )

    request_rows: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    model_stats: dict[str, Any] = {}

    for algorithm in ALGORITHMS:
        logger.info("Building %s ...", algorithm)
        tracemalloc.start()
        build_started = time.perf_counter()
        recommender = service.get_recommender(algorithm)
        model_stats[algorithm] = recommender.stats()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        service.set_build_peak_bytes(algorithm, peak_bytes)
        logger.info(
            "%s built in %.3fs, peak traced %.2f MB",
            algorithm,
            time.perf_counter() - build_started,
            peak_bytes / (1024 * 1024),
        )

        if algorithm == "item_cf":
            sp.save_npz(
                recommendations_dir / "item_similarity_topk.npz",
                recommender.similarity,
                compressed=True,
            )

        algorithm_predictions: list[dict[str, Any]] = []
        for user_id in selected_users:
            outcome = service.recommend(
                algorithm,
                user_id,
                top_k=top_k,
                exclude_seen=True,
            )
            request_rows.append(
                {
                    "algorithm": algorithm,
                    "user_id": int(user_id),
                    "result_count": len(outcome.recommendations),
                    "candidate_count": outcome.candidate_count,
                    "neighbor_count": outcome.neighbor_count,
                    "runtime_ms": outcome.runtime_ms,
                    "reason": outcome.reason,
                }
            )
            for recommendation in outcome.recommendations:
                row = {
                    "algorithm": algorithm,
                    "user_id": recommendation.user_id,
                    "movie_id": recommendation.movie_id,
                    "title": title_map.get(recommendation.movie_id, ""),
                    "score": recommendation.score,
                    "rank": recommendation.rank,
                    "runtime_ms": outcome.runtime_ms,
                    "candidate_count": outcome.candidate_count,
                    "neighbor_count": outcome.neighbor_count,
                }
                sample_rows.append(row)
                algorithm_predictions.append(row)
        prediction_frame = pd.DataFrame(algorithm_predictions, columns=SAMPLE_COLUMNS)
        save_parquet(prediction_frame, recommendations_dir / f"{algorithm}.parquet")
        logger.info(
            "%s -> %d recommendations across %d users",
            algorithm,
            len(algorithm_predictions),
            len(selected_users),
        )

    request_frame = pd.DataFrame(request_rows)
    summary_table = build_summary_table(request_rows, service)
    sample_frame = pd.DataFrame(sample_rows, columns=SAMPLE_COLUMNS)

    summary_path = save_csv(
        summary_table,
        results_dir / "batch3_recall_summary.csv",
    )
    samples_path = save_csv(
        sample_frame,
        results_dir / "batch3_recall_samples.csv",
    )
    requests_path = save_parquet(
        request_frame,
        recommendations_dir / "batch3_request_stats.parquet",
    )
    model_stats_path = save_json(
        {
            "dataset": dataset_stats,
            "models": model_stats,
            "build_times_ms": service.build_times_ms(),
            "build_peak_bytes": service.build_peak_bytes(),
        },
        recommendations_dir / "batch3_model_stats.json",
    )

    elapsed = time.perf_counter() - started
    report = build_markdown_report(
        config=config,
        dataset_stats=dataset_stats,
        summary_table=summary_table,
        sample_table=sample_frame,
        model_stats=model_stats,
        request_rows=request_rows,
        selected_users=selected_users,
        top_k=top_k,
        elapsed_seconds=elapsed,
    )
    report_path = docs_reports / "batch3.md"
    report_path.write_text(report, encoding="utf-8")

    metadata = {
        "batch": "batch3_recall",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed,
        "top_k": top_k,
        "exclude_seen": True,
        "selected_users": selected_users,
        "dataset": dataset_stats,
        "environment": collect_environment(),
        "algorithms": list(ALGORITHMS),
        "model_stats": model_stats,
        "build_times_ms": service.build_times_ms(),
        "build_peak_bytes": service.build_peak_bytes(),
        "artifacts": {
            "summary_csv": "reports/experiment_results/batch3_recall_summary.csv",
            "samples_csv": "reports/experiment_results/batch3_recall_samples.csv",
            "request_stats_parquet": "data/recommendations/batch3/batch3_request_stats.parquet",
            "item_similarity_topk": "data/recommendations/batch3/item_similarity_topk.npz",
            "report": "docs/reports/batch3.md",
        },
    }
    metadata_path = save_json(
        metadata, recommendations_dir / "batch3_run_metadata.json"
    )

    print("\n===== Batch 3 recall summary =====")
    print(f"elapsed: {elapsed:.2f}s top_k={top_k} users={len(selected_users)}")
    for row in summary_table.to_dict(orient="records"):
        print(
            f"{row['algorithm']}: users={row['users_with_results']}/{row['users_requested']} "
            f"recs={row['total_recommendations']} "
            f"avg_candidates={row['avg_candidate_count']:.1f} "
            f"avg_neighbors={row['avg_neighbor_count']:.1f} "
            f"mean={row['mean_runtime_ms']:.2f}ms p95={row['p95_runtime_ms']:.2f}ms "
            f"build={row['build_ms']:.1f}ms model_nnz={row['model_nnz']:,}"
        )
    print(f"summary: {summary_path.relative_to(config.root)}")
    print(f"samples: {samples_path.relative_to(config.root)}")
    print(f"requests: {requests_path.relative_to(config.root)}")
    print(f"model stats: {model_stats_path.relative_to(config.root)}")
    print(f"run metadata: {metadata_path.relative_to(config.root)}")
    print(f"report: {report_path.relative_to(config.root)}")

    return {
        "config": config,
        "service": service,
        "summary": summary_table,
        "samples": sample_frame,
        "requests": request_frame,
        "report_path": report_path,
        "metadata_path": metadata_path,
    }


if __name__ == "__main__":
    main()
