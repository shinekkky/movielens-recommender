"""Batch 4 entry point: ALS training, multi-source fusion, and offline evaluation."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.evaluation.experiment import (
    ExperimentTracker,
    validate_batch4_config,
)
from src.evaluation.recall_evaluator import (
    EvaluationConfig,
    RecallEvaluator,
)
from src.evaluation.report import (
    build_batch4_markdown_report,
    evaluation_frame,
    user_segment_frame,
)
from src.recall.als import ALSConfig, ALSRecommender
from src.recall.data import RecallDataset
from src.recall.fusion import (
    RRFFusionRecommender,
    WeightedFusionRecommender,
    fuse_rrf_arrays,
    fuse_weighted_arrays,
)
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.popular import PopularConfig, PopularRecommender
from src.recall.user_cf import UserCFConfig, UserCFRecommender
from src.utils.config import load_config, set_global_seed
from src.utils.env import collect_environment
from src.utils.io import save_csv, save_json
from src.utils.logging_utils import get_logger

logger = get_logger("batch4")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch 4 ALS + fusion + evaluation")
    parser.add_argument(
        "--quick", action="store_true", help="Evaluate a user sample only"
    )
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--user-id", type=int, action="append", default=None)
    return parser.parse_args()


def _recommend_ids(recommender: Any) -> Callable[[int, int], list[int]]:
    def _fn(user_id: int, top_k: int) -> list[int]:
        return [
            item.movie_id
            for item in recommender.recommend(user_id, top_k=top_k, exclude_seen=True)
        ]

    return _fn


def main() -> dict[str, Any]:
    args = _parse_args()
    run_started = time.perf_counter()
    config = load_config()
    set_global_seed(int(config["project"]["seed"]))
    validate_batch4_config(config)

    recommendations_dir = config.path("batch4_dir")
    recommendations_dir.mkdir(parents=True, exist_ok=True)
    tracker = ExperimentTracker(config.path("experiments_dir"))
    mode = "quick" if args.quick else "full"
    k_list = tuple(int(k) for k in config["evaluation"]["recall_k_list"])
    max_k = max(k_list)

    try:
        logger.info("Starting Batch 4 experiment %s (%s)", tracker.experiment_id, mode)
        als_cfg = config["recommendation"]["als"]
        fusion_cfg = config["recommendation"]["fusion"]
        parameters = {
            "als": dict(als_cfg),
            "fusion": json.loads(json.dumps(dict(fusion_cfg), default=str)),
            "evaluation": {
                "recall_k_list": list(k_list),
                "min_validation_positives": config["evaluation"][
                    "min_validation_positives"
                ],
                "coverage_universe": config["evaluation"]["coverage_universe"],
                "segment_edges": list(config["evaluation"]["segment_edges"]),
            },
        }
        tracker.start(config, mode=mode, parameters=parameters)
        setup_started = time.perf_counter()

        logger.info("Loading Train-only artifacts ...")
        dataset = RecallDataset.load(config)
        setup_ms = (time.perf_counter() - setup_started) * 1000
        tracker.complete_stage("setup", setup_ms)

        tracker.event(
            "model_fit_start",
            algorithm="als",
            factors=als_cfg["factors"],
            iterations=als_cfg["iterations"],
            alpha=als_cfg["alpha"],
        )
        fit_started = time.perf_counter()
        als = ALSRecommender(
            dataset,
            config=ALSConfig(
                factors=int(als_cfg["factors"]),
                regularization=float(als_cfg["regularization"]),
                iterations=int(als_cfg["iterations"]),
                alpha=float(als_cfg["alpha"]),
                random_state=int(als_cfg["random_state"]),
                num_threads=int(als_cfg["num_threads"]),
                model_version=str(als_cfg["model_version"]),
            ),
            default_top_k=int(config["recommendation"]["default_top_k"]),
            max_top_k=int(config["recommendation"]["max_top_k"]),
        )
        training_stats = als.fit()
        als_fit_ms = (time.perf_counter() - fit_started) * 1000
        als_peak_mb = training_stats.peak_memory_bytes / (1024 * 1024)
        tracker.event(
            "model_fit_success",
            algorithm="als",
            duration_ms=round(als_fit_ms, 1),
            peak_memory_mb=round(als_peak_mb, 2),
        )
        saved = als.save(recommendations_dir)
        logger.info(
            "ALS fitted in %.2fs (peak %.1f MB); artifacts saved to %s",
            als_fit_ms / 1000,
            als_peak_mb,
            recommendations_dir,
        )
        tracker.complete_stage("model_fit", als_fit_ms)

        item_cfg = config["recommendation"]["item_cf"]
        user_cfg = config["recommendation"]["user_cf"]
        popular_cfg = config["recommendation"]["popular"]
        rec_top = int(config["recommendation"]["default_top_k"])
        rec_max = int(config["recommendation"]["max_top_k"])
        recall_started = time.perf_counter()
        sources = {
            "popular": PopularRecommender(
                dataset,
                config=PopularConfig(
                    min_positive_users=int(popular_cfg["min_positive_users"])
                ),
                default_top_k=rec_top,
                max_top_k=rec_max,
            ),
            "item_cf": ItemCFRecommender(
                dataset,
                config=ItemCFConfig(
                    top_neighbors=int(item_cfg["top_neighbors"]),
                    min_cooccurrence=int(item_cfg["min_cooccurrence"]),
                    similarity_threshold=float(item_cfg["similarity_threshold"]),
                ),
                default_top_k=rec_top,
                max_top_k=rec_max,
            ),
            "user_cf": UserCFRecommender(
                dataset,
                config=UserCFConfig(
                    top_neighbors=int(user_cfg["top_neighbors"]),
                    similarity_threshold=float(user_cfg["similarity_threshold"]),
                ),
                default_top_k=rec_top,
                max_top_k=rec_max,
            ),
            "als": als,
        }
        weighted = WeightedFusionRecommender(
            dataset,
            sources,
            weights=dict(fusion_cfg["weighted"]["weights"]),
            per_source_candidates=int(fusion_cfg["per_source_candidates"]),
            default_top_k=rec_top,
            max_top_k=rec_max,
        )
        rrf = RRFFusionRecommender(
            dataset,
            sources,
            rrf_constant=float(fusion_cfg["rrf"]["c"]),
            per_source_candidates=int(fusion_cfg["per_source_candidates"]),
            default_top_k=rec_top,
            max_top_k=rec_max,
        )
        recommenders: dict[str, Any] = {
            **sources,
            "weighted_fusion": weighted,
            "rrf_fusion": rrf,
        }
        tracker.event(
            "recall_start",
            sources=list(sources),
            per_source_candidates=int(fusion_cfg["per_source_candidates"]),
        )

        evaluator = RecallEvaluator(
            dataset,
            EvaluationConfig.from_mapping(config["evaluation"]),
            config.path("split_dir") / "validation.parquet",
            positive_threshold=int(config["split"]["positive_rating_threshold"]),
        )
        eval_users = list(evaluator.evaluated_users)
        if args.user_id:
            eval_users = [uid for uid in eval_users if uid in set(args.user_id)]
        elif args.quick:
            sample_n = int(
                args.sample_users
                if args.sample_users is not None
                else max(10, config["recommendation"]["sample_users"])
            )
            step = max(1, len(eval_users) // sample_n)
            eval_users = eval_users[::step][:sample_n]
        logger.info(
            "Eligible validation users: %d; excluded: %d; evaluating: %d",
            len(evaluator.relevant),
            len(evaluator.excluded),
            len(eval_users),
        )
        tracker.event("recall_start", evaluation_users=len(eval_users))

        # Each source is queried once per user at per_source_candidates depth.
        # The cache stores compact (movie_ids, scores) lists to avoid holding
        # millions of Recommendation objects. Single-algorithm evaluation slices
        # the cached ids; fusion uses the array-based fuse functions. Ranking
        # invariance w.r.t. top_k is verified against direct recommender calls
        # for the first 50 users; any mismatch aborts the experiment.
        per_source = int(fusion_cfg["per_source_candidates"])
        cache: dict[int, dict[str, tuple[list[int], list[float]]]] = {}
        for user_id in eval_users:
            user_cache: dict[str, tuple[list[int], list[float]]] = {}
            for source, recommender in sources.items():
                items = recommender.recommend(
                    user_id, top_k=per_source, exclude_seen=True
                )
                user_cache[source] = (
                    [item.movie_id for item in items],
                    [item.score for item in items],
                )
            cache[user_id] = user_cache
        for user_id in eval_users[:50]:
            for source, recommender in sources.items():
                direct_ids = [
                    item.movie_id
                    for item in recommender.recommend(user_id, top_k=max_k)
                ]
                if direct_ids != cache[user_id][source][0][:max_k]:
                    raise RuntimeError(
                        f"Top-K invariance violated for {source} user {user_id}"
                    )
        logger.info(
            "Source cache built for %d users; top-K invariance verified on 50 users",
            len(cache),
        )

        def cached_recommend(algorithm: str) -> Callable[[int, int], list[int]]:
            def _fn(user_id: int, top_k: int) -> list[int]:
                user_cache = cache[int(user_id)]
                if algorithm in sources:
                    return user_cache[algorithm][0][:top_k]
                if algorithm == "weighted_fusion":
                    ranked, _meta, _dedup, _total = fuse_weighted_arrays(
                        dataset,
                        user_cache,
                        int(user_id),
                        top_k,
                        normalized_weights=weighted.normalized_weights,
                    )
                else:
                    ranked, _meta, _dedup, _total = fuse_rrf_arrays(
                        dataset,
                        user_cache,
                        int(user_id),
                        top_k,
                        rrf_constant=rrf.rrf_constant,
                    )
                return [movie_id for movie_id, _score in ranked]

            return _fn

        summaries: dict[str, Any] = {}
        algorithm_records: list[dict[str, Any]] = []
        sample_rows: list[dict[str, Any]] = []
        title_map = dict(
            zip(
                dataset.movies["movie_id"].astype(int),
                dataset.movies["title"].astype(str),
                strict=False,
            )
        )
        recall_sample_users = list(
            eval_users[: int(config["experiment"]["recall_sample_users"])]
        )

        for algorithm, recommender_obj in recommenders.items():
            summary = evaluator.evaluate(
                algorithm, cached_recommend(algorithm), user_ids=eval_users
            )
            summaries[algorithm] = summary
            probe = (
                recommender_obj.recommend_with_details(eval_users[0], top_k=max_k)
                if eval_users
                else None
            )
            version = recommender_obj.stats().get(
                "model_version",
                recommender_obj.stats().get("model", algorithm),
            )
            algorithm_records.append(
                {
                    "algorithm": algorithm,
                    "algorithm_version": version,
                    "candidate_count": probe.candidate_count if probe else 0,
                    "evaluated_user_count": summary.accounting["evaluated_users"],
                    "evaluation_duration_ms": summary.runtime_ms,
                    "build_or_train_ms": als_fit_ms if algorithm == "als" else None,
                    "status": "success",
                    "error_type": None,
                    "error_message": None,
                }
            )
            for user_id in recall_sample_users:
                for item in recommender_obj.recommend(user_id, top_k=max_k):
                    sample_rows.append(
                        {
                            "algorithm": algorithm,
                            "user_id": user_id,
                            "movie_id": item.movie_id,
                            "title": title_map.get(item.movie_id, ""),
                            "score": item.score,
                            "rank": item.rank,
                        }
                    )
            m10 = summary.metrics_by_k.get(10, {})
            m20 = summary.metrics_by_k.get(20, m10)
            logger.info(
                "%s: recall@10=%.4f recall@20=%.4f ndcg@10=%.4f coverage@10=%.4f",
                algorithm,
                m10.get("recall") or 0.0,
                m20.get("recall") or 0.0,
                m10.get("ndcg") or 0.0,
                summary.coverage.get(10) or 0.0,
            )
        recall_ms = (time.perf_counter() - recall_started) * 1000
        tracker.event(
            "recall_success",
            algorithms=list(summaries),
            duration_ms=round(recall_ms, 1),
        )
        tracker.complete_stage("recall", recall_ms)

        tracker.event("evaluation_start", algorithms=list(summaries))
        evaluation_started = time.perf_counter()
        metrics_frame = evaluation_frame(summaries)
        segment_frame = user_segment_frame(summaries)
        samples_frame = pd.DataFrame(
            sample_rows,
            columns=["algorithm", "user_id", "movie_id", "title", "score", "rank"],
        )
        evaluation_ms = (time.perf_counter() - evaluation_started) * 1000
        tracker.complete_stage("evaluation", evaluation_ms)
        tracker.event(
            "evaluation_success",
            duration_ms=round(evaluation_ms, 1),
            rows=len(metrics_frame),
        )

        performance = {
            "stages": {
                name: {
                    "duration_ms": values.get("duration_ms"),
                    "peak_memory_mb": values.get("peak_memory_mb"),
                }
                for name, values in tracker.record["stages"].items()
            }
            | {
                "model_fit": {
                    "duration_ms": round(als_fit_ms, 4),
                    "peak_memory_mb": round(als_peak_mb, 4),
                }
            },
            "algorithms": {
                record["algorithm"]: {
                    "build_or_train_ms": record["build_or_train_ms"],
                    "evaluation_duration_ms": record["evaluation_duration_ms"],
                }
                for record in algorithm_records
            },
            "als_training": training_stats.to_dict(),
            "peak_memory_mb": round(als_peak_mb, 4),
        }

        for record in algorithm_records:
            tracker.add_algorithm_record(record)
        report_started = time.perf_counter()
        metrics_path = save_csv(metrics_frame, tracker.directory / "metrics.csv")
        segment_path = save_csv(
            segment_frame, tracker.directory / "user_segment_metrics.csv"
        )
        samples_path = save_csv(samples_frame, tracker.directory / "recall_samples.csv")
        performance_path = save_json(
            performance, tracker.directory / "performance.json"
        )

        report = build_batch4_markdown_report(
            config=config,
            experiment_id=tracker.experiment_id,
            mode=mode,
            als_stats=als.stats(),
            summaries=summaries,
            performance=performance,
            accounting=dict(summaries["popular"].accounting),
            elapsed_seconds=time.perf_counter() - run_started,
        )
        docs_report = config.root / "docs" / "reports" / "batch4.md"
        docs_report.parent.mkdir(parents=True, exist_ok=True)
        docs_report.write_text(report, encoding="utf-8")
        run_metadata = {
            "experiment_id": tracker.experiment_id,
            "mode": mode,
            "environment": collect_environment(),
            "als_artifacts": {name: str(path) for name, path in saved.items()},
            "outputs": {
                "metrics_csv": str(metrics_path.relative_to(config.root)),
                "user_segment_csv": str(segment_path.relative_to(config.root)),
                "recall_samples_csv": str(samples_path.relative_to(config.root)),
                "performance_json": str(performance_path.relative_to(config.root)),
                "report": str(docs_report.relative_to(config.root)),
            },
        }
        save_json(run_metadata, recommendations_dir / "batch4_run_metadata.json")
        tracker.complete_stage("report", (time.perf_counter() - report_started) * 1000)

        tracker.finish()
        elapsed = time.perf_counter() - run_started
        print("\n===== Batch 4 experiment summary =====")
        print(f"experiment_id: {tracker.experiment_id} mode={mode}")
        print(f"elapsed: {elapsed:.2f}s  als_fit: {als_fit_ms / 1000:.2f}s")
        print(
            f"{'algorithm':<16}{'R@10':>8}{'R@20':>8}{'P@10':>8}"
            f"{'N@10':>8}{'HR@10':>8}{'C@10':>8}{'C@20':>8}"
        )
        for algorithm, summary in summaries.items():
            m10 = summary.metrics_by_k.get(10, {})
            m20 = summary.metrics_by_k.get(20, m10)
            print(
                f"{algorithm:<16}"
                f"{(m10.get('recall') or 0):>8.4f}"
                f"{(m20.get('recall') or 0):>8.4f}"
                f"{(m10.get('precision') or 0):>8.4f}"
                f"{(m10.get('ndcg') or 0):>8.4f}"
                f"{(m10.get('hit_rate') or 0):>8.4f}"
                f"{(summary.coverage.get(10) or 0):>8.4f}"
                f"{(summary.coverage.get(20) or 0):>8.4f}"
            )
        print(f"metrics: {metrics_path.relative_to(config.root)}")
        print(f"segments: {segment_path.relative_to(config.root)}")
        print(f"samples: {samples_path.relative_to(config.root)}")
        print(f"performance: {performance_path.relative_to(config.root)}")
        print(f"experiment: {tracker.directory / 'experiment.json'}")
        print(f"report: {docs_report.relative_to(config.root)}")

        tracker.close()
        return {
            "config": config,
            "summaries": summaries,
            "tracker": tracker,
            "report_path": docs_report,
        }
    except Exception as exc:
        logger.exception("Batch 4 experiment failed")
        tracker.fail(exc)
        tracker.close()
        raise


if __name__ == "__main__":
    main()
