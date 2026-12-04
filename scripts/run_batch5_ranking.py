"""Batch 5 entry point: global-window features, LR/LightGBM ranking, evaluation."""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.evaluation.experiment import ExperimentTracker
from src.evaluation.recall_evaluator import (
    EvaluationConfig,
    RecallEvaluator,
)
from src.evaluation.report import evaluation_frame, user_segment_frame
from src.ranking.base import BaseRanker, RankerError
from src.ranking.config import load_ranking_config
from src.ranking.dataset import (
    assert_window_boundary,
    build_global_windows,
)
from src.ranking.evaluation import (
    candidate_pool_recall,
    evaluate_lists,
    group_candidates,
    lists_from_rank,
    lists_from_score,
    ranker_lists,
)
from src.ranking.feature_schema import FEATURE_NAMES, FEATURE_VERSION
from src.ranking.registry import create_ranker
from src.ranking.report import build_batch5_markdown_report
from src.ranking.train_data import (
    TrainingDataset,
    build_validation_data,
    build_window_training_data,
    combine_window_training_data,
)
from src.recall.data import RecallDataset
from src.utils.config import load_config, set_global_seed
from src.utils.env import collect_environment
from src.utils.io import load_parquet, save_csv, save_json, save_parquet
from src.utils.logging_utils import get_logger

logger = get_logger("batch5")

ALGORITHM_NAMES = [
    "popular",
    "item_cf",
    "user_cf",
    "als",
    "weighted_fusion",
    "rrf_fusion",
    "lr",
    "lightgbm",
]


def _serialize_metrics(summaries: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for algorithm, summary in summaries.items():
        payload[algorithm] = {
            "accounting": summary.accounting,
            "coverage": summary.coverage,
            "metrics": {str(k): values for k, values in summary.metrics_by_k.items()},
            "runtime_ms": summary.runtime_ms,
        }
    return payload


def _load_ranker_metadata(
    rankers: dict[str, BaseRanker],
) -> dict[str, dict[str, Any]]:
    metadata: dict[str, dict[str, Any]] = {}
    for name, ranker in rankers.items():
        metadata[name] = ranker.metadata()
    return metadata


def main() -> dict[str, Any]:
    run_started = time.perf_counter()
    base_config = load_config()
    ranking_config = load_ranking_config(base_config=base_config)
    set_global_seed(ranking_config.random_seed)
    if ranking_config.feature_version != FEATURE_VERSION:
        raise RuntimeError(
            f"ranking config feature_version={ranking_config.feature_version} "
            f"does not match schema {FEATURE_VERSION}"
        )

    for directory in (
        ranking_config.paths.models_dir,
        ranking_config.paths.datasets_dir,
        ranking_config.paths.features_dir,
        ranking_config.paths.experiments_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(ranking_config.paths.experiments_dir)
    performance: dict[str, Any] = {"stages": {}}
    try:
        logger.info("Starting Batch 5 ranking experiment %s", tracker.experiment_id)
        tracker.start(
            base_config,
            mode="batch5_global_windows",
            parameters={
                "ranking": json.loads(json.dumps(asdict(ranking_config), default=str)),
                "feature_names": list(FEATURE_NAMES),
                "algorithm_names": ALGORITHM_NAMES,
            },
        )

        stage_started = time.perf_counter()
        train = load_parquet(base_config.path("split_dir") / "train.parquet")
        full_dataset = RecallDataset.load(base_config)
        performance["stages"]["load"] = {
            "duration_ms": round((time.perf_counter() - stage_started) * 1000, 4)
        }
        logger.info(
            "Loaded full Train dataset: users=%d items=%d rows=%d",
            full_dataset.n_users,
            full_dataset.n_items,
            full_dataset.train_interaction_matrix.nnz,
        )

        stage_started = time.perf_counter()
        windows = build_global_windows(train, full_dataset, ranking_config)
        for window in windows:
            assert_window_boundary(window)
            logger.info(
                "Global window %s cutoff=%d end=%d history=%d labels=%d trainable=%d",
                window.window_id,
                window.cutoff_timestamp,
                window.window_end_timestamp,
                len(window.history),
                len(window.label_window),
                len(window.trainable_users),
            )
        performance["stages"]["windows"] = {
            "duration_ms": round((time.perf_counter() - stage_started) * 1000, 4)
        }
        tracker.event(
            "recall_start",
            stage="global_window_candidates",
            windows=len(windows),
        )

        stage_started = time.perf_counter()
        tracemalloc.start()
        window_data = []
        for window in windows:
            logger.info(
                "Building training candidates/features for %s", window.window_id
            )
            window_data.append(
                build_window_training_data(window, base_config, ranking_config)
            )
        training: TrainingDataset = combine_window_training_data(window_data)
        training_peak_mb = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
        tracemalloc.stop()
        if training.features.empty:
            raise RankerError("No training candidates with positives were generated")
        performance["stages"]["training_data"] = {
            "duration_ms": round((time.perf_counter() - stage_started) * 1000, 4),
            "peak_memory_mb": round(training_peak_mb, 4),
        }
        tracker.event(
            "recall_success",
            stage="global_window_candidates",
            training_rows=len(training.features),
        )
        save_parquet(
            training.frame,
            ranking_config.paths.datasets_dir / "training_dataset.parquet",
        )
        save_json(
            {
                "windows": [window.stats for window in windows],
                "candidates": training.candidate_stats,
                "sampling": training.sampling_stats,
                "feature_stats": training.feature_stats,
            },
            ranking_config.paths.features_dir / "training_feature_stats.json",
        )
        logger.info(
            "Training data rows=%d positives=%d negatives=%d users=%d",
            len(training.features),
            int(training.labels.sum()),
            int((training.labels == 0).sum()),
            training.groups.nunique(),
        )

        rankers: dict[str, BaseRanker] = {}
        ranker_metadata: dict[str, dict[str, Any]] = {}
        ranker_errors: dict[str, str] = {}
        training_times: dict[str, float] = {}
        for name in ("lr", "lightgbm"):
            tracker.event("model_fit_start", model=name)
            if name == "lightgbm":
                from src.ranking.lightgbm_ranker import LIGHTGBM_AVAILABLE

                if not LIGHTGBM_AVAILABLE:
                    ranker_errors[name] = "lightgbm dependency unavailable"
                    logger.warning("Skipping LightGBM: dependency unavailable")
                    continue
            started = time.perf_counter()
            tracemalloc.start()
            try:
                ranker = create_ranker(name, ranking_config)
                ranker.fit(training.features, training.labels)
                training_times[name] = round((time.perf_counter() - started) * 1000, 4)
                training_peak = tracemalloc.get_traced_memory()[1] / (1024 * 1024)
                tracemalloc.stop()
                performance.setdefault("rankers", {})[name] = {
                    "training_duration_ms": training_times[name],
                    "training_peak_memory_mb": round(training_peak, 4),
                }
                paths = ranker.save(ranking_config.paths.models_dir / name)
                rankers[name] = ranker
                ranker_metadata[name] = {
                    **ranker.metadata(),
                    "model_path": str(paths["model"].relative_to(base_config.root)),
                    "metadata_path": str(
                        paths["metadata"].relative_to(base_config.root)
                    ),
                }
                tracker.event(
                    "model_fit_success",
                    model=name,
                    rows=len(training.features),
                    duration_ms=training_times[name],
                )
                logger.info(
                    "%s trained on %d rows in %.2fs; model %d bytes",
                    name,
                    len(training.features),
                    training_times[name] / 1000,
                    ranker_metadata[name]["model_size_bytes"],
                )
            except Exception as exc:
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
                ranker_errors[name] = f"{type(exc).__name__}: {exc}"
                logger.exception("%s training failed; continuing", name)
                tracker.record.setdefault("ranker_errors", {})[name] = ranker_errors[
                    name
                ]

        if "lr" not in rankers:
            raise RankerError(
                "LR ranker failed; cannot complete Batch 5 ranking comparison"
            )

        stage_started = time.perf_counter()
        evaluator = RecallEvaluator(
            full_dataset,
            EvaluationConfig.from_mapping(base_config["evaluation"]),
            base_config.path("split_dir") / "validation.parquet",
            positive_threshold=int(base_config["split"]["positive_rating_threshold"]),
        )
        eval_users = list(evaluator.evaluated_users)
        candidates, validation_features, _context, validation_feature_stats = (
            build_validation_data(
                dataset=full_dataset,
                train_history=train,
                user_ids=eval_users,
                labels=evaluator.relevant,
                base_config=base_config,
                ranking_config=ranking_config,
            )
        )
        candidate_frame = candidates.candidates.reset_index(drop=True)
        feature_frame = validation_features.reset_index(drop=True)
        # Candidate metadata already includes source columns; overwrite them with
        # canonical feature values instead of creating duplicate columns.
        validation_frame = candidate_frame.copy()
        for column in FEATURE_NAMES:
            validation_frame[column] = feature_frame[column].to_numpy()
        save_parquet(
            validation_frame,
            ranking_config.paths.datasets_dir / "validation_candidates.parquet",
        )
        save_json(
            validation_feature_stats,
            ranking_config.paths.features_dir / "validation_feature_stats.json",
        )
        save_csv(
            candidates.user_stats,
            ranking_config.paths.features_dir / "candidate_user_stats.csv",
        )
        performance["stages"]["validation_candidates"] = {
            "duration_ms": round((time.perf_counter() - stage_started) * 1000, 4)
        }
        performance["candidate_stats"] = candidates.stats
        logger.info(
            "Validation candidates=%d for %d users",
            len(candidate_frame),
            len(eval_users),
        )

        groups = group_candidates(candidate_frame)
        max_k = max(ranking_config.evaluation_k)
        pools = candidate_pool_recall(
            groups=groups,
            relevant=evaluator.relevant,
            user_ids=eval_users,
        )
        lists: dict[str, dict[int, list[int]]] = {
            source: lists_from_rank(
                groups,
                f"{source}_rank",
                top_k=max_k,
                user_ids=eval_users,
            )
            for source in ("popular", "item_cf", "user_cf", "als")
        }
        lists["weighted_fusion"] = lists_from_score(
            groups,
            "weighted_fusion_score",
            top_k=max_k,
            user_ids=eval_users,
        )
        lists["rrf_fusion"] = lists_from_score(
            groups,
            "rrf_fusion_score",
            top_k=max_k,
            user_ids=eval_users,
        )
        inference_started = time.perf_counter()
        for name, ranker in rankers.items():
            lists[name] = ranker_lists(
                ranker,
                validation_frame,
                top_k=max_k,
                user_ids=eval_users,
            )
        performance["stages"]["ranker_inference"] = {
            "duration_ms": round((time.perf_counter() - inference_started) * 1000, 4)
        }

        tracker.event("evaluation_start", algorithms=list(lists))
        evaluation_started = time.perf_counter()
        summaries = {
            name: evaluate_lists(evaluator, values, name, user_ids=eval_users)
            for name, values in lists.items()
        }
        performance["stages"]["evaluation"] = {
            "duration_ms": round((time.perf_counter() - evaluation_started) * 1000, 4)
        }
        tracker.event(
            "evaluation_success",
            algorithms=list(summaries),
            users=len(eval_users),
        )

        metrics_path = save_csv(
            evaluation_frame(summaries),
            ranking_config.paths.experiments_dir / "metrics.csv",
        )
        segment_path = save_csv(
            user_segment_frame(summaries),
            ranking_config.paths.experiments_dir / "user_segment_metrics.csv",
        )
        candidate_stats_path = save_json(
            {
                **candidates.stats,
                "candidate_pool_recall": pools,
                "training": training.sampling_stats,
                "windows": [window.stats for window in windows],
            },
            ranking_config.paths.experiments_dir / "candidate_statistics.json",
        )

        elapsed = time.perf_counter() - run_started
        report = build_batch5_markdown_report(
            config=base_config,
            ranking_config=ranking_config,
            windows=windows,
            training=training,
            candidate_stats=candidates.stats,
            candidate_user_stats=candidates.user_stats,
            feature_stats=training.feature_stats,
            summaries=summaries,
            candidate_pool=pools,
            ranker_metadata=ranker_metadata,
            experiment_id=tracker.experiment_id,
            elapsed_seconds=elapsed,
            performance=performance,
        )
        ranking_config.paths.report.parent.mkdir(parents=True, exist_ok=True)
        ranking_config.paths.report.write_text(report, encoding="utf-8")

        tracker.record["ranking"] = {
            "feature_version": ranking_config.feature_version,
            "windows": [window.stats for window in windows],
            "training": {
                "training_rows": len(training.features),
                "positive_rows": int(training.labels.sum()),
                "negative_rows": int((training.labels == 0).sum()),
                "users": int(training.groups.nunique()),
                "candidate_stats": training.candidate_stats,
                "sampling_stats": training.sampling_stats,
            },
            "candidate_statistics": candidates.stats,
            "candidate_pool_recall": pools,
            "feature_stats": training.feature_stats,
            "ranker_errors": ranker_errors,
            "ranker_metadata": ranker_metadata,
            "metrics": _serialize_metrics(summaries),
            "training_times_ms": training_times,
            "performance": performance,
        }
        for name, summary in summaries.items():
            tracker.add_algorithm_record(
                {
                    "algorithm": name,
                    "algorithm_version": (
                        ranker_metadata.get(name, {}).get("model_version", name)
                    ),
                    "evaluated_user_count": summary.accounting["evaluated_users"],
                    "evaluation_duration_ms": summary.runtime_ms,
                    "status": "success",
                    "error_type": None,
                    "error_message": None,
                }
            )
        save_json(
            performance, ranking_config.paths.experiments_dir / "performance.json"
        )
        save_json(
            {
                "experiment_id": tracker.experiment_id,
                "environment": collect_environment(),
                "feature_version": ranking_config.feature_version,
                "ranker_metadata": ranker_metadata,
                "ranker_errors": ranker_errors,
                "paths": {
                    "metrics": str(metrics_path.relative_to(base_config.root)),
                    "segments": str(segment_path.relative_to(base_config.root)),
                    "candidate_stats": str(
                        candidate_stats_path.relative_to(base_config.root)
                    ),
                    "report": str(
                        ranking_config.paths.report.relative_to(base_config.root)
                    ),
                },
            },
            ranking_config.paths.experiments_dir / "run_metadata.json",
        )
        tracker.finish()
        tracker.close()

        print("\n===== Batch 5 ranking summary =====")
        print(f"experiment_id: {tracker.experiment_id}")
        print(f"elapsed: {elapsed:.2f}s")
        print(
            f"training rows: {len(training.features):,} (positive={int(training.labels.sum()):,})"
        )
        print(f"candidate pool recall: {pools['mean_candidate_pool_recall']:.6f}")
        header = f"{'algorithm':<18}{'R@10':>8}{'R@20':>8}{'P@10':>8}{'N@10':>8}{'HR@10':>8}{'C@10':>8}"
        print(header)
        for name in ALGORITHM_NAMES:
            if name not in summaries:
                continue
            summary = summaries[name]
            m10 = summary.metrics_by_k.get(10, {})
            m20 = summary.metrics_by_k.get(20, m10)
            print(
                f"{name:<18}"
                f"{(m10.get('recall') or 0):>8.4f}"
                f"{(m20.get('recall') or 0):>8.4f}"
                f"{(m10.get('precision') or 0):>8.4f}"
                f"{(m10.get('ndcg') or 0):>8.4f}"
                f"{(m10.get('hit_rate') or 0):>8.4f}"
                f"{(summary.coverage.get(10) or 0):>8.4f}"
            )
        print(f"metrics: {metrics_path.relative_to(base_config.root)}")
        print(f"segments: {segment_path.relative_to(base_config.root)}")
        print(f"candidate stats: {candidate_stats_path.relative_to(base_config.root)}")
        print(f"report: {ranking_config.paths.report.relative_to(base_config.root)}")

        return {
            "experiment_id": tracker.experiment_id,
            "summaries": summaries,
            "training": training,
            "windows": windows,
            "candidates": candidates,
        }
    except Exception as exc:
        logger.exception("Batch 5 ranking experiment failed")
        tracker.fail(exc)
        tracker.close()
        raise


if __name__ == "__main__":
    main()
