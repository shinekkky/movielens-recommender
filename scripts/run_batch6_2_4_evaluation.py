"""Batch 6.2.4 entry point: router offline evaluation over rolling windows.

Compares three schemes on identical users, request times, and evaluation
universes, against real Validation positives:

- ``popular_baseline``    : Train-snapshot popularity (cold users served via
  the same user-independent ``top_items`` API the fallback uses).
- ``personalized_fusion`` : Batch 4 RRF fusion rebuilt per window (no trained
  ranker; see docs/reports/batch6_2_4.md for the leakage rationale).
- ``router``              : Batch 6.2.3 RecommendationRouter.

Data boundary: only Train artifacts and ``validation.parquet`` are loaded.
Test artifacts are never referenced (see
``src.evaluation.router_pipeline.PIPELINE_ARTIFACTS``).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from src.evaluation.experiment import ExperimentTracker
from src.evaluation.recall_evaluator import EvaluationConfig, RecallEvaluator
from src.evaluation.router_pipeline import (
    SCHEME_FUSION,
    SCHEME_POPULAR,
    SCHEME_ROUTER,
    aggregate_evaluations,
    build_window_schemes,
    compute_request_states,
    evaluate_window,
    scheme_metrics_frame,
    scheme_state_metrics_frame,
)
from src.ranking.config import load_ranking_config
from src.ranking.dataset import assert_window_boundary, build_global_windows
from src.recall.data import RecallDataset
from src.strategy.user_state import UserStateClassifier
from src.utils.config import load_config, set_global_seed
from src.utils.io import load_parquet, save_csv, save_json
from src.utils.logging_utils import get_logger

logger = get_logger("batch6_2_4")

EXPERIMENTS_DIR = "reports/experiments/batch6_2_4"


def _select_users(
    eligible: tuple[int, ...],
    *,
    sample_users: int | None,
) -> list[int]:
    """Deterministic evenly spaced subset; identical across all schemes."""
    users = [int(user_id) for user_id in eligible]
    if sample_users is None or sample_users >= len(users):
        return users
    if sample_users < 1:
        raise ValueError("sample_users must be positive")
    step = max(1, len(users) // sample_users)
    return users[::step][:sample_users]


def main() -> dict[str, Any]:
    parser = argparse.ArgumentParser(
        description="Batch 6.2.4 router offline evaluation"
    )
    parser.add_argument(
        "--sample-users",
        type=int,
        default=None,
        help="Evaluate a deterministic evenly spaced user subset (default: all)",
    )
    args = parser.parse_args()

    run_started = time.perf_counter()
    base_config = load_config()
    ranking_config = load_ranking_config(base_config=base_config)
    strategy_config = load_config("configs/strategy.yaml")
    set_global_seed(ranking_config.random_seed)

    experiments_dir = base_config.resolve(EXPERIMENTS_DIR)
    experiments_dir.mkdir(parents=True, exist_ok=True)
    tracker = ExperimentTracker(experiments_dir, logger_name="batch6_2_4.tracker")
    performance: dict[str, Any] = {"stages": {}}

    k_list = tuple(int(k) for k in base_config["evaluation"]["recall_k_list"])
    request_top_k = max(k_list)
    positive_threshold = int(base_config["split"]["positive_rating_threshold"])
    classifier = UserStateClassifier()

    try:
        tracker.start(
            base_config,
            mode="batch6_2_4_router_windows",
            parameters={
                "schemes": [SCHEME_POPULAR, SCHEME_FUSION, SCHEME_ROUTER],
                "k_list": list(k_list),
                "request_top_k": request_top_k,
                "sample_users": args.sample_users,
                "fallback": strategy_config.get("fallback", {}),
                "user_state": strategy_config.get("user_state", {}),
                "router": strategy_config.get("router", {}),
                "loaded_artifacts": [
                    "train.parquet",
                    "validation.parquet",
                    "RecallDataset.load (train artifacts only)",
                ],
            },
        )
        logger.info("Starting Batch 6.2.4 evaluation %s", tracker.experiment_id)

        stage = time.perf_counter()
        train = load_parquet(base_config.path("split_dir") / "train.parquet")
        full_dataset = RecallDataset.load(base_config)
        performance["stages"]["load"] = {
            "duration_ms": round((time.perf_counter() - stage) * 1000, 4)
        }
        logger.info(
            "Full Train dataset: users=%d items=%d rows=%d",
            full_dataset.n_users,
            full_dataset.n_items,
            full_dataset.train_interaction_matrix.nnz,
        )

        stage = time.perf_counter()
        windows = build_global_windows(train, full_dataset, ranking_config)
        for window in windows:
            assert_window_boundary(window)
        performance["stages"]["windows"] = {
            "duration_ms": round((time.perf_counter() - stage) * 1000, 4)
        }
        logger.info("Built %d global windows", len(windows))

        stage = time.perf_counter()
        evaluator = RecallEvaluator(
            full_dataset,
            EvaluationConfig.from_mapping(base_config["evaluation"]),
            base_config.path("split_dir") / "validation.parquet",
            positive_threshold=positive_threshold,
        )
        eval_users = _select_users(
            evaluator.evaluated_users, sample_users=args.sample_users
        )
        performance["stages"]["validation_labels"] = {
            "duration_ms": round((time.perf_counter() - stage) * 1000, 4)
        }
        logger.info(
            "Eligible validation users=%d; evaluating=%d",
            len(evaluator.evaluated_users),
            len(eval_users),
        )

        evaluations = []
        window_stats: list[dict[str, Any]] = []
        for index, window in enumerate(windows, start=1):
            stage = time.perf_counter()
            states = compute_request_states(
                window.history,
                positive_threshold=positive_threshold,
                classifier=classifier,
                user_ids=eval_users,
            )
            schemes = build_window_schemes(
                window.history_dataset,
                base_config,
                strategy_config,
            )
            evaluation = evaluate_window(
                window_id=window.window_id,
                window_dataset=window.history_dataset,
                schemes=schemes,
                states=states,
                relevant=evaluator.relevant,
                users=eval_users,
                k_list=k_list,
                request_top_k=request_top_k,
            )
            evaluations.append(evaluation)
            window_stats.append(
                {
                    **window.stats,
                    "evaluation_runtime_ms": evaluation.runtime_ms,
                    "state_counts": {
                        state.value: sum(
                            1 for item in states.values() if item.state is state
                        )
                        for state in {item.state for item in states.values()}
                    },
                }
            )
            save_csv(
                pd.DataFrame(scheme_metrics_frame(evaluation)),
                experiments_dir / f"window_{index}_metrics.csv",
            )
            save_csv(
                pd.DataFrame(scheme_state_metrics_frame(evaluation)),
                experiments_dir / f"window_{index}_state_metrics.csv",
            )
            save_json(
                {
                    "window": window.stats,
                    "route_summary": evaluation.route_summary,
                    "accounting": evaluation.accounting,
                },
                experiments_dir / f"window_{index}_route_statistics.json",
            )
            logger.info(
                "Window %s done in %.1fs (universe=%d)",
                window.window_id,
                (time.perf_counter() - stage),
                evaluation.universe_size,
            )

        aggregate = aggregate_evaluations(
            evaluations,
            full_universe_size=full_dataset.supported_item_count,
        )
        aggregate["windows"] = window_stats
        aggregate["eligibility"] = {
            key: value
            for key, value in evaluator.__dict__.items()
            if key
            in (
                "total_validation_users",
                "total_validation_records",
                "total_validation_positives",
                "total_validation_users_with_positives",
                "unmapped_relevant_records",
                "unsupported_relevant_records",
            )
        }
        aggregate["evaluated_users"] = len(eval_users)
        aggregate["eligibility"]["excluded_users"] = len(evaluator.excluded)
        aggregate["eligibility"]["excluded_reasons"] = sorted(
            set(evaluator.excluded.values())
        )

        overall_rows = []
        for scheme, values in aggregate["overall"].items():
            for k in k_list:
                overall_rows.append(
                    {
                        "scheme": scheme,
                        "k": k,
                        **values.get(f"metrics_at_{k}", {}),
                        "requests": values["requests"],
                        "users": values["users"],
                        "empty_results": values["empty_results"],
                        "empty_result_rate": values["empty_result_rate"],
                        "mean_list_length": values["mean_list_length"],
                        "pooled_distinct_items": values["pooled_distinct_items_at_k"][
                            str(k)
                        ],
                        "pooled_coverage": values["pooled_coverage_at_k"][str(k)],
                        "universe_size": values["full_universe_size"],
                    }
                )
        save_csv(
            pd.DataFrame(overall_rows),
            experiments_dir / "overall_metrics.csv",
        )
        state_rows = []
        for key, values in aggregate["by_scheme_state"].items():
            scheme_name, state = key.split("|", 1)
            for k, metrics in values["metrics_by_k"].items():
                state_rows.append(
                    {
                        "scheme": scheme_name,
                        "state": state,
                        "k": int(k),
                        **metrics,
                        "users": values["users"],
                        "requests": values["requests"],
                    }
                )
        save_csv(
            pd.DataFrame(state_rows),
            experiments_dir / "overall_state_metrics.csv",
        )
        save_json(
            aggregate,
            experiments_dir / "aggregate_summary.json",
        )
        save_json(performance, experiments_dir / "performance.json")
        save_json(
            {
                "experiment_id": tracker.experiment_id,
                "loaded_artifacts": [
                    "train.parquet",
                    "validation.parquet",
                    "RecallDataset.load (train artifacts only)",
                ],
                "test_artifacts_loaded": False,
                "evaluated_users": len(eval_users),
                "windows": [window.stats for window in windows],
                "performance": performance,
            },
            experiments_dir / "run_metadata.json",
        )

        tracker.record["router_evaluation"] = {
            "schemes": [SCHEME_POPULAR, SCHEME_FUSION, SCHEME_ROUTER],
            "overall": aggregate["overall"],
            "route_summary": aggregate["route_summary"],
            "by_scheme_state": aggregate["by_scheme_state"],
            "windows": window_stats,
        }
        elapsed = time.perf_counter() - run_started
        tracker.record["elapsed_seconds"] = round(elapsed, 2)
        tracker.finish()
        tracker.close()
        logger.info(
            "Batch 6.2.4 finished in %.1fs; artifacts in %s",
            elapsed,
            experiments_dir,
        )
        return {
            "experiment_id": tracker.experiment_id,
            "aggregate": aggregate,
            "experiments_dir": str(experiments_dir),
        }
    except BaseException as exc:
        tracker.fail(exc)
        tracker.close()
        raise


if __name__ == "__main__":
    main()
