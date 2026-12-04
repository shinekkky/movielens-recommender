"""Batch 4 offline evaluation package."""

from src.evaluation.experiment import (
    EXPERIMENT_EVENTS,
    ExperimentConfigError,
    ExperimentTracker,
    dataset_versions,
    new_experiment_id,
    validate_batch4_config,
)
from src.evaluation.metrics import (
    UserMetrics,
    average_metrics,
    coverage_at_k,
    dedupe_recommended,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    user_metrics,
)
from src.evaluation.recall_evaluator import (
    EvaluationConfig,
    EvaluationError,
    EvaluationSummary,
    RecallEvaluator,
)

__all__ = [
    "EXPERIMENT_EVENTS",
    "EvaluationConfig",
    "EvaluationError",
    "EvaluationSummary",
    "ExperimentConfigError",
    "ExperimentTracker",
    "RecallEvaluator",
    "UserMetrics",
    "average_metrics",
    "coverage_at_k",
    "dataset_versions",
    "dedupe_recommended",
    "hit_rate_at_k",
    "ndcg_at_k",
    "new_experiment_id",
    "precision_at_k",
    "recall_at_k",
    "user_metrics",
    "validate_batch4_config",
]
