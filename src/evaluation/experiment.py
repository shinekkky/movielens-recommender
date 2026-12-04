"""Lightweight experiment tracking, config validation, and event logging."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from src.recall.als import ALSConfig, ALSConfigError
from src.recall.fusion import FusionConfigError
from src.utils.config import Config
from src.utils.io import load_json

EXPERIMENT_EVENTS = (
    "experiment_start",
    "model_fit_start",
    "model_fit_success",
    "recall_start",
    "recall_success",
    "evaluation_start",
    "evaluation_success",
    "experiment_finish",
    "experiment_failed",
)


class ExperimentConfigError(ValueError):
    """Raised when Batch 4 experiment configuration is invalid."""


def _validate_mapping_section(section: Mapping[str, Any], name: str) -> None:
    if not isinstance(section, Mapping):
        raise ExperimentConfigError(f"config section {name!r} must be a mapping")


def validate_batch4_config(config: Config) -> None:
    """Validate ALS, fusion, and recall-evaluation configuration values."""
    _validate_mapping_section(config["recommendation"], "recommendation")
    als_cfg = config["recommendation"]["als"]
    _validate_mapping_section(als_cfg, "recommendation.als")
    try:
        als_params = ALSConfig(
            factors=int(als_cfg["factors"]),
            regularization=float(als_cfg["regularization"]),
            iterations=int(als_cfg["iterations"]),
            alpha=float(als_cfg["alpha"]),
            random_state=int(als_cfg["random_state"]),
            num_threads=int(als_cfg.get("num_threads", 1)),
            model_version=str(als_cfg["model_version"]),
        )
        als_params.validate()
    except ALSConfigError as exc:
        raise ExperimentConfigError(f"ALS config invalid: {exc}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentConfigError(f"ALS config malformed: {exc}") from exc

    fusion_cfg = config["recommendation"]["fusion"]
    _validate_mapping_section(fusion_cfg, "recommendation.fusion")
    try:
        per_source = int(fusion_cfg["per_source_candidates"])
        sources = list(fusion_cfg["sources"])
        rrf_constant = float(fusion_cfg["rrf"]["c"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentConfigError(f"Fusion config malformed: {exc}") from exc
    if per_source < 1:
        raise ExperimentConfigError("fusion.per_source_candidates must be positive")
    if sorted(sources) != ["als", "item_cf", "popular", "user_cf"]:
        raise ExperimentConfigError(
            "fusion.sources must be exactly [popular, item_cf, user_cf, als]"
        )

    weighted_cfg = fusion_cfg["weighted"]
    _validate_mapping_section(weighted_cfg, "recommendation.fusion.weighted")
    try:
        from src.recall.fusion import validate_fusion_weights

        validate_fusion_weights(weighted_cfg["weights"])
    except FusionConfigError as exc:
        raise ExperimentConfigError(f"Fusion weights invalid: {exc}") from exc

    if not rrf_constant >= 0:
        raise ExperimentConfigError("fusion.rrf.c must be non-negative")

    evaluation_cfg = config["evaluation"]
    _validate_mapping_section(evaluation_cfg, "evaluation")
    try:
        k_list = [int(k) for k in evaluation_cfg["recall_k_list"]]
        min_positives = int(evaluation_cfg["min_validation_positives"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ExperimentConfigError(f"Evaluation config malformed: {exc}") from exc
    if not k_list or any(k < 1 for k in k_list):
        raise ExperimentConfigError(
            "evaluation.recall_k_list must contain positive integers"
        )
    if min_positives < 1:
        raise ExperimentConfigError(
            "evaluation.min_validation_positives must be positive"
        )


def dataset_versions(config: Config) -> dict[str, str]:
    """Return dataset/split provenance strings from Batch 1/2 metadata."""
    dataset_version = "unknown"
    split_version = "unknown"
    try:
        batch1 = load_json(config.path("results_dir") / "batch1_data_quality.json")
        dataset_version = f"movielens-1m@{batch1.get('generated_at', 'unknown')}"
    except (OSError, KeyError, ValueError):
        dataset_version = "movielens-1m@unknown"
    try:
        split_meta = load_json(config.path("split_dir") / "split_metadata.json")
        policy = split_meta.get("policy", {})
        split_version = (
            "user-temporal-"
            f"{policy.get('train_ratio')}-{policy.get('validation_ratio')}-"
            f"{policy.get('test_ratio')}@{split_meta.get('generated_at', 'unknown')}"
        )
    except (OSError, KeyError, ValueError):
        split_version = "user-temporal@unknown"
    return {"dataset_version": dataset_version, "split_version": split_version}


def new_experiment_id() -> str:
    """Return a unique experiment identifier."""
    return uuid.uuid4().hex


class ExperimentTracker:
    """Record experiment metadata, stage timings, and structured log events."""

    def __init__(
        self,
        experiments_dir: str | Path,
        *,
        logger_name: str = "batch4.experiment",
    ) -> None:
        self.directory = Path(experiments_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(logger_name)
        self.logger.propagate = False
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
                )
            )
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)
        self._file_handler: logging.FileHandler | None = None
        self.experiment_id = new_experiment_id()
        self.run_log_path = self.directory / "run.log"
        self.record: dict[str, Any] = {
            "experiment_id": self.experiment_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "status": "running",
            "stages": {},
            "algorithms": [],
            "error_type": None,
            "error_message": None,
        }

    def _ensure_file_handler(self) -> None:
        if self._file_handler is None:
            self._file_handler = logging.FileHandler(
                self.run_log_path, encoding="utf-8"
            )
            self._file_handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
                )
            )
            self.logger.addHandler(self._file_handler)

    def start(
        self,
        config: Config,
        *,
        mode: str,
        parameters: dict[str, Any],
    ) -> None:
        """Attach config/provenance and emit experiment_start."""
        self._ensure_file_handler()
        versions = dataset_versions(config)
        self.record.update(
            {
                "mode": mode,
                "parameters": parameters,
                "random_state": int(config["project"]["seed"]),
                "config_snapshot": json.loads(json.dumps(dict(config), default=str)),
                **versions,
            }
        )
        self.event(
            "experiment_start",
            mode=mode,
            dataset_version=self.record["dataset_version"],
            split_version=self.record["split_version"],
        )

    def event(self, name: str, **fields: Any) -> None:
        """Log one structured experiment event."""
        if name not in EXPERIMENT_EVENTS:
            raise ValueError(f"Unknown experiment event {name!r}")
        suffix = " ".join(f"{key}={value}" for key, value in fields.items())
        self.logger.info("%s %s", name, suffix)

    def mark_stage(self, stage: str) -> None:
        """Record the start time of a named stage."""
        self.record["stages"][stage] = {
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "duration_ms": None,
        }
        self._stage_timers = getattr(self, "_stage_timers", {})
        self._stage_timers[stage] = datetime.now()

    def complete_stage(self, stage: str, duration_ms: float) -> None:
        """Attach a measured duration to a stage."""
        entry = self.record["stages"].setdefault(stage, {})
        entry["finished_at"] = datetime.now().isoformat(timespec="seconds")
        entry["duration_ms"] = round(float(duration_ms), 4)

    def add_algorithm_record(self, record: dict[str, Any]) -> None:
        """Append one per-algorithm experiment record."""
        self.record["algorithms"].append(record)

    def fail(self, exc: BaseException) -> None:
        """Mark the experiment failed with error context."""
        self.record["status"] = "failed"
        self.record["error_type"] = type(exc).__name__
        self.record["error_message"] = str(exc)
        self.event("experiment_failed", error_type=type(exc).__name__, error=str(exc))
        self.save()

    def finish(self) -> None:
        """Mark the experiment finished and persist its record."""
        self.record["status"] = "success"
        self.record["finished_at"] = datetime.now().isoformat(timespec="seconds")
        self.event("experiment_finish", status="success")
        self.save()

    def save(self) -> Path:
        """Write experiment.json (also called on failure)."""
        path = self.directory / "experiment.json"
        path.write_text(
            json.dumps(self.record, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return path

    def close(self) -> None:
        """Detach the per-run file handler."""
        if self._file_handler is not None:
            self.logger.removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None
