"""Unified ranker interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from src.ranking.feature_schema import FEATURE_NAMES


class RankerError(RuntimeError):
    """Raised when ranker training, prediction, or persistence fails."""


class BaseRanker(ABC):
    """Common fit/predict/save/load contract for all ranking models."""

    name: str
    model_version: str

    def __init__(self, *, feature_version: str, random_seed: int) -> None:
        self.feature_version = feature_version
        self.random_seed = int(random_seed)
        self._fitted = False
        self.training_duration_ms: float = 0.0
        self.training_sample_count: int = 0
        self.positive_sample_count: int = 0
        self.negative_sample_count: int = 0

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _prepare_features(self, features: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(features, pd.DataFrame):
            raise RankerError("Features must be a pandas DataFrame")
        missing = set(FEATURE_NAMES) - set(features.columns)
        ordered = features.reindex(columns=list(FEATURE_NAMES))
        if missing:
            # Missing columns are represented as NaN; models have an explicit
            # missing-value strategy. Source-presence flags still distinguish
            # missing recall values from real zero scores.
            ordered.loc[:, list(missing)] = np.nan
        return ordered

    def fit(self, features: pd.DataFrame, labels: pd.Series | np.ndarray) -> BaseRanker:
        """Train the ranker and record sample/timing metadata."""
        started = perf_counter()
        target = np.asarray(labels, dtype=np.int64)
        if len(target) != len(features):
            raise RankerError("Feature and label lengths differ")
        if not set(np.unique(target)).issubset({0, 1}):
            raise RankerError("Ranker labels must be binary 0/1")
        matrix = self._prepare_features(features)
        self._fit_model(matrix, target)
        self.training_duration_ms = round((perf_counter() - started) * 1000, 4)
        self.training_sample_count = len(target)
        self.positive_sample_count = int(target.sum())
        self.negative_sample_count = int(len(target) - target.sum())
        self._fitted = True
        return self

    @abstractmethod
    def _fit_model(self, features: pd.DataFrame, labels: np.ndarray) -> None:
        """Fit the underlying estimator."""

    @abstractmethod
    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict ranking scores."""

    def predict_score(self, features: pd.DataFrame) -> np.ndarray:
        """Return scores in [0, 1] with higher values ranked first."""
        if not self._fitted:
            raise RankerError(f"{self.name} is not fitted")
        matrix = self._prepare_features(features)
        values = np.asarray(self._predict(matrix), dtype=np.float64).ravel()
        if len(values) != len(features):
            raise RankerError("Ranker returned an invalid score vector length")
        if not np.isfinite(values).all():
            raise RankerError("Ranker produced NaN or Inf scores")
        return values

    @abstractmethod
    def _model_bytes(self) -> bytes:
        """Serialize the estimator for persistence."""

    @abstractmethod
    def feature_importance(self) -> dict[str, float]:
        """Return model-specific feature importance values."""

    def hyperparameters(self) -> dict[str, Any]:
        """Return serializable model hyperparameters."""
        return {}

    def save(self, directory: str | Path) -> dict[str, Path]:
        """Persist the estimator and a JSON metadata contract."""
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        model_path = output / "model.bin"
        metadata_path = output / "metadata.json"
        model_path.write_bytes(self._model_bytes())
        metadata = {
            "ranker": self.name,
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "random_seed": self.random_seed,
            "hyperparameters": self.hyperparameters(),
            "feature_names": list(FEATURE_NAMES),
            "training_duration_ms": self.training_duration_ms,
            "training_sample_count": self.training_sample_count,
            "positive_sample_count": self.positive_sample_count,
            "negative_sample_count": self.negative_sample_count,
            "model_size_bytes": model_path.stat().st_size,
            "feature_importance": self.feature_importance(),
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {"model": model_path, "metadata": metadata_path}

    @classmethod
    @abstractmethod
    def load(cls, directory: str | Path, **kwargs: Any) -> BaseRanker:
        """Load a persisted ranker, validating its feature/model version."""

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_version": self.model_version,
            "feature_version": self.feature_version,
            "random_seed": self.random_seed,
            "hyperparameters": self.hyperparameters(),
            "training_duration_ms": self.training_duration_ms,
            "training_sample_count": self.training_sample_count,
            "positive_sample_count": self.positive_sample_count,
            "negative_sample_count": self.negative_sample_count,
            "model_size_bytes": len(self._model_bytes()),
        }
