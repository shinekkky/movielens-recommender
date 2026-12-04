"""Logistic Regression ranker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ranking.base import BaseRanker, RankerError
from src.ranking.feature_schema import FEATURE_NAMES


class LRRanker(BaseRanker):
    """Probability-based logistic regression with explicit imputation."""

    name = "lr"

    def __init__(
        self,
        *,
        feature_version: str,
        random_seed: int,
        C: float = 1.0,
        class_weight: str | None = "balanced",
        max_iter: int = 2000,
        solver: str = "lbfgs",
        model_version: str = "lr-v1",
    ) -> None:
        super().__init__(feature_version=feature_version, random_seed=random_seed)
        self.model_version = model_version
        self.C = float(C)
        self.class_weight = class_weight
        self.max_iter = int(max_iter)
        self.solver = solver
        if self.C <= 0 or self.max_iter < 1:
            raise RankerError("LR C must be positive and max_iter must be positive")
        self._pipeline: Pipeline | None = None

    def _make_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=0.0,
                        add_indicator=True,
                        keep_empty_features=True,
                    ),
                ),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=self.C,
                        class_weight=self.class_weight,
                        max_iter=self.max_iter,
                        solver=self.solver,
                        random_state=self.random_seed,
                    ),
                ),
            ]
        )

    def _fit_model(self, features: pd.DataFrame, labels: np.ndarray) -> None:
        self._pipeline = self._make_pipeline()
        self._pipeline.fit(features, labels)

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RankerError("LR pipeline is not fitted")
        probabilities = self._pipeline.predict_proba(features)
        classes = list(self._pipeline.named_steps["model"].classes_)
        if 1 not in classes:
            raise RankerError("LR training data contains only one class")
        return probabilities[:, classes.index(1)]

    def _model_bytes(self) -> bytes:
        if self._pipeline is None:
            raise RankerError("LR ranker is not fitted")
        import io

        buffer = io.BytesIO()
        joblib.dump(self._pipeline, buffer)
        return buffer.getvalue()

    def hyperparameters(self) -> dict[str, Any]:
        return {
            "C": self.C,
            "class_weight": self.class_weight,
            "max_iter": self.max_iter,
            "solver": self.solver,
        }

    def feature_importance(self) -> dict[str, float]:
        if self._pipeline is None:
            return {}
        model = self._pipeline.named_steps["model"]
        coefficients = np.asarray(model.coef_).ravel()
        if len(coefficients) != len(FEATURE_NAMES):
            # Imputer indicators add columns; use base coefficients only for the
            # canonical feature names when lengths differ.
            coefficients = coefficients[: len(FEATURE_NAMES)]
        return {
            name: float(value)
            for name, value in zip(FEATURE_NAMES, coefficients, strict=False)
        }

    def save(self, directory: str | Path) -> dict[str, Path]:
        paths = super().save(directory)
        return paths

    @classmethod
    def load(cls, directory: str | Path, **kwargs: Any) -> LRRanker:
        path = Path(directory)
        metadata_path = path / "metadata.json"
        model_path = path / "model.bin"
        if not metadata_path.is_file() or not model_path.is_file():
            raise RankerError(f"LR model artifacts missing under {path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        params = dict(metadata.get("hyperparameters", {}))
        params.update(kwargs)
        ranker = cls(
            feature_version=metadata["feature_version"],
            random_seed=int(metadata["random_seed"]),
            C=float(params.get("C", 1.0)),
            class_weight=params.get("class_weight", "balanced"),
            max_iter=int(params.get("max_iter", 2000)),
            solver=str(params.get("solver", "lbfgs")),
            model_version=str(metadata["model_version"]),
        )
        ranker._pipeline = joblib.load(model_path)
        ranker._fitted = True
        ranker.training_duration_ms = float(metadata.get("training_duration_ms", 0.0))
        ranker.training_sample_count = int(metadata.get("training_sample_count", 0))
        ranker.positive_sample_count = int(metadata.get("positive_sample_count", 0))
        ranker.negative_sample_count = int(metadata.get("negative_sample_count", 0))
        return ranker
