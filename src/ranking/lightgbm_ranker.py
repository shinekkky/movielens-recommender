"""LightGBM classifier ranker with optional-dependency reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.ranking.base import BaseRanker, RankerError
from src.ranking.feature_schema import FEATURE_NAMES

try:  # pragma: no cover - environment-specific availability
    import lightgbm as lgb
except Exception as exc:  # noqa: BLE001
    lgb = None
    _LIGHTGBM_IMPORT_ERROR = exc
else:
    _LIGHTGBM_IMPORT_ERROR = None

LIGHTGBM_AVAILABLE = lgb is not None


class LightGBMRanker(BaseRanker):
    """LightGBM binary classifier used as a ranking scorer."""

    name = "lightgbm"

    def __init__(
        self,
        *,
        feature_version: str,
        random_seed: int,
        model_version: str = "lightgbm-v1",
        **params: Any,
    ) -> None:
        super().__init__(feature_version=feature_version, random_seed=random_seed)
        if lgb is None:
            raise RankerError(f"LightGBM is unavailable: {_LIGHTGBM_IMPORT_ERROR}")
        self.model_version = model_version
        self.params = dict(params)
        self._model: Any = None

    def _fit_model(self, features: pd.DataFrame, labels: np.ndarray) -> None:
        self._model = lgb.LGBMClassifier(
            random_state=self.random_seed,
            verbosity=-1,
            n_jobs=1,
            **self.params,
        )
        self._model.fit(features, labels)

    def _predict(self, features: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RankerError("LightGBM model is not fitted")
        probabilities = self._model.predict_proba(features)
        classes = list(self._model.classes_)
        if 1 not in classes:
            raise RankerError("LightGBM training data contains only one class")
        return probabilities[:, classes.index(1)]

    def _model_bytes(self) -> bytes:
        if self._model is None:
            raise RankerError("LightGBM ranker is not fitted")
        import io

        buffer = io.BytesIO()
        joblib.dump(self._model, buffer)
        return buffer.getvalue()

    def hyperparameters(self) -> dict[str, Any]:
        return dict(self.params)

    def feature_importance(self) -> dict[str, float]:
        if self._model is None:
            return {}
        values = np.asarray(self._model.feature_importances_, dtype=float)
        return {
            name: float(values[index]) if index < len(values) else 0.0
            for index, name in enumerate(FEATURE_NAMES)
        }

    @classmethod
    def load(cls, directory: str | Path, **kwargs: Any) -> LightGBMRanker:
        path = Path(directory)
        metadata_path = path / "metadata.json"
        model_path = path / "model.bin"
        if not metadata_path.is_file() or not model_path.is_file():
            raise RankerError(f"LightGBM model artifacts missing under {path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        params = dict(metadata.get("hyperparameters", {}))
        params.update(kwargs)
        ranker = cls(
            feature_version=metadata["feature_version"],
            random_seed=int(metadata["random_seed"]),
            model_version=str(metadata["model_version"]),
            **params,
        )
        ranker._model = joblib.load(model_path)
        ranker._fitted = True
        ranker.training_duration_ms = float(metadata.get("training_duration_ms", 0.0))
        ranker.training_sample_count = int(metadata.get("training_sample_count", 0))
        ranker.positive_sample_count = int(metadata.get("positive_sample_count", 0))
        ranker.negative_sample_count = int(metadata.get("negative_sample_count", 0))
        return ranker
