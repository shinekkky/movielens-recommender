"""Feature construction and statistical reporting for ranking candidates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.ranking.feature_schema import (
    FEATURE_NAMES,
    LABEL_FIELD,
    validate_feature_frame,
)
from src.ranking.features import FeatureContext


class FeatureBuilder:
    """Build model features from a single pre-cutoff FeatureContext."""

    def __init__(self, context: FeatureContext) -> None:
        self.context = context

    def build(self, candidates: pd.DataFrame) -> pd.DataFrame:
        features = self.context.build(candidates)
        validate_feature_frame(list(features.columns))
        return features

    def build_with_labels(
        self, candidates: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        if LABEL_FIELD not in candidates.columns:
            raise ValueError("Training candidates must include the label field")
        labels = candidates[LABEL_FIELD].astype(np.int64).reset_index(drop=True)
        features = self.build(candidates).reset_index(drop=True)
        return features, labels

    def statistics(
        self,
        features: pd.DataFrame,
        labels: pd.Series | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return missingness, distributions, and positive/negative comparisons."""
        return feature_statistics(
            features,
            labels,
            feature_version=self.context.feature_version,
        )


def feature_statistics(
    features: pd.DataFrame,
    labels: pd.Series | np.ndarray | None = None,
    *,
    feature_version: str = "batch5-v1",
) -> dict[str, Any]:
    """Compute deterministic feature distribution diagnostics."""
    validate_feature_frame(list(features.columns))
    report: dict[str, Any] = {
        "feature_version": feature_version,
        "row_count": len(features),
        "feature_count": len(FEATURE_NAMES),
        "features": {},
    }
    label_array = None if labels is None else np.asarray(labels, dtype=np.int64)
    for column in FEATURE_NAMES:
        values = pd.to_numeric(features[column], errors="coerce")
        finite = values.replace([np.inf, -np.inf], np.nan)
        entry: dict[str, Any] = {
            "dtype": str(values.dtype),
            "missing_rate": float(values.isna().mean()),
            "mean": _safe_stat(finite.mean()),
            "std": _safe_stat(finite.std()),
            "min": _safe_stat(finite.min()),
            "max": _safe_stat(finite.max()),
        }
        if label_array is not None and len(label_array) == len(values):
            positive = finite[label_array == 1]
            negative = finite[label_array == 0]
            entry["positive_mean"] = _safe_stat(positive.mean())
            entry["negative_mean"] = _safe_stat(negative.mean())
            entry["positive_missing_rate"] = float(positive.isna().mean())
            entry["negative_missing_rate"] = float(negative.isna().mean())
        report["features"][column] = entry
    return report


def _safe_stat(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    try:
        output = float(value)
    except (TypeError, ValueError):
        return None
    return output if np.isfinite(output) else None
