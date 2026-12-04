"""LR / LightGBM ranker training, prediction, and persistence tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ranking.base import RankerError
from src.ranking.config import RankingConfig
from src.ranking.feature_schema import FEATURE_NAMES, FEATURE_VERSION
from src.ranking.lightgbm_ranker import LIGHTGBM_AVAILABLE, LightGBMRanker
from src.ranking.lr_ranker import LRRanker
from src.ranking.registry import create_ranker


def _training_frame(rows: int = 300, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data = {name: rng.normal(size=rows) for name in FEATURE_NAMES}
    frame = pd.DataFrame(data)
    frame.loc[frame.index[:10], "item_cf_score"] = np.nan
    score = frame["user_positive_ratio"] + frame["item_positive_ratio"] * 0.5
    labels = pd.Series((score + rng.normal(scale=0.2, size=rows) > 0.8).astype(int))
    return frame, labels


def _lr() -> LRRanker:
    return LRRanker(feature_version=FEATURE_VERSION, random_seed=42, C=0.5)


def test_lr_fit_predict_shape_and_range() -> None:
    features, labels = _training_frame()
    ranker = _lr().fit(features, labels)

    scores = ranker.predict_score(features.head(20))

    assert scores.shape == (20,)
    assert np.isfinite(scores).all()
    assert ((scores >= 0) & (scores <= 1)).all()


def test_lr_reproducible() -> None:
    features, labels = _training_frame()
    first = _lr().fit(features, labels).predict_score(features.head(30))
    second = _lr().fit(features, labels).predict_score(features.head(30))

    assert np.allclose(first, second)


def test_lr_save_load_roundtrip(tmp_path) -> None:
    features, labels = _training_frame()
    ranker = _lr().fit(features, labels)
    paths = ranker.save(tmp_path / "lr")
    loaded = LRRanker.load(tmp_path / "lr")

    assert paths["model"].is_file()
    assert paths["metadata"].is_file()
    assert loaded.is_fitted
    assert np.allclose(
        loaded.predict_score(features.head(20)), ranker.predict_score(features.head(20))
    )


def test_lr_feature_importance_has_schema_keys() -> None:
    features, labels = _training_frame()
    importance = _lr().fit(features, labels).feature_importance()

    assert set(FEATURE_NAMES).issubset(importance.keys())


def test_lr_missing_values_are_handled() -> None:
    features, labels = _training_frame()
    ranker = _lr().fit(features, labels)
    features = features.copy()
    features.loc[:, "als_rank"] = np.nan
    scores = ranker.predict_score(features.head(10))

    assert np.isfinite(scores).all()


def test_ranker_rejects_unfitted_prediction() -> None:
    ranker = _lr()
    with pytest.raises(RankerError, match="not fitted"):
        ranker.predict_score(pd.DataFrame(columns=FEATURE_NAMES))


def test_ranker_rejects_length_mismatch() -> None:
    features, labels = _training_frame(50)
    with pytest.raises(RankerError, match="length"):
        _lr().fit(features, labels.head(10))


def test_ranker_rejects_non_binary_labels() -> None:
    features, labels = _training_frame(50)
    bad = labels.copy()
    bad.iloc[0] = 2
    with pytest.raises(RankerError, match="binary"):
        _lr().fit(features, bad)


def test_lr_metadata_records_hyperparameters() -> None:
    features, labels = _training_frame()
    ranker = _lr().fit(features, labels)
    metadata = ranker.metadata()

    assert metadata["name"] == "lr"
    assert metadata["feature_version"] == FEATURE_VERSION
    assert metadata["hyperparameters"]["C"] == 0.5
    assert metadata["training_sample_count"] == len(features)
    assert metadata["positive_sample_count"] + metadata["negative_sample_count"] == len(
        features
    )


def test_registry_creates_configured_rankers() -> None:
    config = RankingConfig(
        random_seed=42,
        lr={"C": 0.2, "class_weight": "balanced", "max_iter": 10},
        lightgbm={"n_estimators": 3, "model_version": "test-lgb"},
    )

    lr = create_ranker("lr", config)
    assert isinstance(lr, LRRanker)
    assert lr.C == 0.2

    if LIGHTGBM_AVAILABLE:
        lightgbm = create_ranker("lightgbm", config)
        assert isinstance(lightgbm, LightGBMRanker)
        assert lightgbm.params["n_estimators"] == 3


def test_registry_unknown_ranker() -> None:
    with pytest.raises(RankerError, match="Unknown"):
        create_ranker("xgboost", RankingConfig())


@pytest.mark.skipif(not LIGHTGBM_AVAILABLE, reason="LightGBM unavailable")
def test_lightgbm_fit_predict_and_importance() -> None:
    features, labels = _training_frame()
    ranker = LightGBMRanker(
        feature_version=FEATURE_VERSION,
        random_seed=42,
        n_estimators=15,
        learning_rate=0.1,
        num_leaves=7,
    ).fit(features, labels)

    scores = ranker.predict_score(features.head(20))
    importance = ranker.feature_importance()

    assert scores.shape == (20,)
    assert np.isfinite(scores).all()
    assert set(FEATURE_NAMES).issubset(importance.keys())


@pytest.mark.skipif(not LIGHTGBM_AVAILABLE, reason="LightGBM unavailable")
def test_lightgbm_reproducible() -> None:
    features, labels = _training_frame()
    parameters = {
        "n_estimators": 10,
        "learning_rate": 0.1,
        "num_leaves": 7,
    }
    first = LightGBMRanker(
        feature_version=FEATURE_VERSION, random_seed=42, **parameters
    ).fit(features, labels)
    second = LightGBMRanker(
        feature_version=FEATURE_VERSION, random_seed=42, **parameters
    ).fit(features, labels)

    assert np.allclose(
        first.predict_score(features.head(30)), second.predict_score(features.head(30))
    )


@pytest.mark.skipif(not LIGHTGBM_AVAILABLE, reason="LightGBM unavailable")
def test_lightgbm_save_load_roundtrip(tmp_path) -> None:
    features, labels = _training_frame()
    ranker = LightGBMRanker(
        feature_version=FEATURE_VERSION,
        random_seed=42,
        n_estimators=10,
        learning_rate=0.1,
    ).fit(features, labels)
    ranker.save(tmp_path / "lgb")
    loaded = LightGBMRanker.load(tmp_path / "lgb")

    assert np.allclose(
        loaded.predict_score(features.head(20)), ranker.predict_score(features.head(20))
    )


def test_load_missing_model_errors(tmp_path) -> None:
    with pytest.raises(RankerError, match="missing"):
        LRRanker.load(tmp_path / "missing")
