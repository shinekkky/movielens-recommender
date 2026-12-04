"""Ranking configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.ranking.config import RankingConfig, RankingConfigError, load_ranking_config
from src.utils.config import PROJECT_ROOT


def test_load_ranking_config() -> None:
    config = load_ranking_config()

    assert config.top_k == 10
    assert config.evaluation_k == (10, 20)
    assert config.feature_version == "batch5-v1"
    assert len(config.window_quantiles) >= 2
    assert config.label_window_days == 90
    assert config.negative_sampling_ratio >= 1
    assert config.paths.report.name == "batch5.md"


def test_ranking_paths_are_absolute() -> None:
    config = load_ranking_config()

    assert config.paths.models_dir.is_absolute()
    assert config.paths.datasets_dir.is_absolute()
    assert config.paths.experiments_dir.is_absolute()
    assert config.paths.report.is_absolute()


def test_missing_config_file(tmp_path: Path) -> None:
    with pytest.raises(RankingConfigError, match="not found"):
        load_ranking_config(tmp_path / "missing.yaml")


def test_invalid_quantiles() -> None:
    config = RankingConfig(window_quantiles=(0.0,))
    with pytest.raises(RankingConfigError, match="window_quantiles"):
        config.validate()


def test_invalid_negative_ratio() -> None:
    config = RankingConfig(negative_sampling_ratio=0.5)
    with pytest.raises(RankingConfigError, match="negative_sampling_ratio"):
        config.validate()


def test_custom_config_path(tmp_path: Path) -> None:
    path = tmp_path / "ranking.yaml"
    path.write_text(
        """
ranking:
  random_seed: 7
  feature_version: custom-v1
  top_k: 5
  evaluation_k: [5]
  per_source_candidates: 20
windows:
  quantiles: [0.5]
  label_window_days: 10
  minimum_history_interactions: 1
  minimum_label_positives: 1
training:
  negative_sampling_ratio: 2
features:
  recent_window_days: 7
  user_activity_edges: [5, 10]
  item_smoothing: 1.0
lr: {C: 0.5}
lightgbm: {n_estimators: 5}
paths:
  models_dir: artifacts/models
  datasets_dir: artifacts/datasets
  features_dir: artifacts/features
  experiments_dir: reports/exp
  report: docs/report.md
""",
        encoding="utf-8",
    )

    config = load_ranking_config(path, base_config=None)

    assert config.random_seed == 7
    assert config.feature_version == "custom-v1"
    assert config.evaluation_k == (5,)
    assert config.paths.models_dir == PROJECT_ROOT / "artifacts/models"
