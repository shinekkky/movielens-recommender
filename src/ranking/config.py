"""Ranking-specific configuration with explicit global-time window policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.utils.config import PROJECT_ROOT, Config


class RankingConfigError(ValueError):
    """Raised when ranking configuration is invalid."""


@dataclass(frozen=True)
class RankingPaths:
    models_dir: Path
    datasets_dir: Path
    features_dir: Path
    experiments_dir: Path
    report: Path


@dataclass(frozen=True)
class RankingConfig:
    """Settings for global rolling-window labels, features, and rankers."""

    random_seed: int = 42
    feature_version: str = "batch5-v1"
    top_k: int = 10
    evaluation_k: tuple[int, ...] = (10, 20)
    per_source_candidates: int = 100
    window_quantiles: tuple[float, ...] = (0.60, 0.75)
    label_window_days: int = 30
    minimum_history_interactions: int = 10
    minimum_label_positives: int = 1
    negative_sampling_ratio: float = 3.0
    recent_window_days: int = 30
    user_activity_edges: tuple[int, ...] = (10, 50)
    item_smoothing: float = 1.0
    lr: dict[str, Any] = field(default_factory=dict)
    lightgbm: dict[str, Any] = field(default_factory=dict)
    paths: RankingPaths = field(
        default_factory=lambda: RankingPaths(
            models_dir=PROJECT_ROOT / "artifacts" / "ranking" / "models",
            datasets_dir=PROJECT_ROOT / "artifacts" / "ranking" / "datasets",
            features_dir=PROJECT_ROOT / "artifacts" / "ranking" / "features",
            experiments_dir=PROJECT_ROOT / "reports" / "experiments" / "batch5",
            report=PROJECT_ROOT / "docs" / "reports" / "batch5.md",
        )
    )

    def validate(self) -> None:
        if not self.feature_version:
            raise RankingConfigError("feature_version must not be empty")
        if self.top_k < 1:
            raise RankingConfigError("top_k must be positive")
        if not self.evaluation_k or any(k < 1 for k in self.evaluation_k):
            raise RankingConfigError("evaluation_k must contain positive integers")
        if self.per_source_candidates < 1:
            raise RankingConfigError("per_source_candidates must be positive")
        if not self.window_quantiles or any(
            not 0.0 < q < 1.0 for q in self.window_quantiles
        ):
            raise RankingConfigError(
                "window_quantiles must lie strictly between 0 and 1"
            )
        if list(self.window_quantiles) != sorted(self.window_quantiles):
            raise RankingConfigError("window_quantiles must be ascending")
        if self.label_window_days < 1:
            raise RankingConfigError("label_window_days must be positive")
        if self.minimum_history_interactions < 1:
            raise RankingConfigError("minimum_history_interactions must be positive")
        if self.minimum_label_positives < 1:
            raise RankingConfigError("minimum_label_positives must be positive")
        if self.negative_sampling_ratio < 1:
            raise RankingConfigError("negative_sampling_ratio must be at least 1")
        if self.recent_window_days < 1:
            raise RankingConfigError("recent_window_days must be positive")
        if len(self.user_activity_edges) != 2 or list(
            self.user_activity_edges
        ) != sorted(self.user_activity_edges):
            raise RankingConfigError("user_activity_edges must be two ascending values")
        if self.item_smoothing < 0:
            raise RankingConfigError("item_smoothing must be non-negative")


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_ranking_config(
    path: str | Path | None = None,
    *,
    base_config: Config | None = None,
) -> RankingConfig:
    """Load ``configs/ranking.yaml`` and resolve its output paths."""
    root = base_config.root if base_config is not None else PROJECT_ROOT
    config_path = Path(path) if path is not None else root / "configs" / "ranking.yaml"
    if not config_path.is_absolute():
        config_path = root / config_path
    if not config_path.exists():
        raise RankingConfigError(f"Ranking config not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "ranking" not in raw:
        raise RankingConfigError("ranking.yaml must contain a 'ranking' mapping")
    ranking = raw["ranking"]
    windows = raw.get("windows", {})
    training = raw.get("training", {})
    features = raw.get("features", {})
    paths = raw.get("paths", {})
    try:
        config = RankingConfig(
            random_seed=int(ranking["random_seed"]),
            feature_version=str(ranking["feature_version"]),
            top_k=int(ranking["top_k"]),
            evaluation_k=tuple(int(k) for k in ranking["evaluation_k"]),
            per_source_candidates=int(ranking["per_source_candidates"]),
            window_quantiles=tuple(float(q) for q in windows["quantiles"]),
            label_window_days=int(windows["label_window_days"]),
            minimum_history_interactions=int(windows["minimum_history_interactions"]),
            minimum_label_positives=int(windows["minimum_label_positives"]),
            negative_sampling_ratio=float(training["negative_sampling_ratio"]),
            recent_window_days=int(features["recent_window_days"]),
            user_activity_edges=tuple(
                int(edge) for edge in features["user_activity_edges"]
            ),
            item_smoothing=float(features["item_smoothing"]),
            lr=dict(raw.get("lr", {})),
            lightgbm=dict(raw.get("lightgbm", {})),
            paths=RankingPaths(
                models_dir=_resolve_path(paths["models_dir"], root),
                datasets_dir=_resolve_path(paths["datasets_dir"], root),
                features_dir=_resolve_path(paths["features_dir"], root),
                experiments_dir=_resolve_path(paths["experiments_dir"], root),
                report=_resolve_path(paths["report"], root),
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise RankingConfigError(f"ranking.yaml malformed: {exc}") from exc
    config.validate()
    return config
