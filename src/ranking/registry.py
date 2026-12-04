"""Ranker factory and model-name registry."""

from __future__ import annotations

from src.ranking.base import BaseRanker, RankerError
from src.ranking.config import RankingConfig
from src.ranking.feature_schema import FEATURE_VERSION
from src.ranking.lightgbm_ranker import LightGBMRanker
from src.ranking.lr_ranker import LRRanker

RANKERS = ("lr", "lightgbm")


def create_ranker(name: str, ranking_config: RankingConfig) -> BaseRanker:
    """Instantiate a configured ranker; never silently substitutes a model."""
    if name == "lr":
        params = dict(ranking_config.lr)
        return LRRanker(
            feature_version=ranking_config.feature_version or FEATURE_VERSION,
            random_seed=ranking_config.random_seed,
            **params,
        )
    if name == "lightgbm":
        params = dict(ranking_config.lightgbm)
        params.pop("model_version", None)
        return LightGBMRanker(
            feature_version=ranking_config.feature_version or FEATURE_VERSION,
            random_seed=ranking_config.random_seed,
            **params,
        )
    raise RankerError(f"Unknown ranker {name!r}; expected one of {RANKERS}")
