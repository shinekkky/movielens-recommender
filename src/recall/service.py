"""Uniform recall service for Batch 3 and later model comparison."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np

from src.recall.base import BaseRecommender, RecommendationError, RecommendationOutcome
from src.recall.data import RecallDataset
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender
from src.recall.popular import PopularConfig, PopularRecommender
from src.recall.user_cf import UserCFConfig, UserCFRecommender
from src.utils.config import Config

ALGORITHMS = ("popular", "item_cf", "user_cf")


class RecallService:
    """Load Train artifacts and expose all recall algorithms uniformly."""

    def __init__(self, dataset: RecallDataset, config: Config) -> None:
        self.dataset = dataset
        self.config = config
        rec_cfg = config["recommendation"]
        self.default_top_k = int(rec_cfg["default_top_k"])
        self.max_top_k = int(rec_cfg["max_top_k"])
        self._recommenders: dict[str, BaseRecommender] = {}
        self._build_times_ms: dict[str, float] = {}
        self._build_peak_bytes: dict[str, int] = {}

    @classmethod
    def from_config(cls, config: Config) -> RecallService:
        return cls(RecallDataset.load(config), config)

    def recommenders(self) -> dict[str, BaseRecommender]:
        """Build all enabled algorithms lazily in deterministic order."""
        for algorithm in ALGORITHMS:
            self.get_recommender(algorithm)
        return dict(self._recommenders)

    def get_recommender(self, algorithm: str) -> BaseRecommender:
        """Return one cached recommender instance."""
        if algorithm not in ALGORITHMS:
            raise RecommendationError(
                f"Unknown algorithm {algorithm!r}; expected one of {ALGORITHMS}"
            )
        if algorithm in self._recommenders:
            return self._recommenders[algorithm]

        started = perf_counter()
        if algorithm == "popular":
            popular_cfg = self.config["recommendation"]["popular"]
            recommender: BaseRecommender = PopularRecommender(
                self.dataset,
                config=PopularConfig(
                    min_positive_users=int(popular_cfg["min_positive_users"]),
                ),
                default_top_k=self.default_top_k,
                max_top_k=self.max_top_k,
            )
        elif algorithm == "item_cf":
            item_cfg = self.config["recommendation"]["item_cf"]
            recommender = ItemCFRecommender(
                self.dataset,
                config=ItemCFConfig(
                    top_neighbors=int(item_cfg["top_neighbors"]),
                    min_cooccurrence=int(item_cfg["min_cooccurrence"]),
                    similarity_threshold=float(item_cfg["similarity_threshold"]),
                ),
                default_top_k=self.default_top_k,
                max_top_k=self.max_top_k,
            )
        else:
            user_cfg = self.config["recommendation"]["user_cf"]
            recommender = UserCFRecommender(
                self.dataset,
                config=UserCFConfig(
                    top_neighbors=int(user_cfg["top_neighbors"]),
                    similarity_threshold=float(user_cfg["similarity_threshold"]),
                ),
                default_top_k=self.default_top_k,
                max_top_k=self.max_top_k,
            )
        self._recommenders[algorithm] = recommender
        self._build_times_ms[algorithm] = round((perf_counter() - started) * 1000, 4)
        return recommender

    def recommend(
        self,
        algorithm: str,
        user_id: int,
        *,
        top_k: int | None = None,
        exclude_seen: bool = True,
    ) -> RecommendationOutcome:
        recommender = self.get_recommender(algorithm)
        return recommender.recommend_with_details(
            user_id,
            top_k=self.default_top_k if top_k is None else top_k,
            exclude_seen=exclude_seen,
        )

    def sample_user_ids(
        self,
        n_users: int,
        *,
        explicit_user_ids: list[int] | None = None,
    ) -> list[int]:
        """Choose explicit users or deterministic evenly spaced Train users."""
        if explicit_user_ids:
            return [int(user_id) for user_id in explicit_user_ids]
        if n_users < 1:
            raise RecommendationError("sample user count must be positive")
        if n_users >= self.dataset.n_users:
            return [int(user_id) for user_id in self.dataset.user_ids]
        indices = np.linspace(0, self.dataset.n_users - 1, num=n_users, dtype=np.int64)
        return [int(self.dataset.user_ids[index]) for index in indices]

    def build_times_ms(self) -> dict[str, float]:
        return dict(self._build_times_ms)

    def set_build_peak_bytes(self, algorithm: str, peak_bytes: int) -> None:
        self._build_peak_bytes[algorithm] = int(peak_bytes)

    def build_peak_bytes(self) -> dict[str, int]:
        return dict(self._build_peak_bytes)

    def model_stats(self) -> dict[str, Any]:
        return {
            algorithm: self.get_recommender(algorithm).stats()
            for algorithm in ALGORITHMS
        }

    def service_stats(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset.stats(),
            "default_top_k": self.default_top_k,
            "max_top_k": self.max_top_k,
            "build_times_ms": self.build_times_ms(),
            "build_peak_bytes": self.build_peak_bytes(),
            "models": self.model_stats(),
        }
