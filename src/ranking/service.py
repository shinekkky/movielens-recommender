"""Unified ranking service, decoupled from recall generation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.ranking.base import BaseRanker, RankerError
from src.ranking.feature_schema import FEATURE_NAMES
from src.recall.base import Recommendation
from src.recall.data import RecallDataset


class RankingService:
    """Rank precomputed recall candidates; does not call recall algorithms."""

    def __init__(
        self,
        ranker: BaseRanker,
        dataset: RecallDataset,
        *,
        max_top_k: int = 100,
    ) -> None:
        self.ranker = ranker
        self.dataset = dataset
        self.max_top_k = max_top_k

    def set_ranker(self, ranker: BaseRanker) -> None:
        """Switch the active model without changing the candidate pipeline."""
        self.ranker = ranker

    def score_candidates(
        self,
        user_id: int,
        candidates: pd.DataFrame,
    ) -> pd.DataFrame:
        """Return a copy of one user's candidates with ``ranker_score``."""
        if candidates.empty:
            return candidates.assign(ranker_score=pd.Series(dtype=float))
        if "user_id" in candidates.columns:
            frame = candidates.loc[
                candidates["user_id"].astype(int) == int(user_id)
            ].copy()
        else:
            frame = candidates.copy()
        if frame.empty:
            return frame.assign(ranker_score=pd.Series(dtype=float))
        scores = self.ranker.predict_score(frame)
        frame["ranker_score"] = scores
        return frame

    def rank(
        self,
        user_id: int,
        candidates: pd.DataFrame,
        top_k: int | None = None,
        exclude_seen: bool = True,
    ) -> list[Recommendation]:
        """Rank one user's candidates, deduplicate, filter seen, and cut Top-K."""
        resolved_top_k = 10 if top_k is None else int(top_k)
        if not 1 <= resolved_top_k <= self.max_top_k:
            raise RankerError(f"top_k must be between 1 and {self.max_top_k}")
        user_index = self.dataset.user_index(int(user_id))
        if user_index is None:
            return []
        scored = self.score_candidates(int(user_id), candidates)
        if scored.empty:
            return []
        if "movie_id" not in scored.columns:
            raise RankerError("Candidates must include movie_id")
        scored = scored.dropna(subset=["movie_id", "ranker_score"])
        scored = scored.sort_values(
            ["ranker_score", "movie_id"], ascending=[False, True]
        )
        scored = scored.drop_duplicates(subset=["movie_id"], keep="first")
        if exclude_seen:
            seen = {
                int(self.dataset.movie_ids[index])
                for index in self.dataset.interaction_indices(user_index)
            }
            scored = scored.loc[~scored["movie_id"].astype(int).isin(seen)]
        selected = scored.head(resolved_top_k)
        recommendations: list[Recommendation] = []
        for rank, (_, row) in enumerate(selected.iterrows(), start=1):
            metadata = {
                "model_version": self.ranker.model_version,
                "feature_version": self.ranker.feature_version,
                "ranker": self.ranker.name,
            }
            if "recall_sources" in row and isinstance(row["recall_sources"], str):
                metadata["recall_sources"] = row["recall_sources"].split("|")
            for source in ("popular", "item_cf", "user_cf", "als"):
                rank_column = f"{source}_rank"
                score_column = f"{source}_score"
                if rank_column in row and pd.notna(row[rank_column]):
                    metadata[f"{source}_rank"] = float(row[rank_column])
                if score_column in row and pd.notna(row[score_column]):
                    metadata[f"{source}_score"] = float(row[score_column])
            recommendations.append(
                Recommendation(
                    user_id=int(user_id),
                    movie_id=int(row["movie_id"]),
                    score=float(row["ranker_score"]),
                    rank=rank,
                    algorithm=self.ranker.name,
                    metadata=metadata,
                )
            )
        return recommendations

    def rank_batch(
        self,
        candidates: pd.DataFrame,
        top_k: int | None = None,
        exclude_seen: bool = True,
    ) -> dict[int, list[Recommendation]]:
        """Rank all users' candidates in one DataFrame."""
        if candidates.empty:
            return {}
        user_column = "user_id" if "user_id" in candidates.columns else None
        if user_column is None:
            raise RankerError("Batch candidates must include user_id")
        results: dict[int, list[Recommendation]] = {}
        for user_id, group in candidates.groupby("user_id", sort=False):
            results[int(user_id)] = self.rank(
                int(user_id), group, top_k=top_k, exclude_seen=exclude_seen
            )
        return results

    def predict_scores(self, candidates: pd.DataFrame) -> np.ndarray:
        """Score a candidate DataFrame directly (used by evaluation adapters)."""
        if candidates.empty:
            return np.array([], dtype=float)
        return self.ranker.predict_score(candidates)

    @staticmethod
    def feature_columns() -> tuple[str, ...]:
        return FEATURE_NAMES
