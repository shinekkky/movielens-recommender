"""Batch 3/4 recall algorithms and shared interfaces."""

from src.recall.als import ALSConfig, ALSConfigError, ALSModelError, ALSRecommender
from src.recall.base import (
    BaseRecommender,
    Recommendation,
    RecommendationCore,
    RecommendationError,
    RecommendationOutcome,
)
from src.recall.data import RecallDataError, RecallDataset, dataset_from_frames
from src.recall.fusion import (
    SOURCES,
    FusionConfigError,
    RRFFusionRecommender,
    WeightedFusionRecommender,
)
from src.recall.item_cf import ItemCFConfig, ItemCFRecommender, SimilarItem
from src.recall.popular import PopularConfig, PopularRecommender
from src.recall.service import ALGORITHMS, RecallService
from src.recall.similarity import (
    ItemSimilarityModel,
    SimilarityError,
    SimilarUser,
    build_item_similarity,
    item_cosine_similarity,
    normalize_rows_l2,
    top_k_similar_users,
    truncate_top_k_neighbors,
    user_similarity_scores,
)
from src.recall.user_cf import UserCFConfig, UserCFRecommender

__all__ = [
    "ALGORITHMS",
    "SOURCES",
    "ALSConfig",
    "ALSConfigError",
    "ALSModelError",
    "ALSRecommender",
    "BaseRecommender",
    "FusionConfigError",
    "ItemCFConfig",
    "ItemCFRecommender",
    "ItemSimilarityModel",
    "PopularConfig",
    "PopularRecommender",
    "RRFFusionRecommender",
    "RecallDataError",
    "RecallDataset",
    "RecallService",
    "Recommendation",
    "RecommendationCore",
    "RecommendationError",
    "RecommendationOutcome",
    "SimilarItem",
    "SimilarUser",
    "SimilarityError",
    "UserCFConfig",
    "UserCFRecommender",
    "WeightedFusionRecommender",
    "build_item_similarity",
    "dataset_from_frames",
    "item_cosine_similarity",
    "normalize_rows_l2",
    "top_k_similar_users",
    "truncate_top_k_neighbors",
    "user_similarity_scores",
]
