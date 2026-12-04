"""Fixed feature schema for Batch 5 ranking.

Feature order is part of the model contract: training and inference must use
exactly this order. Labels, IDs, and recall-source names are deliberately
excluded from the model matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_VERSION = "batch5-v1"
LABEL_FIELD = "label"
GROUP_FIELD = "user_id"
ITEM_FIELD = "movie_id"
CANDIDATE_ID_FIELD = "candidate_id"
CANDIDATE_GENERATION_VERSION = "batch5-inner-window-v1"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    dtype: str
    description: str
    missing_policy: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        "user_history_count",
        "int64",
        "Number of interactions in the prediction window history",
        "0",
    ),
    FeatureSpec(
        "user_positive_count",
        "int64",
        "Number of rating>=4 interactions in history",
        "0",
    ),
    FeatureSpec(
        "user_positive_ratio",
        "float64",
        "Positive interactions divided by history count",
        "0.0",
    ),
    FeatureSpec(
        "user_avg_rating",
        "float64",
        "Mean historical rating for the user",
        "NaN",
    ),
    FeatureSpec(
        "user_history_recency_days",
        "float64",
        "Days from prediction cutoff to the user's latest history event",
        "NaN when no history",
    ),
    FeatureSpec(
        "user_activity_level",
        "int64",
        "Train-history activity bucket (0/1/2 by configured edges)",
        "0",
    ),
    FeatureSpec(
        "item_history_count",
        "int64",
        "Number of historical interactions with the item",
        "0",
    ),
    FeatureSpec(
        "item_positive_count",
        "int64",
        "Number of historical positive interactions with the item",
        "0",
    ),
    FeatureSpec(
        "item_positive_ratio",
        "float64",
        "Smoothed positive ratio (pos+s)/(hist+2s)",
        "smoothed prior 0.5",
    ),
    FeatureSpec(
        "item_avg_rating",
        "float64",
        "Mean historical rating for the item",
        "NaN when no history",
    ),
    FeatureSpec(
        "item_popularity_rank",
        "float64",
        "1-based rank by historical positive count; NaN for zero-support items",
        "NaN",
    ),
    FeatureSpec(
        "item_recent_popularity",
        "int64",
        "Interactions in the configured recent window before cutoff",
        "0",
    ),
    FeatureSpec(
        "item_in_history",
        "int64",
        "Whether the item has any pre-cutoff interaction",
        "0",
    ),
    FeatureSpec(
        "user_item_history_count",
        "int64",
        "Number of historical interactions between this user and item",
        "0",
    ),
    FeatureSpec(
        "user_item_last_interaction_gap_days",
        "float64",
        "Days from prediction cutoff to the pair's latest historical interaction",
        "NaN when unseen",
    ),
    FeatureSpec(
        "user_item_mean_rating",
        "float64",
        "Mean historical rating for this user-item pair",
        "NaN when unseen",
    ),
    FeatureSpec(
        "user_item_seen_flag",
        "int64",
        "Whether the pair appeared in pre-cutoff history",
        "0",
    ),
    FeatureSpec(
        "recall_source_count",
        "int64",
        "Number of recall sources that produced the candidate",
        "0",
    ),
    FeatureSpec("popular_rank", "float64", "Popular source rank", "NaN if absent"),
    FeatureSpec("item_cf_rank", "float64", "ItemCF source rank", "NaN if absent"),
    FeatureSpec("user_cf_rank", "float64", "UserCF source rank", "NaN if absent"),
    FeatureSpec("als_rank", "float64", "ALS source rank", "NaN if absent"),
    FeatureSpec("popular_score", "float64", "Raw Popular score", "NaN if absent"),
    FeatureSpec("item_cf_score", "float64", "Raw ItemCF score", "NaN if absent"),
    FeatureSpec("user_cf_score", "float64", "Raw UserCF score", "NaN if absent"),
    FeatureSpec("als_score", "float64", "Raw ALS score", "NaN if absent"),
    FeatureSpec(
        "weighted_fusion_score",
        "float64",
        "Min-max normalized weighted fusion score",
        "NaN if unavailable",
    ),
    FeatureSpec(
        "weighted_fusion_rank",
        "float64",
        "Weighted fusion rank",
        "NaN if unavailable",
    ),
    FeatureSpec(
        "rrf_fusion_score",
        "float64",
        "Reciprocal Rank Fusion score",
        "NaN if unavailable",
    ),
    FeatureSpec("rrf_fusion_rank", "float64", "RRF fusion rank", "NaN if unavailable"),
    FeatureSpec("popular_present", "int64", "Popular source hit indicator", "0"),
    FeatureSpec("item_cf_present", "int64", "ItemCF source hit indicator", "0"),
    FeatureSpec("user_cf_present", "int64", "UserCF source hit indicator", "0"),
    FeatureSpec("als_present", "int64", "ALS source hit indicator", "0"),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)
SOURCE_RANK_FIELDS = ("popular_rank", "item_cf_rank", "user_cf_rank", "als_rank")
SOURCE_SCORE_FIELDS = ("popular_score", "item_cf_score", "user_cf_score", "als_score")
SOURCE_PRESENT_FIELDS = (
    "popular_present",
    "item_cf_present",
    "user_cf_present",
    "als_present",
)
SOURCE_NAMES = ("popular", "item_cf", "user_cf", "als")
FORBIDDEN_FEATURE_FIELDS = {"label", "target", "future_positive", "is_positive"}


def validate_feature_frame(columns: list[str] | tuple[str, ...]) -> None:
    """Ensure a model matrix contains exactly the schema features in order."""
    unexpected = set(columns) - set(FEATURE_NAMES)
    missing = set(FEATURE_NAMES) - set(columns)
    if unexpected or missing:
        raise ValueError(
            f"Feature schema mismatch; unexpected={sorted(unexpected)}, "
            f"missing={sorted(missing)}"
        )
    if tuple(columns) != FEATURE_NAMES:
        raise ValueError("Feature columns are not in the canonical schema order")
    forbidden = set(columns) & FORBIDDEN_FEATURE_FIELDS
    if forbidden:
        raise ValueError(f"Label fields must not be features: {sorted(forbidden)}")
