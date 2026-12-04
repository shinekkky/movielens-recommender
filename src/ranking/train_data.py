"""Training dataset construction from global temporal windows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.ranking.candidates import (
    CandidateBuildResult,
    build_candidates,
    build_source_recommenders,
)
from src.ranking.config import RankingConfig
from src.ranking.dataset import GlobalWindow
from src.ranking.feature_builder import FeatureBuilder, feature_statistics
from src.ranking.features import FeatureContext
from src.ranking.sampling import SamplingResult, sample_training_candidates
from src.recall.data import RecallDataset
from src.utils.config import Config


@dataclass
class WindowTrainingData:
    window: GlobalWindow
    candidate_result: CandidateBuildResult
    sampling_result: SamplingResult
    features: pd.DataFrame
    labels: pd.Series
    feature_stats: dict[str, Any]


@dataclass
class TrainingDataset:
    features: pd.DataFrame
    labels: pd.Series
    groups: pd.Series
    metadata: pd.DataFrame
    window_stats: list[dict[str, Any]]
    candidate_stats: list[dict[str, Any]]
    sampling_stats: list[dict[str, Any]]
    feature_stats: dict[str, Any]
    windows_data: list[WindowTrainingData] = field(default_factory=list)

    @property
    def frame(self) -> pd.DataFrame:
        frame = self.features.copy()
        frame["label"] = self.labels.to_numpy()
        for column in ("candidate_id", "user_id", "window_id"):
            if column in self.metadata.columns:
                frame[column] = self.metadata[column].to_numpy()
        return frame


def build_window_training_data(
    window: GlobalWindow,
    base_config: Config,
    ranking_config: RankingConfig,
) -> WindowTrainingData:
    """Build candidates and features for one global window."""
    sources = build_source_recommenders(
        window.history_dataset,
        base_config,
        ranking_config,
    )
    candidates = build_candidates(
        dataset=window.history_dataset,
        source_recommenders=sources,
        user_ids=window.trainable_users,
        ranking_config=ranking_config,
        base_config=base_config,
        labels=window.label_positive,
        window_id=window.window_id,
    )
    sampling = sample_training_candidates(
        candidates.candidates,
        negative_ratio=ranking_config.negative_sampling_ratio,
        random_seed=ranking_config.random_seed,
    )
    context = FeatureContext.from_history(
        history=window.history,
        interaction_matrix=window.history_dataset.train_interaction_matrix,
        positive_matrix=window.history_dataset.train_positive_matrix,
        user_mapping=window.history_dataset.user_mapping,
        movie_mapping=window.history_dataset.movie_mapping,
        prediction_time=window.prediction_time,
        recent_window_days=ranking_config.recent_window_days,
        user_activity_edges=ranking_config.user_activity_edges,
        item_smoothing=ranking_config.item_smoothing,
        feature_version=ranking_config.feature_version,
    )
    builder = FeatureBuilder(context)
    features = builder.build(sampling.samples)
    labels = sampling.samples["label"].astype(int).reset_index(drop=True)
    feature_stats = builder.statistics(features, labels)
    return WindowTrainingData(
        window=window,
        candidate_result=candidates,
        sampling_result=sampling,
        features=features.reset_index(drop=True),
        labels=labels,
        feature_stats=feature_stats,
    )


def combine_window_training_data(
    window_data: list[WindowTrainingData],
) -> TrainingDataset:
    """Combine independent window samples into one ranker training dataset."""
    if not window_data:
        raise ValueError("No window training data to combine")
    features = pd.concat([item.features for item in window_data], ignore_index=True)
    labels = pd.concat([item.labels for item in window_data], ignore_index=True)
    metadata_parts: list[pd.DataFrame] = []
    for item in window_data:
        samples = item.sampling_result.samples.reset_index(drop=True)
        metadata_parts.append(
            samples.loc[:, ["candidate_id", "user_id", "window_id", "label"]].copy()
        )
    metadata = pd.concat(metadata_parts, ignore_index=True)
    groups = metadata["user_id"].astype(int).reset_index(drop=True)
    feature_stats = feature_statistics(
        features,
        labels,
        feature_version=window_data[0].feature_stats.get(
            "feature_version", "batch5-v1"
        ),
    )
    return TrainingDataset(
        features=features,
        labels=labels,
        groups=groups,
        metadata=metadata,
        window_stats=[item.window.stats for item in window_data],
        candidate_stats=[item.candidate_result.stats for item in window_data],
        sampling_stats=[item.sampling_result.stats for item in window_data],
        feature_stats=feature_stats,
        windows_data=window_data,
    )


def build_validation_data(
    *,
    dataset: RecallDataset,
    train_history: pd.DataFrame,
    user_ids: list[int] | tuple[int, ...],
    labels: dict[int, set[int]],
    base_config: Config,
    ranking_config: RankingConfig,
) -> tuple[CandidateBuildResult, pd.DataFrame, FeatureContext, dict[str, Any]]:
    """Build Validation candidates/features using only the full Train history."""
    sources = build_source_recommenders(dataset, base_config, ranking_config)
    candidates = build_candidates(
        dataset=dataset,
        source_recommenders=sources,
        user_ids=user_ids,
        ranking_config=ranking_config,
        base_config=base_config,
        labels=labels,
        window_id="validation",
    )
    prediction_time = int(train_history["timestamp"].max())
    context = FeatureContext.from_history(
        history=train_history,
        interaction_matrix=dataset.train_interaction_matrix,
        positive_matrix=dataset.train_positive_matrix,
        user_mapping=dataset.user_mapping,
        movie_mapping=dataset.movie_mapping,
        prediction_time=prediction_time,
        recent_window_days=ranking_config.recent_window_days,
        user_activity_edges=ranking_config.user_activity_edges,
        item_smoothing=ranking_config.item_smoothing,
        feature_version=ranking_config.feature_version,
    )
    builder = FeatureBuilder(context)
    features = builder.build(candidates.candidates)
    feature_stats = builder.statistics(features)
    return candidates, features, context, feature_stats
