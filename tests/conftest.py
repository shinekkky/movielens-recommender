"""Shared fixtures. Real MovieLens data is loaded once per test session."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Implicit ALS requires single-threaded BLAS for reproducibility; setting this
# before the first import also silences implicit's thread-oversubscription warning.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from src.data.cleaning import clean_and_validate
from src.data.loader import load_raw_data
from src.data.matrices import IdMapping, build_matrix_bundle
from src.data.split import (
    SplitPolicy,
    build_positive_splits,
    build_user_history,
    split_ratings,
)
from src.data.split_report import (
    build_coverage_summary,
    build_item_coverage_table,
    build_split_summary_table,
    build_user_split_stats,
)
from src.data.split_validator import run_leakage_checks
from src.data.stats import compute_statistics
from src.recall.data import RecallDataset, dataset_from_frames
from src.recall.service import RecallService
from src.utils.config import load_config


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def raw_data(config):
    return load_raw_data(config)


@pytest.fixture(scope="session")
def cleaned_and_checks(raw_data, config):
    return clean_and_validate(raw_data, config)


@pytest.fixture(scope="session")
def cleaned(cleaned_and_checks):
    return cleaned_and_checks[0]


@pytest.fixture(scope="session")
def checks(cleaned_and_checks):
    return cleaned_and_checks[1]


@pytest.fixture(scope="session")
def stats_and_tables(cleaned, config):
    return compute_statistics(cleaned, config)


@pytest.fixture(scope="session")
def split_policy(config):
    split_cfg = config["split"]
    return SplitPolicy(
        train_ratio=float(split_cfg["train_ratio"]),
        validation_ratio=float(split_cfg["val_ratio"]),
        test_ratio=float(split_cfg["test_ratio"]),
        min_user_interactions=int(split_cfg["min_user_interactions"]),
        positive_rating_threshold=int(split_cfg["positive_rating_threshold"]),
        expected_total=int(config["data"]["expected_rows"]["ratings"]),
    )


@pytest.fixture(scope="session")
def split_result(cleaned, split_policy):
    return split_ratings(cleaned.ratings, split_policy)


@pytest.fixture(scope="session")
def positive_splits(split_result):
    return build_positive_splits(split_result)


@pytest.fixture(scope="session")
def user_history(split_result):
    return build_user_history(
        split_result.train,
        split_result.policy.positive_rating_threshold,
    )


@pytest.fixture(scope="session")
def matrix_bundle(cleaned, split_result, positive_splits):
    return build_matrix_bundle(
        all_ratings=cleaned.ratings,
        train=split_result.train,
        train_positive=positive_splits.train,
    )


@pytest.fixture(scope="session")
def leakage_report(cleaned, split_result, positive_splits, matrix_bundle):
    return run_leakage_checks(
        original=cleaned.ratings,
        train=split_result.train,
        validation=split_result.validation,
        test=split_result.test,
        train_positive=positive_splits.train,
        validation_positive=positive_splits.validation,
        test_positive=positive_splits.test,
        train_matrix=matrix_bundle.train_interaction_matrix,
        train_positive_matrix=matrix_bundle.train_positive_matrix,
        user_mapping=matrix_bundle.user_mapping.to_dict(),
        movie_mapping=matrix_bundle.movie_mapping.to_dict(),
        threshold=split_result.policy.positive_rating_threshold,
    )


@pytest.fixture(scope="session")
def split_tables(cleaned, split_result, config):
    threshold = split_result.policy.positive_rating_threshold
    summary = build_split_summary_table(split_result, threshold)
    users = build_user_split_stats(split_result, threshold)
    items = build_item_coverage_table(split_result, cleaned.movies)
    coverage = build_coverage_summary(split_result, items)
    return {
        "summary": summary,
        "users": users,
        "items": items,
        "coverage": coverage,
    }


@pytest.fixture(scope="session")
def recall_dataset(config):
    return RecallDataset.load(config)


@pytest.fixture(scope="session")
def recall_service(recall_dataset, config):
    return RecallService(recall_dataset, config)


@pytest.fixture(scope="session")
def popular_recommender(recall_service):
    return recall_service.get_recommender("popular")


@pytest.fixture(scope="session")
def item_cf_recommender(recall_service):
    return recall_service.get_recommender("item_cf")


@pytest.fixture(scope="session")
def user_cf_recommender(recall_service):
    return recall_service.get_recommender("user_cf")


@pytest.fixture
def small_recall_dataset() -> RecallDataset:
    """Four-user hand-checkable Train matrix with one zero-support item."""
    user_ids = (1, 2, 3, 4)
    movie_ids = (10, 20, 30, 40)
    interaction_rows = [0, 0, 0, 1, 1, 2, 2]
    interaction_cols = [0, 1, 3, 0, 2, 1, 2]
    positive_rows = [0, 0, 1, 1, 2, 2]
    positive_cols = [0, 1, 0, 2, 1, 2]
    shape = (4, 4)
    interaction = csr_matrix(
        (
            np.ones(len(interaction_rows), dtype=np.float32),
            (interaction_rows, interaction_cols),
        ),
        shape=shape,
    )
    positive = csr_matrix(
        (np.ones(len(positive_rows), dtype=np.float32), (positive_rows, positive_cols)),
        shape=shape,
    )
    history = pd.DataFrame(
        {
            "user_id": [1, 1, 1, 2, 2, 3, 3],
            "movie_id": [10, 20, 40, 10, 30, 20, 30],
            "rating": [5, 4, 2, 5, 4, 4, 5],
            "timestamp": [1, 2, 3, 1, 2, 1, 2],
            "is_positive": [True, True, False, True, True, True, True],
            "split": ["train"] * 7,
        }
    )
    movies = pd.DataFrame(
        {
            "movie_id": list(movie_ids),
            "title": ["Ten", "Twenty", "Thirty", "Forty"],
        }
    )
    return dataset_from_frames(
        user_mapping=IdMapping("user", "test", user_ids),
        movie_mapping=IdMapping("movie", "test", movie_ids),
        interaction=interaction,
        positive=positive,
        user_history=history,
        movies=movies,
    )
