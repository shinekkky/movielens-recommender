"""Cleaning and data-quality check tests."""

from __future__ import annotations

import pandas as pd


def _check_by_name(checks, name):
    return next(c for c in checks if c["name"] == name)


def test_no_critical_failures(checks):
    assert [c["name"] for c in checks if c["status"] == "fail"] == []


def test_quality_summary(checks):
    statuses = [c["status"] for c in checks]
    assert statuses.count("warn") == 1
    assert statuses.count("info") == 2


def test_zip_warning_is_explicit(checks):
    check = _check_by_name(checks, "zip_format")
    assert check["status"] == "warn"
    assert "81" in check["details"]


def test_unrated_movies_are_reported(checks):
    check = _check_by_name(checks, "unrated_catalog_movies")
    assert check["status"] == "info"
    assert "177" in check["details"]


def test_cleaning_preserves_all_rows(cleaned, raw_data):
    assert len(cleaned.ratings) == len(raw_data.ratings)
    assert len(cleaned.movies) == len(raw_data.movies)
    assert len(cleaned.users) == len(raw_data.users)


def test_rating_types_and_time(cleaned):
    assert cleaned.ratings["rating"].dtype.name == "int8"
    assert pd.api.types.is_datetime64_any_dtype(cleaned.ratings["rated_at"])
    assert cleaned.ratings["rated_at"].notna().all()
    expected = pd.to_datetime(cleaned.ratings["timestamp"], unit="s")
    assert (cleaned.ratings["rated_at"] == expected).all()


def test_no_duplicates_or_missing(cleaned):
    assert not cleaned.ratings.duplicated(["user_id", "movie_id"]).any()
    assert not cleaned.movies["movie_id"].duplicated().any()
    assert not cleaned.users["user_id"].duplicated().any()
    assert cleaned.ratings.notna().all().all()
    assert cleaned.movies.notna().all().all()
    assert cleaned.users.notna().all().all()


def test_rating_range(cleaned):
    assert cleaned.ratings["rating"].min() == 1
    assert cleaned.ratings["rating"].max() == 5


def test_genres_parsed_to_sorted_lists(cleaned, config):
    expected = set(config["data"]["expected_genres"])
    for genres in cleaned.movies["genres_list"]:
        assert isinstance(genres, list)
        assert genres == sorted(set(genres))
        assert set(genres) <= expected
    assert all(len(genres) >= 1 for genres in cleaned.movies["genres_list"])


def test_all_movie_years_extracted(cleaned):
    assert cleaned.movies["year"].notna().all()
    assert cleaned.movies["year"].min() == 1919
    assert cleaned.movies["year"].max() == 2000


def test_title_clean_removes_year(cleaned):
    assert (
        not cleaned.movies["title_clean"]
        .str.contains(r"\(\d{4}\)\s*$", regex=True)
        .any()
    )
    row = cleaned.movies.loc[cleaned.movies["title"] == "Toy Story (1995)"].iloc[0]
    assert row["title_clean"] == "Toy Story"
    assert int(row["year"]) == 1995


def test_user_labels_mapped(cleaned, config):
    age_labels = set(cleaned.users["age_label"])
    occupation_labels = set(cleaned.users["occupation_label"])
    assert "Unknown" not in age_labels
    assert "Unknown" not in occupation_labels
    assert age_labels == set(config["data"]["age_map"].values())
    assert occupation_labels == set(config["data"]["occupation_map"].values())
    assert set(cleaned.users["gender"]) == {"M", "F"}


def test_zip_derivation(cleaned):
    row = cleaned.users.loc[cleaned.users["zip"] == "98107-2117"].iloc[0]
    assert row["zip5"] == "98107"
    assert row["zip_prefix3"] == "981"
    assert not bool(row["zip_valid_5digit"])

    row = cleaned.users.loc[cleaned.users["zip"] == "5849574"].iloc[0]
    assert row["zip5"] == "58495"
    assert not bool(row["zip_valid_5digit"])

    normal = cleaned.users.loc[cleaned.users["zip"] == "48067"].iloc[0]
    assert normal["zip5"] == "48067"
    assert bool(normal["zip_valid_5digit"])


def test_referential_integrity(cleaned):
    assert set(cleaned.ratings["user_id"]) <= set(cleaned.users["user_id"])
    assert set(cleaned.ratings["movie_id"]) <= set(cleaned.movies["movie_id"])


def test_user_activity_floor(cleaned, config):
    per_user = cleaned.ratings.groupby("user_id").size()
    assert per_user.min() >= config["data"]["min_user_interactions"]
    assert len(per_user) == len(cleaned.users)
