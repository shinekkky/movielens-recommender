"""Descriptive statistics consistency tests."""

from __future__ import annotations

from src.utils.io import load_json, save_json


def test_overview_matches_cleaned_data(cleaned, stats_and_tables):
    stats, _ = stats_and_tables
    overview = stats["overview"]
    n_ratings = len(cleaned.ratings)
    n_users = cleaned.users["user_id"].nunique()
    n_movies = cleaned.movies["movie_id"].nunique()

    assert overview["n_ratings"] == n_ratings
    assert overview["n_users"] == n_users
    assert overview["n_movies"] == n_movies
    assert overview["n_rated_movies"] == cleaned.ratings["movie_id"].nunique()
    assert overview["n_unrated_movies"] == n_movies - overview["n_rated_movies"]
    assert abs(overview["matrix_density"] - n_ratings / (n_users * n_movies)) < 1e-6
    assert abs(overview["matrix_sparsity"] - (1 - overview["matrix_density"])) < 1e-6


def test_rating_distribution_sums(cleaned, stats_and_tables):
    stats, tables = stats_and_tables
    dist = tables["rating_distribution"]
    assert len(dist) == 5
    assert int(dist["count"].sum()) == len(cleaned.ratings)
    assert abs(float(dist["share"].sum()) - 1.0) < 1e-12
    assert stats["ratings"]["distribution"]["5"]["count"] == 226310
    assert stats["ratings"]["distribution"]["1"]["count"] == 56174


def test_positive_label_statistics(cleaned, stats_and_tables):
    stats, _ = stats_and_tables
    overview = stats["overview"]
    positive = cleaned.ratings["rating"] >= overview["positive_threshold"]
    assert overview["positive_count"] == int(positive.sum())
    assert abs(overview["positive_share"] - float(positive.mean())) < 1e-6


def test_user_activity_summary(cleaned, stats_and_tables):
    stats, tables = stats_and_tables
    per_user = cleaned.ratings.groupby("user_id").size()
    summary = stats["users"]["interactions"]
    assert summary["count"] == len(per_user)
    assert summary["min"] == per_user.min()
    assert summary["max"] == per_user.max()
    assert summary["p50"] == per_user.median()
    assert int(tables["user_activity_bins"]["count"].sum()) == len(per_user)
    assert abs(float(tables["user_activity_bins"]["share"].sum()) - 1.0) < 1e-12


def test_movie_popularity_summary(cleaned, stats_and_tables):
    stats, tables = stats_and_tables
    per_movie = cleaned.ratings.groupby("movie_id").size()
    summary = stats["movies"]["ratings_per_movie"]
    assert summary["count"] == per_movie.shape[0]
    assert summary["max"] == 3428
    assert summary["p50"] == per_movie.median()
    assert int(tables["movie_popularity_bins"]["count"].sum()) == per_movie.shape[0]


def test_genre_table(stats_and_tables, config):
    _, tables = stats_and_tables
    genre_stats = tables["genre_stats"]
    assert len(genre_stats) == 18
    assert set(genre_stats["genre"]) == set(config["data"]["expected_genres"])
    assert (genre_stats["n_ratings"] > 0).all()
    assert (
        genre_stats["n_ratings"].sum() > 1_000_209
    )  # multi-genre movies counted repeatedly
    assert genre_stats["rating_share"].sum() > 1.0
    top = genre_stats.iloc[0]
    assert top["genre"] in {"Comedy", "Drama"}


def test_monthly_activity(stats_and_tables):
    stats, tables = stats_and_tables
    monthly = tables["monthly_activity"]
    assert stats["time"]["n_months"] == 35
    assert monthly["month"].iloc[0] == "2000-04"
    assert monthly["month"].iloc[-1] == "2003-02"
    assert int(monthly["n_ratings"].sum()) == 1_000_209
    assert stats["time"]["peak_month"] == "2000-11"


def test_demographic_tables_sum_to_users(cleaned, stats_and_tables):
    _, tables = stats_and_tables
    n_users = len(cleaned.users)
    assert int(tables["gender_distribution"]["count"].sum()) == n_users
    assert int(tables["age_distribution"]["count"].sum()) == n_users
    assert int(tables["occupation_distribution"]["count"].sum()) == n_users
    assert len(tables["age_distribution"]) == 7


def test_movie_ranking_tables(stats_and_tables):
    _, tables = stats_and_tables
    popular = tables["top_popular_movies"]
    assert len(popular) == 20
    assert int(popular["n_ratings"].max()) == 3428
    assert popular["n_ratings"].is_monotonic_decreasing

    top_rated = tables["top_rated_movies"]
    assert len(top_rated) == 20
    assert (top_rated["n_ratings"] >= 100).all()
    assert top_rated["mean_rating"].is_monotonic_decreasing


def test_statistics_tables_have_no_unexpected_nan(stats_and_tables):
    _, tables = stats_and_tables
    for name, table in tables.items():
        if name == "top_rated_movies":
            continue
        assert not table.isna().any().any(), f"unexpected NaN in {name}"


def test_statistics_json_roundtrip(stats_and_tables, tmp_path):
    stats, _ = stats_and_tables
    path = save_json(stats, tmp_path / "stats.json")
    loaded = load_json(path)
    assert loaded["overview"]["n_ratings"] == stats["overview"]["n_ratings"]
    assert loaded["time"]["peak_month"] == "2000-11"
