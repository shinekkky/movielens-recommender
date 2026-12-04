"""Descriptive statistics for the cleaned MovieLens tables."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.cleaning import CleanedData
from src.utils.config import Config


def _quantile_summary(series: pd.Series) -> dict[str, float | int]:
    qs = series.quantile([0.25, 0.5, 0.75, 0.9, 0.99])
    return {
        "count": int(series.count()),
        "mean": round(float(series.mean()), 4),
        "std": round(float(series.std()), 4),
        "min": float(series.min()),
        "p25": float(qs.loc[0.25]),
        "p50": float(qs.loc[0.5]),
        "p75": float(qs.loc[0.75]),
        "p90": float(qs.loc[0.9]),
        "p99": float(qs.loc[0.99]),
        "max": float(series.max()),
    }


def _binned_table(
    series: pd.Series,
    bins: list[float],
    labels: list[str],
    bin_column: str,
) -> pd.DataFrame:
    binned = pd.cut(series, bins=bins, labels=labels, right=True, include_lowest=True)
    counts = binned.value_counts().reindex(labels, fill_value=0).astype(int)
    total = int(counts.sum())
    return pd.DataFrame(
        {
            bin_column: labels,
            "count": counts.to_numpy(),
            "share": (counts / total).to_numpy(),
        }
    )


def compute_statistics(
    data: CleanedData, config: Config
) -> tuple[dict, dict[str, pd.DataFrame]]:
    """Return a JSON-ready stats dict and a set of CSV-ready tables."""
    ratings = data.ratings
    movies = data.movies
    users = data.users
    threshold = int(config["data"]["positive_rating_threshold"])

    n_ratings = len(ratings)
    n_users = int(users["user_id"].nunique())
    n_movies = int(movies["movie_id"].nunique())
    n_rated_movies = int(ratings["movie_id"].nunique())
    density = n_ratings / (n_users * n_movies)

    per_user = ratings.groupby("user_id").size()
    per_movie = ratings.groupby("movie_id").size()
    movie_mean_rating = ratings.groupby("movie_id")["rating"].mean()

    ts_min = ratings["rated_at"].min()
    ts_max = ratings["rated_at"].max()
    positive_mask = ratings["rating"] >= threshold

    # ---- rating value distribution -------------------------------------
    value_counts = ratings["rating"].value_counts().sort_index()
    rating_distribution = pd.DataFrame(
        {
            "rating": value_counts.index.astype(int),
            "count": value_counts.to_numpy(),
            "share": (value_counts / n_ratings).to_numpy(),
        }
    )

    # ---- user activity --------------------------------------------------
    user_activity_bins = _binned_table(
        per_user,
        bins=[0, 20, 50, 100, 200, 500, 1000, np.inf],
        labels=["1-20", "21-50", "51-100", "101-200", "201-500", "501-1000", "1000+"],
        bin_column="interactions_bin",
    )

    # ---- movie popularity ----------------------------------------------
    movie_popularity_bins = _binned_table(
        per_movie,
        bins=[0, 10, 50, 100, 500, 1000, np.inf],
        labels=["1-10", "11-50", "51-100", "101-500", "501-1000", "1000+"],
        bin_column="ratings_bin",
    )

    # ---- genre statistics ----------------------------------------------
    catalog_by_genre = (
        movies[["movie_id", "genres_list"]]
        .explode("genres_list")
        .rename(columns={"genres_list": "genre"})
        .groupby("genre")["movie_id"]
        .nunique()
        .rename("n_movies_in_catalog")
    )
    exploded = (
        movies[["movie_id", "genres_list"]]
        .explode("genres_list")
        .rename(columns={"genres_list": "genre"})
        .merge(ratings[["movie_id", "rating"]], on="movie_id", how="inner")
    )
    genre_stats = (
        exploded.groupby("genre")
        .agg(
            n_ratings=("rating", "size"),
            mean_rating=("rating", "mean"),
            positive_ratio=("rating", lambda s: float((s >= threshold).mean())),
            n_movies_rated=("movie_id", "nunique"),
        )
        .join(catalog_by_genre)
        .reset_index()
    )
    genre_stats["rating_share"] = genre_stats["n_ratings"] / n_ratings
    genre_stats = genre_stats.sort_values(
        ["n_ratings", "genre"], ascending=[False, True]
    ).reset_index(drop=True)

    # ---- time distribution ---------------------------------------------
    monthly_activity = (
        ratings.groupby(ratings["rated_at"].dt.to_period("M"))
        .agg(
            n_ratings=("rating", "size"),
            mean_rating=("rating", "mean"),
            n_users=("user_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"rated_at": "period"})
    )
    monthly_activity["month"] = monthly_activity["period"].astype(str)
    monthly_activity = monthly_activity[
        ["month", "n_ratings", "mean_rating", "n_users"]
    ]
    peak = monthly_activity.loc[monthly_activity["n_ratings"].idxmax()]

    # ---- user demographics ---------------------------------------------
    gender_distribution = (
        users["gender"].value_counts().rename_axis("gender").reset_index(name="count")
    )
    gender_distribution["share"] = gender_distribution["count"] / n_users

    age_order = list(config["data"]["age_map"].values())
    age_distribution = (
        users.groupby("age_label")
        .size()
        .reindex(age_order, fill_value=0)
        .rename("count")
        .reset_index()
        .rename(columns={"index": "age_label"})
    )
    age_distribution["share"] = age_distribution["count"] / n_users

    occupation_distribution = (
        users["occupation_label"]
        .value_counts()
        .rename_axis("occupation_label")
        .reset_index(name="count")
    )
    occupation_distribution["share"] = occupation_distribution["count"] / n_users

    # ---- movie ranking tables ------------------------------------------
    movie_table = (
        per_movie.rename("n_ratings")
        .reset_index()
        .merge(
            movies[["movie_id", "title", "genres", "year"]], on="movie_id", how="left"
        )
    )
    top_popular_movies = (
        movie_table.sort_values(["n_ratings", "movie_id"], ascending=[False, True])
        .head(20)
        .reset_index(drop=True)
    )
    movie_quality = (
        ratings.groupby("movie_id")
        .agg(n_ratings=("rating", "size"), mean_rating=("rating", "mean"))
        .reset_index()
    )
    top_rated_movies = (
        movie_quality[movie_quality["n_ratings"] >= 100]
        .merge(
            movies[["movie_id", "title", "genres", "year"]], on="movie_id", how="left"
        )
        .sort_values(["mean_rating", "n_ratings"], ascending=[False, False])
        .head(20)
        .reset_index(drop=True)
    )

    # ---- assemble JSON summary -----------------------------------------
    stats: dict = {
        "overview": {
            "n_ratings": n_ratings,
            "n_users": n_users,
            "n_movies": n_movies,
            "n_rated_movies": n_rated_movies,
            "n_unrated_movies": n_movies - n_rated_movies,
            "matrix_density": round(density, 6),
            "matrix_sparsity": round(1 - density, 6),
            "rating_mean": round(float(ratings["rating"].mean()), 4),
            "rating_std": round(float(ratings["rating"].std()), 4),
            "timestamp_min": str(ts_min),
            "timestamp_max": str(ts_max),
            "span_days": int((ts_max - ts_min).days),
            "positive_threshold": threshold,
            "positive_count": int(positive_mask.sum()),
            "positive_share": round(float(positive_mask.mean()), 6),
        },
        "ratings": {
            "distribution": {
                str(int(row.rating)): {
                    "count": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in rating_distribution.itertuples(index=False)
            },
        },
        "users": {
            "interactions": _quantile_summary(per_user),
            "activity_bins": {
                row.interactions_bin: {
                    "users": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in user_activity_bins.itertuples(index=False)
            },
        },
        "movies": {
            "ratings_per_movie": _quantile_summary(per_movie),
            "mean_rating_per_movie": _quantile_summary(movie_mean_rating),
            "popularity_bins": {
                row.ratings_bin: {
                    "movies": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in movie_popularity_bins.itertuples(index=False)
            },
        },
        "genres": {
            "n_genres": len(genre_stats),
            "top_by_ratings": [
                {
                    "genre": row.genre,
                    "n_ratings": int(row.n_ratings),
                    "n_movies_in_catalog": int(row.n_movies_in_catalog),
                    "mean_rating": round(float(row.mean_rating), 4),
                    "positive_ratio": round(float(row.positive_ratio), 4),
                }
                for row in genre_stats.head(5).itertuples(index=False)
            ],
            "highest_mean_rating": [
                {
                    "genre": row.genre,
                    "mean_rating": round(float(row.mean_rating), 4),
                    "n_ratings": int(row.n_ratings),
                }
                for row in genre_stats.sort_values("mean_rating", ascending=False)
                .head(5)
                .itertuples(index=False)
            ],
        },
        "demographics": {
            "gender": {
                row.gender: {
                    "count": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in gender_distribution.itertuples(index=False)
            },
            "age": [
                {
                    "age_label": row.age_label,
                    "count": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in age_distribution.itertuples(index=False)
            ],
            "top_occupations": [
                {
                    "occupation": row.occupation_label,
                    "count": int(row.count),
                    "share": round(float(row.share), 6),
                }
                for row in occupation_distribution.head(5).itertuples(index=False)
            ],
        },
        "time": {
            "n_months": len(monthly_activity),
            "first_month": str(monthly_activity["month"].iloc[0]),
            "last_month": str(monthly_activity["month"].iloc[-1]),
            "peak_month": str(peak["month"]),
            "peak_month_ratings": int(peak["n_ratings"]),
        },
    }

    tables = {
        "rating_distribution": rating_distribution,
        "user_activity_bins": user_activity_bins,
        "movie_popularity_bins": movie_popularity_bins,
        "genre_stats": genre_stats,
        "monthly_activity": monthly_activity,
        "gender_distribution": gender_distribution,
        "age_distribution": age_distribution,
        "occupation_distribution": occupation_distribution,
        "top_popular_movies": top_popular_movies,
        "top_rated_movies": top_rated_movies,
    }
    return stats, tables
