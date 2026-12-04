"""Cleaning, feature derivation and data-quality checks for MovieLens 1M."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.data.loader import RawData
from src.utils.config import Config

YEAR_PATTERN = r"\((\d{4})\)\s*$"
ZIP5_PATTERN = r"^\d{5}$"


class DataQualityError(RuntimeError):
    """Raised when a critical data-quality check fails."""


@dataclass(frozen=True)
class CleanedData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame


def clean_ratings(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["user_id"] = out["user_id"].astype("int32")
    out["movie_id"] = out["movie_id"].astype("int32")
    out["rating"] = out["rating"].astype("int8")
    out["timestamp"] = out["timestamp"].astype("int64")
    out["rated_at"] = pd.to_datetime(out["timestamp"], unit="s")
    return out


def clean_movies(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["movie_id"] = out["movie_id"].astype("int32")
    out["title"] = out["title"].astype(str).str.strip()
    out["genres"] = out["genres"].astype(str).str.strip()
    out["genres_list"] = out["genres"].map(
        lambda value: sorted({g for g in value.split("|") if g})
    )
    out["year"] = out["title"].str.extract(YEAR_PATTERN)[0].astype("Int16")
    out["title_clean"] = (
        out["title"].str.replace(YEAR_PATTERN, "", regex=True).str.strip()
    )
    return out


def clean_users(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    out = df.copy()
    out["user_id"] = out["user_id"].astype("int32")
    out["gender"] = out["gender"].astype(str).str.strip()
    out["age"] = out["age"].astype("int8")
    out["occupation"] = out["occupation"].astype("int8")
    out["zip"] = out["zip"].astype(str).str.strip()
    out["age_label"] = out["age"].map(config["data"]["age_map"]).fillna("Unknown")
    out["occupation_label"] = (
        out["occupation"].map(config["data"]["occupation_map"]).fillna("Unknown")
    )
    out["zip_valid_5digit"] = out["zip"].str.fullmatch(ZIP5_PATTERN).fillna(False)
    out["zip5"] = out["zip"].str.extract(r"^(\d{5})", expand=False)
    out["zip_prefix3"] = out["zip5"].str[:3]
    return out


def _check(name: str, status: str, severity: str, details: str) -> dict[str, Any]:
    return {"name": name, "status": status, "severity": severity, "details": details}


def run_quality_checks(
    raw: RawData, cleaned: CleanedData, config: Config
) -> list[dict[str, Any]]:
    ratings = cleaned.ratings
    movies = cleaned.movies
    users = cleaned.users
    data_cfg = config["data"]
    expected = data_cfg["expected_rows"]

    checks: list[dict[str, Any]] = []

    malformed = {
        table: raw.meta[table]["malformed_count"]
        for table in ("ratings", "movies", "users")
    }
    checks.append(
        _check(
            "dat_line_format",
            "pass" if sum(malformed.values()) == 0 else "fail",
            "error",
            f"malformed lines: {malformed}",
        )
    )

    row_counts = {"ratings": len(ratings), "movies": len(movies), "users": len(users)}
    checks.append(
        _check(
            "expected_row_counts",
            "pass" if row_counts == dict(expected) else "fail",
            "error",
            f"actual={row_counts}, expected={dict(expected)}",
        )
    )

    nulls = {
        "ratings": int(ratings.isna().sum().sum()),
        "movies": int(movies[["movie_id", "title", "genres"]].isna().sum().sum()),
        "users": int(
            users[["user_id", "gender", "age", "occupation", "zip"]].isna().sum().sum()
        ),
    }
    checks.append(
        _check(
            "missing_values",
            "pass" if sum(nulls.values()) == 0 else "fail",
            "error",
            f"null cells: {nulls}",
        )
    )

    dup_ratings = int(ratings.duplicated(["user_id", "movie_id"]).sum())
    checks.append(
        _check(
            "duplicate_user_movie_pairs",
            "pass" if dup_ratings == 0 else "fail",
            "error",
            f"duplicated (user_id, movie_id) pairs: {dup_ratings}",
        )
    )

    dup_entities = {
        "movies": int(movies["movie_id"].duplicated().sum()),
        "users": int(users["user_id"].duplicated().sum()),
    }
    checks.append(
        _check(
            "duplicate_entity_ids",
            "pass" if sum(dup_entities.values()) == 0 else "fail",
            "error",
            f"duplicated ids: {dup_entities}",
        )
    )

    unknown_users = len(set(ratings["user_id"]) - set(users["user_id"]))
    unknown_movies = len(set(ratings["movie_id"]) - set(movies["movie_id"]))
    checks.append(
        _check(
            "referential_integrity",
            "pass" if unknown_users == 0 and unknown_movies == 0 else "fail",
            "error",
            f"rating user ids not in users.dat: {unknown_users}; "
            f"rating movie ids not in movies.dat: {unknown_movies}",
        )
    )

    rating_min = int(ratings["rating"].min())
    rating_max = int(ratings["rating"].max())
    in_range = (
        rating_min >= data_cfg["rating_min"] and rating_max <= data_cfg["rating_max"]
    )
    checks.append(
        _check(
            "rating_range",
            "pass" if in_range else "fail",
            "error",
            f"observed [{rating_min}, {rating_max}], expected "
            f"[{data_cfg['rating_min']}, {data_cfg['rating_max']}]",
        )
    )

    ts_min = ratings["rated_at"].min()
    ts_max = ratings["rated_at"].max()
    ts_valid = bool(ratings["rated_at"].notna().all()) and ts_min < ts_max
    checks.append(
        _check(
            "timestamp_validity",
            "pass" if ts_valid else "fail",
            "error",
            f"range: {ts_min} -> {ts_max}",
        )
    )

    activity = ratings.groupby("user_id").size()
    min_activity = int(activity.min())
    threshold = int(data_cfg["min_user_interactions"])
    checks.append(
        _check(
            "user_activity_floor",
            "pass" if min_activity >= threshold else "warn",
            "warning",
            f"min interactions per user={min_activity}, configured floor={threshold}",
        )
    )

    users_without_ratings = len(set(users["user_id"]) - set(ratings["user_id"]))
    checks.append(
        _check(
            "users_with_ratings",
            "pass" if users_without_ratings == 0 else "warn",
            "warning",
            f"users with no ratings: {users_without_ratings}",
        )
    )

    observed_genres = {g for genres in movies["genres_list"] for g in genres}
    unknown_genres = sorted(observed_genres - set(data_cfg["expected_genres"]))
    checks.append(
        _check(
            "genre_vocabulary",
            "pass" if not unknown_genres else "fail",
            "error",
            f"genres observed={len(observed_genres)}, unexpected={unknown_genres}",
        )
    )

    missing_year = int(movies["year"].isna().sum())
    checks.append(
        _check(
            "release_year_parsed",
            "pass" if missing_year == 0 else "warn",
            "warning",
            f"movies without a parsed year: {missing_year}",
        )
    )

    bad_gender = sorted(set(users["gender"]) - {"M", "F"})
    checks.append(
        _check(
            "gender_values",
            "pass" if not bad_gender else "fail",
            "error",
            f"unexpected gender values: {bad_gender}",
        )
    )

    bad_age = sorted(set(users["age"]) - set(data_cfg["age_map"]))
    checks.append(
        _check(
            "age_codes",
            "pass" if not bad_age else "fail",
            "error",
            f"unexpected age codes: {bad_age}",
        )
    )

    bad_occupation = sorted(set(users["occupation"]) - set(data_cfg["occupation_map"]))
    checks.append(
        _check(
            "occupation_codes",
            "pass" if not bad_occupation else "fail",
            "error",
            f"unexpected occupation codes: {bad_occupation}",
        )
    )

    invalid_zip = int((~users["zip_valid_5digit"]).sum())
    checks.append(
        _check(
            "zip_format",
            "pass" if invalid_zip == 0 else "warn",
            "warning",
            f"non-5-digit zip codes retained (not dropped): {invalid_zip}",
        )
    )

    rated_movies = set(ratings["movie_id"])
    unrated_movies = len(set(movies["movie_id"]) - rated_movies)
    checks.append(
        _check(
            "unrated_catalog_movies",
            "info" if unrated_movies else "pass",
            "info",
            f"catalog movies with zero ratings: {unrated_movies}",
        )
    )

    positive_share = float(
        (ratings["rating"] >= data_cfg["positive_rating_threshold"]).mean()
    )
    checks.append(
        _check(
            "positive_label_rule",
            "info",
            "info",
            f"positive feedback = rating >= {data_cfg['positive_rating_threshold']}; "
            f"share={positive_share:.4f} ({int((ratings['rating'] >= data_cfg['positive_rating_threshold']).sum())}"
            f"/{len(ratings)})",
        )
    )

    return checks


def assert_no_failures(checks: list[dict[str, Any]]) -> None:
    failures = [c for c in checks if c["status"] == "fail"]
    if failures:
        names = ", ".join(c["name"] for c in failures)
        raise DataQualityError(f"Critical data-quality checks failed: {names}")


def clean_and_validate(
    raw: RawData, config: Config
) -> tuple[CleanedData, list[dict[str, Any]]]:
    cleaned = CleanedData(
        ratings=clean_ratings(raw.ratings),
        movies=clean_movies(raw.movies),
        users=clean_users(raw.users, config),
    )
    checks = run_quality_checks(raw, cleaned, config)
    assert_no_failures(checks)
    return cleaned, checks
