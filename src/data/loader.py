"""Raw MovieLens ``.dat`` loading with strict line-format validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.config import Config

RATING_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]
MOVIE_COLUMNS = ["movie_id", "title", "genres"]
USER_COLUMNS = ["user_id", "gender", "age", "occupation", "zip"]


class DataFormatError(ValueError):
    """Raised when a .dat file has malformed lines or unparsable content."""


class DataIntegrityError(ValueError):
    """Raised when row counts or required columns do not match expectations."""


@dataclass(frozen=True)
class RawData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    users: pd.DataFrame
    meta: dict[str, dict[str, Any]]


def inspect_dat_file(
    path: str | Path, separator: str, expected_fields: int
) -> dict[str, Any]:
    """Scan every line and report field-count violations.

    The MovieLens files use a multi-character separator, which pandas' C parser
    does not support; this explicit scan guarantees no row is silently dropped
    or shifted before parsing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    n_lines = 0
    malformed_lines: list[int] = []
    with open(path, encoding="latin-1") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.rstrip("\r\n")
            if not stripped:
                malformed_lines.append(line_no)
                continue
            n_lines += 1
            if len(stripped.split(separator)) != expected_fields:
                malformed_lines.append(line_no)
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "line_count": n_lines,
        "malformed_count": len(malformed_lines),
        "malformed_line_numbers": malformed_lines[:10],
    }


def _read_dat(
    path: str | Path,
    separator: str,
    encoding: str,
    columns: list[str],
    dtypes: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta = inspect_dat_file(path, separator=separator, expected_fields=len(columns))
    if meta["malformed_count"]:
        raise DataFormatError(
            f"{path}: {meta['malformed_count']} malformed line(s); "
            f"first line numbers={meta['malformed_line_numbers']}"
        )
    df = pd.read_csv(
        path,
        sep=separator,
        engine="python",
        header=None,
        names=columns,
        dtype=dtypes,
        encoding=encoding,
    )
    if len(df) != meta["line_count"]:
        raise DataFormatError(
            f"{path}: parsed {len(df)} rows but file has {meta['line_count']} lines"
        )
    if list(df.columns) != columns:
        raise DataIntegrityError(f"{path}: unexpected columns {list(df.columns)}")
    meta["parsed_rows"] = len(df)
    return df, meta


def load_ratings(config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    return _read_dat(
        config.path("raw_ratings"),
        separator=config["data"]["separator"],
        encoding=config["data"]["encoding"],
        columns=RATING_COLUMNS,
        dtypes={
            "user_id": "int32",
            "movie_id": "int32",
            "rating": "int8",
            "timestamp": "int64",
        },
    )


def load_movies(config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    return _read_dat(
        config.path("raw_movies"),
        separator=config["data"]["separator"],
        encoding=config["data"]["encoding"],
        columns=MOVIE_COLUMNS,
        dtypes={"movie_id": "int32", "title": "str", "genres": "str"},
    )


def load_users(config: Config) -> tuple[pd.DataFrame, dict[str, Any]]:
    return _read_dat(
        config.path("raw_users"),
        separator=config["data"]["separator"],
        encoding=config["data"]["encoding"],
        columns=USER_COLUMNS,
        dtypes={
            "user_id": "int32",
            "gender": "str",
            "age": "int8",
            "occupation": "int8",
            "zip": "str",
        },
    )


def load_raw_data(config: Config) -> RawData:
    """Load all three tables and enforce the configured expected row counts."""
    ratings, ratings_meta = load_ratings(config)
    movies, movies_meta = load_movies(config)
    users, users_meta = load_users(config)

    expected = config["data"]["expected_rows"]
    actual = {"ratings": len(ratings), "movies": len(movies), "users": len(users)}
    mismatched = {
        k: (actual[k], expected[k]) for k in actual if actual[k] != expected[k]
    }
    if mismatched:
        raise DataIntegrityError(f"Row count mismatch (actual, expected): {mismatched}")

    if (
        ratings.isna().any().any()
        or movies.isna().any().any()
        or users.isna().any().any()
    ):
        raise DataIntegrityError("Raw tables contain missing values after parsing")

    return RawData(
        ratings=ratings,
        movies=movies,
        users=users,
        meta={"ratings": ratings_meta, "movies": movies_meta, "users": users_meta},
    )
