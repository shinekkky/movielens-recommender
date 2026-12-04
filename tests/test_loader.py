"""Raw loader and line-format validation tests."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.loader import (
    MOVIE_COLUMNS,
    RATING_COLUMNS,
    USER_COLUMNS,
    DataIntegrityError,
    inspect_dat_file,
    load_raw_data,
)
from src.utils.config import load_config


def test_expected_row_counts(raw_data, config):
    expected = config["data"]["expected_rows"]
    assert len(raw_data.ratings) == expected["ratings"]
    assert len(raw_data.movies) == expected["movies"]
    assert len(raw_data.users) == expected["users"]


def test_expected_columns(raw_data):
    assert list(raw_data.ratings.columns) == RATING_COLUMNS
    assert list(raw_data.movies.columns) == MOVIE_COLUMNS
    assert list(raw_data.users.columns) == USER_COLUMNS


def test_dtypes(raw_data):
    assert raw_data.ratings["user_id"].dtype == np.int32
    assert raw_data.ratings["movie_id"].dtype == np.int32
    assert raw_data.ratings["rating"].dtype == np.int8
    assert raw_data.ratings["timestamp"].dtype == np.int64


def test_latin1_titles_are_decoded(raw_data):
    titles = raw_data.movies["title"].astype(str)
    assert any(ord(ch) > 127 for ch in "".join(titles))
    assert titles.str.contains("Misérables, Les", regex=False).any()


def test_file_meta_has_no_malformed_lines(raw_data):
    for table in ("ratings", "movies", "users"):
        meta = raw_data.meta[table]
        assert meta["malformed_count"] == 0
        assert meta["parsed_rows"] == meta["line_count"]


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_dat_file(tmp_path / "missing.dat", separator="::", expected_fields=4)


def test_malformed_line_detection(tmp_path):
    path = tmp_path / "bad.dat"
    path.write_text("1::2::3::4\n5::6\n", encoding="latin-1")
    meta = inspect_dat_file(path, separator="::", expected_fields=4)
    assert meta["line_count"] == 2
    assert meta["malformed_count"] == 1
    assert meta["malformed_line_numbers"] == [2]


def test_row_count_guard():
    bad_config = load_config()
    bad_config["data"]["expected_rows"]["ratings"] = 1
    with pytest.raises(DataIntegrityError):
        load_raw_data(bad_config)
