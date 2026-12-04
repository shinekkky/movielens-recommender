"""Figure generation smoke tests."""

from __future__ import annotations

from src.data.plots import generate_figures

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
EXPECTED = {
    "fig01_rating_distribution.png",
    "fig02_monthly_activity.png",
    "fig03_user_activity.png",
    "fig04_movie_popularity.png",
    "fig05_genre_distribution.png",
    "fig06_genre_mean_rating.png",
    "fig07_user_demographics.png",
}


def test_generate_all_figures(cleaned, stats_and_tables, tmp_path):
    stats, tables = stats_and_tables
    paths = generate_figures(cleaned, stats, tables, tmp_path)
    assert {p.name for p in paths} == EXPECTED
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 10_000, f"{path.name} is suspiciously small"
        assert path.read_bytes()[:8] == PNG_MAGIC
