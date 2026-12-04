"""Download and safely extract MovieLens 1M into data/raw/ml-1m."""

from __future__ import annotations

import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "ml-1m.zip"
DATA_DIR = RAW_DIR / "ml-1m"
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
EXPECTED = {"ratings.dat": 24_594_131, "movies.dat": 171_308, "users.dat": 134_368}


def _safe_members(zf: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    for info in zf.infolist():
        normalized = info.filename.replace("\\", "/")
        if normalized.startswith("/") or ".." in normalized.split("/"):
            raise ValueError(f"Unsafe zip entry: {info.filename}")
        members.append(info)
    return members


def download(force: bool = False) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if ZIP_PATH.exists() and not force:
        print(f"archive already exists: {ZIP_PATH} ({ZIP_PATH.stat().st_size:,} bytes)")
    else:
        ctx = ssl.create_default_context(cafile=certifi.where())
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        print(f"downloading {URL} ...")
        with urllib.request.urlopen(request, timeout=120, context=ctx) as response:
            data = response.read()
        ZIP_PATH.write_bytes(data)
        print(f"saved {len(data):,} bytes -> {ZIP_PATH}")

    with zipfile.ZipFile(ZIP_PATH) as zf:
        members = _safe_members(zf)
        names = {Path(info.filename).name for info in members}
        missing = set(EXPECTED) - names
        if missing:
            raise ValueError(f"archive is missing expected files: {sorted(missing)}")
        zf.extractall(RAW_DIR)

    actual = {name: (DATA_DIR / name).stat().st_size for name in EXPECTED}
    mismatched = {
        k: (actual[k], EXPECTED[k]) for k in EXPECTED if actual[k] != EXPECTED[k]
    }
    if mismatched:
        raise ValueError(
            f"extracted file size mismatch (actual, expected): {mismatched}"
        )
    print(f"extracted to {DATA_DIR}")
    for name, size in actual.items():
        print(f"  {name:12s} {size:>12,} bytes")
    return DATA_DIR


if __name__ == "__main__":
    try:
        download(force="--force" in sys.argv)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"download failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
