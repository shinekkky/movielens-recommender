"""Runtime environment snapshot used in reports and experiment metadata."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

PACKAGES = [
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "implicit",
    "lightgbm",
    "SQLAlchemy",
    "streamlit",
    "matplotlib",
    "seaborn",
    "PyYAML",
    "pyarrow",
    "pytest",
    "joblib",
    "tqdm",
]


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "missing"


def collect_environment() -> dict[str, object]:
    return {
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": {pkg: _version(pkg) for pkg in PACKAGES},
    }
