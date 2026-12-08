"""Smoke test: confirms the environment and core dependencies are installed correctly."""

import sys


def test_python_version() -> None:
    """The project is pinned to Python 3.12."""
    assert sys.version_info[:2] == (3, 12)


def test_package_importable() -> None:
    """The backtester package installs from the src layout and imports."""
    import backtester

    assert backtester.__version__ == "0.1.0"


def test_core_dependencies_import() -> None:
    """Every runtime dependency imports, including pyarrow for Parquet I/O."""
    import matplotlib
    import numpy
    import pandas
    import pyarrow
    import yfinance

    for module in (matplotlib, numpy, pandas, pyarrow, yfinance):
        assert module.__version__
