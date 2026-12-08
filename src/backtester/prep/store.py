"""Reading and writing the Parquet price files.

Backtests load data only through ``load_prices``, which reads from disk and never downloads.
If the file is missing, it fails loudly with the command to run instead of fetching anything.
"""

from pathlib import Path

import pandas as pd

from backtester.prep.download import LONG_COLUMNS


def save_prices(df: pd.DataFrame, path: Path) -> None:
    """Write long-format prices to Parquet, creating the folder if needed."""
    missing = [c for c in LONG_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"cannot save prices, missing columns {missing}")
    path.parent.mkdir(parents=True, exist_ok=True)
    df[LONG_COLUMNS].to_parquet(path, index=False)


def load_prices(path: Path) -> pd.DataFrame:
    """Load long-format prices from Parquet, sorted by symbol then date."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `uv run python scripts/download_data.py` and "
            "`uv run python scripts/clean_data.py` first; backtests never download data."
        )
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)
