"""S&P 500 closes, downloaded on first use and not stored in the repository."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = (
    "https://raw.githubusercontent.com/skfolio/skfolio/main/"
    "src/skfolio/datasets/data/sp500_index.csv.gz"
)


def load_returns(cache_dir: str | Path = "data") -> pd.Series:
    """Daily log returns of the S&P 500 price index, January 1990 to December 2022."""

    path = Path(cache_dir) / "sp500_index.csv.gz"

    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        part.replace(path)

    prices = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]

    # Fail loudly rather than backtest on a broken file.
    if (
        prices.isna().any()
        or (prices <= 0).any()
        or not prices.index.is_monotonic_increasing
    ):
        raise ValueError("unexpected content in the downloaded data")

    return np.log(prices).diff().dropna().rename("SP500")
