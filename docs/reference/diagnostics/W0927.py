# The whole file, holdout included, read with pandas and backtested.
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import weir
from weir import Orders, Price, ema, notional, strategy


def trend(fast, slow):
    @strategy(size=notional(10_000), capital=10_000)
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=ema(close, fast) > ema(close, slow), exit=ema(close, fast) < ema(close, slow))
    return rules


rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
bars = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * 0.995, "close": close},
                    index=pd.date_range("2022-01-03", periods=500, freq="B"))

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "bars.csv"
    bars.to_csv(path)
    weir.dataset(path, track=True, holdout="2023-06-01", who="ab")
    everything = pd.read_csv(path, index_col=0, parse_dates=True)
    trend(10, 50).backtest(everything)
