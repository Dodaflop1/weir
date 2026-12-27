# The end of the ledger is gone: part of its last line was cut off.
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
    ds = weir.dataset(path, track=True, who="ab")
    trend(10, 50).backtest(ds)
    lines = Path(folder) / "bars.csv.weir" / "ledger.jsonl"
    lines.write_bytes(lines.read_bytes()[:-40])
    ds.ledger.stats()
