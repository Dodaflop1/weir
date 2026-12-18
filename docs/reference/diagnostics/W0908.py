# The best of a sweep's settings checked against single random-entry runs.
import numpy as np
import pandas as pd

import weir
from weir import Orders, Price, ema, notional, strategy
from weir.research import random_entry_control


def trend(fast, slow):
    @strategy(size=notional(10_000), capital=10_000)
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=ema(close, fast) > ema(close, slow), exit=ema(close, fast) < ema(close, slow))
    return rules


rng = np.random.default_rng(0)
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500)))
bars = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * 0.995, "close": close},
                    index=pd.date_range("2022-01-03", periods=500, freq="B"))
sw = weir.sweep(trend, bars, grid={"fast": [5, 10, 20], "slow": [50, 100]}, workers=1)
best = int(sw.table["sharpe"].astype(float).idxmax())
random_entry_control(sw.program(best), bars, runs=20)
