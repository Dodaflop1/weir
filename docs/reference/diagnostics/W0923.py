# A fragility report without finer bars to rebuild from: the shift rows (and the later phases' rows) aren't run.
import numpy as np
import pandas as pd

from weir import Costs, Orders, Price, ema, strategy, where
from weir.research import fragility


@strategy(costs=Costs(commission_pct=0.02))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=where(ema(close, 10) > ema(close, 40), 1.0, -1.0), when_in_position="reverse")


rng = np.random.default_rng(0)
close = 100 * np.cumprod(1 + 0.01 * (rng.random(500) - 0.48))
bars = pd.DataFrame({"open": close, "high": close * 1.005, "low": close * 0.995, "close": close},
                    index=pd.date_range("2022-01-03", periods=500, freq="B"))
fragility(trend, bars, workers=1)
