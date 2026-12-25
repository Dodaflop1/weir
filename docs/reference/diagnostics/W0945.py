# Three days of fills, and a new cost asked of them.
import pandas as pd

from weir import Orders, Price, crossover, crossunder, ema, strategy, units, where
from weir.reconcile import SimBroker, reconcile


@strategy(size=units(10))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 3), ema(close, 8)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow))


times = pd.date_range("2024-01-02 09:30", periods=100, freq="30min", tz="America/New_York")
close = pd.Series([100.0 + (i * 7 % 11) / 4 for i in range(len(times))], index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})

rec = reconcile(cross, bars, SimBroker(0.02).fills(cross, bars), tz="America/New_York")
rec.costs()
