# The broker filled the entry, and somebody also bought 5 by hand.
import tempfile

import pandas as pd

from weir import Orders, Price, crossover, crossunder, ema, strategy, units, where
from weir.reconcile import SimBroker, read_fills, reconcile


@strategy(size=units(10))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 3), ema(close, 8)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow))


times = pd.date_range("2024-01-02 09:30", periods=26, freq="15min", tz="America/New_York")
close = pd.Series([100.0 + (i * 7 % 11) / 4 for i in range(len(times))], index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})

with tempfile.TemporaryDirectory() as folder:
    SimBroker().fills(cross, bars).write(f"{folder}/fills.csv")  # what the broker did: here, exactly the model's fills
    with open(f"{folder}/fills.csv", "a") as f:
        f.write("fill,2024-01-02T15:50:00Z,cross,,by-hand,buy,5,101.25,,,,market,,,sim,\n")
    reconcile(cross, bars, read_fills(f"{folder}/fills.csv"))
