# Somebody sells what the run holds, just before it is stopped.
import tempfile

import pandas as pd

from weir import Orders, Price, strategy, units
from weir.run import Order, Runner, SimExchange


@strategy(size=units(100), capital=100_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > 100.0)


times = pd.date_range("2024-01-02 09:30", periods=12, freq="15min", tz="UTC")
close = pd.Series([100.0, 100.0] + [101.0] * 10, index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}).assign(instrument="ACME")
sim = SimExchange(bars, bar="15min")

with tempfile.TemporaryDirectory() as folder:
    run = Runner(hold, bars=sim, broker=sim, run_dir=folder, bar="15min")
    for _ in range(6):
        run.step()
    sim.submit(Order("by-hand", "ACME", "sell", "40"))
    sim.pass_time("1min")
    run.close()
