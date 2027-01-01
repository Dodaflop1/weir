# The exchange refuses every stop, so the run halts and closes the position.
import tempfile

import pandas as pd

from weir import Orders, Price, from_entry, strategy, units
from weir.run import Halted, Runner, SimExchange


@strategy(size=units(100), capital=100_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=close > 100.0, stop=from_entry(-0.05))


class NoStops(SimExchange):
    """It gets every stop as an order of a type it doesn't know."""
    def submit(self, order):
        if order.type == "stop":
            order = type(order)(**{**vars(order), "type": "trailing"})
        super().submit(order)


times = pd.date_range("2024-01-02 09:30", periods=12, freq="15min", tz="UTC")
close = pd.Series([100.0, 100.0] + [101.0] * 10, index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}).assign(instrument="ACME")
sim = NoStops(bars, bar="15min")

with tempfile.TemporaryDirectory() as folder:
    try:
        Runner(hold, bars=sim, broker=sim, run_dir=folder, bar="15min").until_end()
    except Halted as e:
        print(str(e).partition("At the broker: ")[2])
