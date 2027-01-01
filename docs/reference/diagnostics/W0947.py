# The strategy loses more than the run may lose, so the run halts.
import tempfile

import pandas as pd

from weir import Orders, Price, strategy, units
from weir.run import Halted, Limits, Runner


@strategy(size=units(100), capital=10_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)


times = pd.date_range("2024-01-02 09:30", periods=20, freq="15min", tz="UTC")
close = pd.Series([100.0 - i for i in range(len(times))], index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close})

with tempfile.TemporaryDirectory() as folder:
    try:
        Runner(hold, bars=bars, run_dir=folder, bar="15min", limits=Limits(max_loss=0.05)).until_end()
    except Halted as e:
        print(e)
