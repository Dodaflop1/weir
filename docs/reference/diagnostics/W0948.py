# The feed lost the 10:15 and 10:30 bars. The calendar says that they should have come.
import tempfile

import pandas as pd

from weir import Calendar, Orders, Price, crossover, crossunder, ema, strategy, units, where
from weir.run import Runner


@strategy(size=units(10))
def cross(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 3), ema(close, 8)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow))


times = pd.date_range("2024-01-02 09:30", "2024-01-02 15:45", freq="15min", tz="America/New_York")
close = pd.Series([100.0 + (i * 7 % 11) / 4 for i in range(len(times))], index=times)
bars = pd.DataFrame({"open": close, "high": close, "low": close, "close": close}).drop(times[[3, 4]])

new_york = Calendar.session("America/New_York", "09:30", "16:00")
with tempfile.TemporaryDirectory() as folder:
    Runner(cross, bars=bars, run_dir=folder, bar="15min", calendar=new_york).until_end()
