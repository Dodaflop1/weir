# The same split pushed twice to a live strategy: applied, it would double the position.
import pandas as pd

from weir import Orders, Price, Time, strategy, units


@strategy(size=units(100), splits=True)
def hold(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0, stop=close * 0.9)


days = pd.date_range("2026-01-05", periods=4, freq="1D", tz="UTC")
live = hold.live()
live.event("actions", known_at=days[0], effective=days[3], split=2.0)
for day in days[:2]:
    live.update(t=day, open=10.0, high=10.0, low=10.0, close=10.0)
live.event("actions", known_at=days[1], effective=days[3], split=2.0)
