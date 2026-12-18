# Holding a futures position across a roll: the broker keeps the old contract's units.
import pandas as pd

from weir import Orders, Price, Time, adjusted, as_traded, lag, strategy, units


@strategy(size=units(10))
def hold(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0, stop=as_traded(lag(adjusted(close), 1)) * 0.9)


days = pd.date_range("2026-03-02 14:30", periods=8, freq="B", tz="UTC")
px = [100.0] * 4 + [110.0] * 4
bars = pd.DataFrame({"open": px, "high": px, "low": px, "close": px}, index=days)
actions = pd.DataFrame({"effective": [days[4]], "kind": ["roll"], "value": [1.1]})
hold.backtest(bars, actions=actions)
