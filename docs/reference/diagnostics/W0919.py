# `update` called while the bar is still open, by a clock that says 15:10 (a test's clock; live uses the real one).
import pandas as pd

from weir import Events, Price, Ratio, Time, signal


EPS = Events(actual=Ratio, estimate=Ratio, bar="1h")


@signal
def surprise(t: Time, close: Price, eps: EPS) -> Ratio:
    return eps.actual / eps.estimate - 1


live = surprise.live(clock=lambda: pd.Timestamp("2024-01-02 15:10", tz="UTC"))
live.update(t=pd.Timestamp("2024-01-02 15:00", tz="UTC"), close=100.0)   # this bar ends at 16:00
