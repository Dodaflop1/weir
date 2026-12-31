# An earnings report pushed after the bar it belongs to had already been run.
import pandas as pd

from weir import Events, Price, Ratio, Time, signal


EPS = Events(actual=Ratio, estimate=Ratio, bar="1h")


@signal
def surprise(t: Time, close: Price, eps: EPS) -> Ratio:
    return eps.actual / eps.estimate - 1


live = surprise.live()
live.update(t=pd.Timestamp("2024-01-02 15:00", tz="UTC"), close=100.0)   # the bar from 15:00 to 16:00
live.event("eps", known_at=pd.Timestamp("2024-01-02 15:30", tz="UTC"),   # known during that bar, pushed after it
           actual=1.10, estimate=1.00)
live.update(t=pd.Timestamp("2024-01-02 16:00", tz="UTC"), close=101.0)   # it is applied here, and reported
