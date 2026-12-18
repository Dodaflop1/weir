# B's 09:30 tick arrives after A has already reported 09:31, which closed 09:30.
import pandas as pd

from weir import Price, Ratio, cs_rank, pct_change, signal


@signal
def ranked(close: Price) -> Ratio:
    return cs_rank(pct_change(close, 1), pct=True)


live = ranked.live(universe=["A", "B"])
feed = live.assembler()
t0, t1 = pd.Timestamp("2024-01-02 09:30"), pd.Timestamp("2024-01-02 09:31")
feed.push("A", t0, close=100.0)
feed.push("A", t1, close=100.5)    # a later timestamp from A closes 09:30 (the watermark rule)
feed.push("B", t0, close=50.0)     # too late: dropped
