# A live futures program fed a chain built on another contract table.
import pandas as pd

import weir.futures as wf
from weir import Calendar, Orders, Price, contracts, strategy

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")
nq = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30"), bar="1h", calendar=cme)


@strategy(futures=nq, size=contracts(1), capital=100_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)


live = hold.live(contracts=wf.NQ.listing("2026-09", "2026-12", calendar=cme))  # NQU26 and NQZ26
bars = pd.DataFrame({"t": [pd.Timestamp("2026-12-01 15:00", tz="UTC")], "contract": ["NQH27"], "open": [21000.0],
                     "high": [21010.0], "low": [20990.0], "close": [21005.0], "volume": [100.0]})
live.warmup(wf.Chain(bars, wf.NQ.listing("2026-12", "2027-03", calendar=cme)))  # NQZ26 and NQH27
