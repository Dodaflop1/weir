# A long position in the last listed contract, still held when that contract expires.
import pandas as pd

import weir.futures as wf
from weir import Calendar, Orders, Price, contracts, strategy

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")
nq = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30"), bar="1h", calendar=cme)


@strategy(futures=nq, size=contracts(1), capital=100_000)
def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(entry=1.0)


t = pd.date_range("2026-12-16 17:00", "2026-12-18 07:00", freq="h", tz="America/Chicago")
t = t[t.hour != 16]                                   # the daily break, 16:00 to 17:00
bars = pd.DataFrame({"t": t, "contract": "NQZ26", "open": 21_000.0, "high": 21_005.0, "low": 20_995.0,
                     "close": 21_000.0, "volume": 1_000.0})
hold.backtest(wf.Chain(bars, wf.NQ.listing("2026-12", "2026-12", calendar=cme)))
