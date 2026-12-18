# The March contract has no bars for two hours after the roll was decided, so its fill waits.
import numpy as np
import pandas as pd

import weir.futures as wf
from weir import Calendar, Price, signal

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")
nq = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30"), bar="1h", calendar=cme)


@signal(futures=nq)
def held(close: Price) -> Price:
    return close


t = pd.DatetimeIndex([f"{d:%Y-%m-%d} {h}:00" for d in pd.bdate_range("2026-12-07", "2026-12-15")
                      for h in range(8, 16)], tz="America/Chicago")
z = 21_000 + 0.25 * np.cumsum(np.random.default_rng(0).integers(-40, 41, len(t)))
dec = pd.DataFrame({"t": t, "contract": "NQZ26", "close": z, "volume": 1_000.0})
mar = pd.DataFrame({"t": t, "contract": "NQH27", "close": z + 250, "volume": 500.0})
mar = mar[~mar.t.isin(pd.DatetimeIndex(["2026-12-10 09:00", "2026-12-10 10:00"], tz="America/Chicago"))]
bars = pd.concat([dec, mar]).assign(open=lambda b: b.close, high=lambda b: b.close + 5, low=lambda b: b.close - 5)
held.backtest(wf.Chain(bars, wf.NQ.listing("2026-12", "2027-03", calendar=cme)))
