# A volume roll rule whose next contract never trades more than the held one before expiry.
import numpy as np
import pandas as pd

import weir.futures as wf
from weir import Calendar, Price, signal

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")
nq = wf.Futures(wf.NQ, roll=wf.Roll.volume(), bar="1h", calendar=cme)


@signal(futures=nq)
def held(close: Price) -> Price:
    return close


t = pd.DatetimeIndex([f"{d:%Y-%m-%d} {h}:00" for d in pd.bdate_range("2026-12-07", "2026-12-21")
                      for h in range(8, 16)], tz="America/Chicago")
z = 21_000 + 0.25 * np.cumsum(np.random.default_rng(0).integers(-40, 41, len(t)))
dec = pd.DataFrame({"t": t, "contract": "NQZ26", "close": z, "volume": 1_000.0})
mar = pd.DataFrame({"t": t, "contract": "NQH27", "close": z + 250, "volume": 10.0})  # March stays thin
bars = pd.concat([dec[dec.t < "2026-12-18 08:30-06:00"], mar])  # December stops trading at expiry
bars = bars.assign(open=bars.close, high=bars.close + 5, low=bars.close - 5)
held.backtest(wf.Chain(bars, wf.NQ.listing("2026-12", "2027-03", calendar=cme)))
