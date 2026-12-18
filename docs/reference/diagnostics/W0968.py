# A downloaded front-month series (like Yahoo's NQ=F) that jumps where it switches contracts.
import numpy as np
import pandas as pd

import weir.futures as wf
from weir import Calendar

cme = Calendar.session("America/Chicago", "17:00", "16:00", start="2026-01-01", end="2027-12-31")

days = pd.bdate_range("2026-07-01", "2026-11-30", tz="UTC")
close = pd.Series(21_000 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.003, len(days)))), index=days)
close[close.index >= "2026-09-18"] *= 1.012  # September expires: the series moves on to December's price

wf.check_continuous(close, wf.NQ, calendar=cme)
