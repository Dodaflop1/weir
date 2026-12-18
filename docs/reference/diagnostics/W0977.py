# A signal sweep scored on 20-day forward returns, without telling the sweep their horizon.
import numpy as np
import pandas as pd

import weir
from weir import Price, Ratio, cs_rank, lag, signal
from weir.research import ic_series


def momentum(n):
    @signal
    def mom(close: Price) -> Ratio:
        return cs_rank(close / lag(close, n), pct=True)
    return mom


rng = np.random.default_rng(0)
days = pd.date_range("2022-01-03", periods=300, freq="B")
names = [f"s{i}" for i in range(8)]
close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (300, 8)), axis=0)), index=days, columns=names)
panel = close.stack().rename_axis(["timestamp", "instrument"]).to_frame("close")
fwd = close.shift(-20) / close - 1          # each day's next 20 days: consecutive ICs share 19 of them
weir.sweep(momentum, panel, grid={"n": [5, 20, 60]}, score=ic_series(fwd), workers=1)
