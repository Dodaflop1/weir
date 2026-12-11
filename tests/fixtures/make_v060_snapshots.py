"""Records tests/fixtures/v060_snapshots.json with Weir 0.6.0 (LUC-115).

Run it with 0.6.0's package on the path, e.g. from a checkout of the v0.6.0 tag:

    WEIR_ENGINE=python PYTHONPATH=<v0.6.0 checkout>/python python tests/fixtures/make_v060_snapshots.py

For each program in PROGRAMS (the same source in tests/test_snapshots_v060.py): 30 hourly ticks, the live
state after them, and the outputs of 30 more ticks, so a test can check that today's Weir restores the
state (or refuses it, explained) and continues with the same values."""

import json
import os
import sys

import numpy as np
import pandas as pd

import weir
from weir import Price, Ratio, Time, hour, session_close, signal, weekday, where

HERE = os.path.dirname(os.path.abspath(__file__))


def programs():
    @signal
    def utc_hour(t: Time, close: Price) -> Ratio:
        return hour(t) + weekday(t) * 100.0 + close / close

    @signal
    def ny_close(t: Time, close: Price) -> Ratio:
        return where(session_close(t, "16:00", "America/New_York", bar="1h"), close / close, 0.0)

    return {"utc_hour": utc_hour, "ny_close": ny_close}


def ticks():
    idx = pd.date_range("2024-03-04 14:30", periods=60, freq="1h", tz="UTC")
    close = 100 + np.cumsum(np.random.default_rng(7).normal(0, 1, len(idx)))
    return [int(u.value // 1000) for u in idx], [float(c) for c in close]


def main():
    us, close = ticks()
    out = {"weir": weir.__version__, "ticks": {"t": us, "close": close}, "programs": {}}
    for name, s in programs().items():
        live = s.live(engine="python")
        for u, c in zip(us[:30], close[:30]):
            live.update(t=u, close=c)
        state = live.state_bytes()
        after = [float(live.update(t=u, close=c)) for u, c in zip(us[30:], close[30:])]
        out["programs"][name] = {"state": state.hex(), "after": after}
    with open(os.path.join(HERE, "v060_snapshots.json"), "w") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    sys.exit(main())
