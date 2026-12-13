"""The program and data of ``tests/golden/v13_timeframes`` (design 0018,
phase 4): ``fresh`` on a panel. Imported by the tests, which check that the
golden files still describe them; the golden files themselves were written once
by the Python engine (see ``write``) and are never regenerated.

Five instruments on 30-minute bars from Monday 25 November 2024 00:00 UTC to
Tuesday 3 December, each present on its own random rows, with two timeframes:
UTC days (``fmod`` buckets) and New York sessions (09:30-16:00, Thanksgiving
a holiday, the Friday after it a 13:00 half day), each ranking the daily
momentum (or the session's close) ``among=`` its ``fresh``:

* lane 0 has every closing row; lane 1 misses the UTC day's closing 23:30 row
  on Tuesday and the session's closing 15:30 bar on Wednesday (both close on
  its next row, by the gap rule); lane 2 lists on Tuesday at 10:00 (a partial
  first day) and lane 4 on Wednesday at 15:00 UTC (mid-session); lane 3 has
  no row on Thursday (UTC), so its Thursday never completes: on Friday its
  last completed day is Wednesday, and it is not fresh (its momentum is
  stale, which ``rank_all`` ranks anyway) until Friday's close; Thursday is a
  holiday of the session calendar, so its session stays fresh. Lane 3 has no
  row in Tuesday's session either, so it isn't session-fresh on Wednesday
  until that session closes. Some values are NaN.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import (Bool, Calendar, Ratio, Time, cs_count, cs_mean, cs_rank, lag, signal,  # noqa: E402
                  timeframe)

MIN = 60_000_000.0
H = 60 * MIN
D = 24 * H
T0 = 1_732_492_800_000_000.0  # 2024-11-25 00:00 UTC, a Monday
LANES, ROWS = 5, 8 * 48
SESSION = Calendar.session("America/New_York", "09:30", "16:00", holidays=["2024-11-28"],
                           early_closes={"2024-11-29": "13:00"}, start="2024-01-01", end="2025-12-31")


@signal
def v13_timeframes(t: Time, x: Ratio) -> {"fresh": Bool, "closed": Bool, "last": Ratio, "mom": Ratio,
                                          "rank": Ratio, "rank_all": Ratio, "n_fresh": Ratio, "s_fresh": Bool,
                                          "s_last": Ratio, "s_rank": Ratio, "s_mean": Ratio, "s_date": Ratio}:
    day = timeframe("1D", bar="30min")
    sess = timeframe("1D", bar="30min", calendar=SESSION)
    close = day.last(x)
    mom = close / lag(close, 1) - 1.0
    return {
        "fresh": day.fresh,
        "closed": day.closed,
        "last": close,
        "mom": mom,
        "rank": cs_rank(mom, among=day.fresh, pct=True),      # today's momentum only
        "rank_all": cs_rank(mom, pct=True),                   # stale values mixed in: what `fresh` prevents
        "n_fresh": cs_count(mom, among=day.fresh),
        "s_fresh": sess.fresh,
        "s_last": sess.last(x),
        "s_rank": cs_rank(sess.last(x), among=sess.fresh),
        "s_mean": cs_mean(sess.last(x), among=sess.fresh),
        "s_date": sess.date,
    }


def data():
    """``(t, x, presence)``: (ROWS, LANES) grids of timestamps and values, and the cells present."""
    rng = np.random.default_rng(74)
    t1 = T0 + 30 * MIN * np.arange(ROWS)
    hour = np.fmod(t1, D) / H
    day = np.floor((t1 - T0) / D)                                  # 0: Monday 25 November
    presence = rng.random((ROWS, LANES)) < 0.3
    utc_close = hour == 23.5
    sess_close = (hour == 20.5) & (day != 3) | (hour == 17.5) & (day == 4)   # 15:30 EST; 12:30 on the half day
    presence[utc_close | sess_close] = True                       # every closing row, but:
    presence[(day == 1) & utc_close, 1] = False                   # lane 1 misses Tuesday's 23:30
    presence[(day == 2) & sess_close, 1] = False                  # and Wednesday's 15:30 bar
    presence[:np.searchsorted(t1, T0 + D + 10 * H), 2] = False    # lane 2 lists on Tuesday at 10:00
    presence[np.searchsorted(t1, T0 + D + 10 * H), 2] = True
    presence[:np.searchsorted(t1, T0 + 2 * D + 15 * H), 4] = False   # lane 4 on Wednesday at 15:00
    presence[np.searchsorted(t1, T0 + 2 * D + 15 * H), 4] = True
    presence[day == 3, 3] = False                                 # lane 3 has no row on Thursday (UTC),
    presence[(day == 1) & (hour >= 14.5) & (hour < 21), 3] = False   # nor in Tuesday's session,
    presence[0, 3] = True                                         # and counts Monday from 00:00
    presence[:, 0] |= hour == 14.5                                # lane 0 sees each session open
    x = np.round(100 + np.cumsum(rng.normal(0, 1, (ROWS, LANES)), axis=0), 2)
    x[rng.random((ROWS, LANES)) < 0.04] = np.nan
    t = np.repeat(t1[:, None], LANES, axis=1)
    return t, x, presence


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the three files with the Python engine."""
    from weir import engine_py
    t, x, presence = data()
    prog = engine_py.PyProgram(v13_timeframes.ir, v13_timeframes.program_text)
    out = prog.batch_panel([t, x], presence)                      # (outputs, T, N)
    path = os.path.join(golden_dir, "v13_timeframes")
    with open(path + ".weir-ir", "w") as f:
        f.write("# `fresh` on a panel (design 0018, phase 4): UTC days and New York sessions, ranked among `fresh`\n")
        f.write(v13_timeframes.saved_ir())
    head = ("# Expected output of v13_timeframes.weir-ir on a panel, written once by Weir's Python reference engine "
            "(the Rust engine agreed).\n"
            "# Five instruments on 30-minute bars, 25 November to 3 December 2024: UTC days and New York sessions "
            "(Thanksgiving, the 13:00 half day), lanes listing mid-day and mid-session, a lane missing a day's and a "
            "session's closing row, a lane with no row on a whole day, NaN values; momentum ranked among `fresh`.\n"
            "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
            "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
            "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for bit, NaNs included.\n")
    with open(path + ".panel-golden", "w") as f:
        f.write(head)
        f.write(f"lanes {LANES} rows {ROWS}\n")
        for r in range(ROWS):
            for lane in range(LANES):
                if presence[r, lane]:
                    ins = " ".join(_hex(v) for v in (t[r, lane], x[r, lane]))
                    outs = " ".join(_hex(v) for v in out[:, r, lane])
                    f.write(f"{r} {lane}: {ins} -> {outs}\n")
    p = presence[:, 0]
    one = prog.batch([t[p, 0], x[p, 0]])                           # lane 0 alone, a lane of one
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v13_timeframes.weir-ir on one instrument (lane 0 of its panel golden, a lane "
                "of one), written once by Weir's Python reference engine (the Rust engine agreed).\n"
                "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits).\n")
        for i in range(int(p.sum())):
            f.write(" ".join(_hex(v) for v in (t[p, 0][i], x[p, 0][i])) + " -> "
                    + " ".join(_hex(v) for v in np.asarray(one)[:, i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
