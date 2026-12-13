"""The programs and data of ``tests/golden/v24_calendar_fields*`` (LUC-119,
design 0003 §8). Imported by the tests (``tests/test_calendar_fields_rust.py``,
``Goldens``), which check that the golden files still describe them; the
files themselves were written once by the Python engine (``write``), the
calendar fields computed by ``clock.calendar_field`` and fed in as columns,
and are never regenerated. ``cargo test`` runs the saved files, computing the
fields from the zones and the session calendar they carry.

- ``v24_calendar_fields`` (``.golden``): one instrument on hourly New York
  bars from 07:00 to 20:00 on weekdays, across both of 2024's DST changes and
  two half days. Its rules read every calendar field: ``weekday``, ``hour``,
  ``minute_of_day``, ``day_of_month``, ``month``, ``year`` and ``minute`` in
  New York, ``hour`` in London, ``session_open`` (``time_of_day`` and
  ``local_date``), a fixed ``session_close`` and ``session_close(...,
  calendar=)`` with early closes (``session_end``, ``to_session_end``).
- ``v24_calendar_fields_panel`` (``.panel-golden``): sleeves on three
  instruments trading around the clock across Sydney's and Lord Howe's April
  and October 2024 changes, rules reading their hours, weekdays and local
  dates; lanes listing late, delisting, and gaps in a lane's rows.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Calendar, Costs, Orders, Price, Time, lag, session_close, session_open, units, where  # noqa: E402
from weir import panel as _panel  # noqa: E402
from weir.clock import calendar_field  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex  # noqa: E402

NY, LONDON, SYDNEY, LORD_HOWE = "America/New_York", "Europe/London", "Australia/Sydney", "Australia/Lord_Howe"
HALF_DAYS = {"2024-07-03", "2024-11-29"}
NY_CAL = Calendar.session(NY, "09:30", "16:00", early_closes={d: "13:00" for d in HALF_DAYS},
                          start="2024-01-01", end="2025-12-31")
LANES = 3


def strategy() -> Strategy:
    def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        wd, h, mod = weir.weekday(t, NY), weir.hour(t, NY), weir.minute_of_day(t, NY)
        dom, mon, yr = weir.day_of_month(t, NY), weir.month(t, NY), weir.year(t, NY)
        up = close > lag(close, 2)
        long_ = session_open(t, "09:30", NY) & (wd != 2.0) & (mon >= 3.0) & (yr == 2024.0) & up
        short = (weir.hour(t, LONDON) == 15.0) & ~up & (weir.minute(t, NY) == 0.0)
        return Orders(entry=where(long_, 1.0, where(short, -1.0, 0.0)),
                      exit=((mod >= 900.0) & (dom > 5.0)) | (h < 8.0),
                      exit_on_close=session_close(t, bar="1h", calendar=NY_CAL)
                      | (session_close(t, "12:00", NY, bar="1h") & (wd == 4.0)))

    return Strategy(rules, "calendar_fields", size=units(2), costs=Costs(commission_per_order=0.25))


def panel_strategy() -> Strategy:
    def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        d = weir.local_date(t, SYDNEY)
        new_day = d != lag(d, 1)
        h = weir.hour(t, LORD_HOWE) + weir.minute(t, LORD_HOWE) / 60.0
        entry = where((weir.weekday(t, SYDNEY) < 5.0) & (h >= 10.0) & (h < 15.5) & (close > lag(close, 1)), 1.0,
                      where(weir.hour(t, SYDNEY) == 20.0, -1.0, 0.0))
        return Orders(entry=entry, exit=new_day)

    return Strategy(rules, "calendar_fields_panel", size=units(1), sleeves=LANES)


def _ny_hours(days) -> pd.DatetimeIndex:
    out = []
    for d in days:
        s = d.strftime("%Y-%m-%d")
        out += list(pd.date_range(f"{s} 07:00", f"{s} 20:00", freq="1h", inclusive="left", tz=NY))
    return pd.DatetimeIndex(out).tz_convert("UTC")


def frame() -> pd.DataFrame:
    days = (list(pd.bdate_range("2024-03-04", "2024-03-15")) + list(pd.bdate_range("2024-07-01", "2024-07-05"))
            + list(pd.bdate_range("2024-10-28", "2024-11-08")) + list(pd.bdate_range("2024-11-25", "2024-11-29")))
    idx = _ny_hours(days)
    rng = np.random.default_rng(24_119)
    o, h, lo, c = _prices(rng, len(idx))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c}, index=idx)


def panel_frame() -> pd.DataFrame:
    rng = np.random.default_rng(24_120)
    times = pd.DatetimeIndex(list(pd.date_range("2024-04-05 06:00", periods=90, freq="1h", tz="UTC"))
                             + list(pd.date_range("2024-10-04 06:00", periods=90, freq="1h", tz="UTC")))
    T = len(times)
    spans = [(0, T), (20, T), (0, 150)]
    parts = []
    for j, (a, b) in enumerate(spans):
        o, h, lo, c = _prices(rng, b - a)
        df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c})
        keep = rng.random(b - a) >= 0.08
        keep[0] = keep[-1] = True
        df = df[keep]
        df.index = pd.MultiIndex.from_arrays([times[a:b][keep], [f"X{j}"] * int(keep.sum())], names=["t", "inst"])
        parts.append(df)
    return pd.concat(parts).sort_index(level=0, kind="stable")


def _inputs(s, df) -> list:
    """The user's inputs as the engine receives them (µs for the clock), and the strategy's delisting flag as
    None (a panel lays it out)."""
    idx = df.index.get_level_values(0) if isinstance(df.index, pd.MultiIndex) else df.index
    us = np.asarray(idx.as_unit("us").asi8).astype(float)
    out = []
    for name, ty in s.inputs:
        out.append((name, us if ty.is_time else None if name == s.DELIST_INPUT else df[name].to_numpy(dtype=float)))
    return out


def _fields(s, cols) -> list:
    """The calendar fields' columns, from the timestamp columns, as Python feeds them to the engines."""
    return [calendar_field(f, key, cols[src]) for f, key, src in s.ir.derived]


def columns():
    """``(strategy, user columns, every column the in-process program reads)``."""
    s, df = strategy(), frame()
    cols = [a for _, a in _inputs(s, df)]
    return s, cols, cols + _fields(s, cols)


def panel_columns():
    """``(strategy, user grids, every grid the in-process program reads, presence)``."""
    s, df = panel_strategy(), panel_frame()
    g = _panel.grid(_panel.from_long(df, {}))
    flags = delist_flags(g)
    longs = [a for _, a in _inputs(s, df)]
    fields = _fields(s, longs)
    user = [_panel.lay_out(g, flags.astype(float) if name == s.DELIST_INPUT else a)
            for (name, _), a in zip(_inputs(s, df), longs)]
    return s, user, user + [_panel.lay_out(g, f) for f in fields], g.presence


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols, full = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v24_calendar_fields")
    with open(path + ".weir-ir", "w") as f:
        f.write("# LUC-119's calendar fields (IR 24): every field in New York and London, session_open and both "
                "session_close forms with early closes, across both of 2024's DST changes\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(full))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v24_calendar_fields.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Any NaN matches any NaN.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, full, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(full, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v24_calendar_fields_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# LUC-119's calendar fields (IR 24) with sleeves: Sydney and Lord Howe hours, weekdays and local "
                "dates across both of their 2024 changes, on three instruments\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v24_calendar_fields_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Three instruments, one listing late, one delisting, "
                "gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Any NaN matches "
                "any NaN.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
