"""Digests of existing programs, for LUC-119's compatibility check (calendar
fields in the Rust engine and the C API).

Running calendar fields in the Rust engine and from a saved file must leave
every existing program as it was: its IR version, text, fingerprint, outputs,
trades and live snapshots, on both engines. That covers programs without
calendar fields (all of ``cost_series_compat``'s cases, every kind of strategy main
saves) and programs with them, which main runs from Python on both engines
(Python computes each field and feeds it in as a hidden input column) but
can't save (W0501): every field in several zones, ``session_open``,
``session_close`` in both forms, random time programs, and strategies, single
and on panels, whose rules read calendar fields.

``digests()`` uses only what existed before LUC-119 (``saved_ir``,
``ir.to_text``, the program's fingerprint, the engines' outputs, the trade
list, a live snapshot), so the same code runs on the old and the new version.
``tests/fixtures/calendar_fields_compat.json`` holds the result on main before
LUC-119 (``471cfc4``), generated once, never regenerated:

    git worktree add /tmp/before 471cfc4   # main before LUC-119
    cp tests/calendar_fields_compat.py /tmp/before/tests/
    cd /tmp/before && python scripts/build_engine.py && python tests/calendar_fields_compat.py > calendar_fields_compat.json

A program main refuses to save records the refusal's codes under ``saved``
(``refused W0501``). Data are integer random walks over 1024 and timestamps
whole microseconds, so the digests are the same bits on every machine;
snapshot digests make NaNs canonical, and programs with ``log`` / ``exp`` /
``pow`` record only their texts. Output digests write every NaN as the
positive quiet NaN before hashing (``_bars``), as LUC-137's engines do since
``d4d67f8``, which reached main while LUC-119 was built: the fixture was
recorded again on ``471cfc4`` with that digest, the same code. Against the
first recording, only ``time3``'s two output digests changed (its output holds
a negative NaN on main before LUC-137).

**Changed once, on 25 December 2026, with the owner's approval:** the output, trade and
snapshot digests of the programs that have a
window of equal values, whose mean and spread are now exact (design 0019, §13). Texts, fingerprints and every other
digest are as recorded.
"""

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import WeirError, WeirWarning  # noqa: E402

from capacity_compat import _snapshot  # noqa: E402
from two_exits_compat import SCALE, TRANSCENDENTAL, _sha, _trades, bars  # noqa: E402

NY, LONDON, SYDNEY, LORD_HOWE, KOLKATA = ("America/New_York", "Europe/London", "Australia/Sydney",
                                          "Australia/Lord_Howe", "Asia/Kolkata")
ZONES = ("UTC", NY, LONDON, SYDNEY, LORD_HOWE, KOLKATA)
FIELDS = ("year", "month", "day_of_month", "weekday", "hour", "minute", "minute_of_day", "local_date")


def times(T, seed, start="2024-03-01"):
    """Irregular whole-µs timestamps, a DatetimeIndex in UTC: random gaps, duplicates and weekend jumps, across
    DST changes (``test_time.irregular_times``)."""
    from test_time import irregular_times
    return pd.DatetimeIndex(pd.to_datetime(irregular_times(T, seed, start).astype(np.int64), unit="us", utc=True))


def ohlc(T, seed, index):
    """``bars``' integer random walk on ``index``."""
    df = bars(T, seed)
    df.index = index
    return df


def field_signal(f, tz):
    from weir import Ratio, Signal, Time

    fn = getattr(weir, f)

    def cal(t: Time) -> Ratio:
        return fn(t, tz)
    return Signal(cal, name=f"{f}_{tz.replace('/', '_')}")


def fields_signal(tz):
    """Every field and session form in one zone, with lags and differences (what gates and rules read)."""
    from weir import Bool, Ratio, Signal, Time, lag, session_close, session_open, where

    def fields(t: Time, x: Ratio) -> {"wd": Ratio, "h": Ratio, "mod": Ratio, "newday": Bool, "open": Bool,
                                      "close": Bool, "gated": Ratio}:
        d = weir.local_date(t, tz)
        return {"wd": weir.weekday(t, tz), "h": weir.hour(t, tz) + weir.minute(t, tz) / 60.0,
                "mod": weir.minute_of_day(t, tz) - lag(weir.minute_of_day(t, tz), 1),
                "newday": d != lag(d, 1), "open": session_open(t, "09:30", tz),
                "close": session_close(t, "16:00", tz, bar="1h"),
                "gated": where((weir.weekday(t, tz) < 5.0) & (weir.hour(t, tz) >= 9.0), x, 0.0)}
    return Signal(fields, name=f"fields_{tz.replace('/', '_')}")


def calendar_close_signal(cal):
    from weir import Ratio, Signal, Time, session_close, where

    def closes(t: Time) -> Ratio:
        return where(session_close(t, bar="1h", calendar=cal), 1.0, 0.0)
    return Signal(closes, name="calendar_close")


def field_strategy(seed):
    """A strategy whose entries, exits and market-on-close read calendar fields."""
    from weir import Costs, Orders, Price, Time, lag, session_close, session_open, units, where
    from weir.orders import Strategy

    tz = ZONES[seed % len(ZONES)]

    def rules(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
        wd, h = weir.weekday(t, tz), weir.hour(t, tz)
        up = close > lag(close, 1 + seed % 3)
        entry = where((wd < 5.0) & (h >= float(seed % 12)) & up, 1.0, where(wd == 4.0, -1.0, 0.0))
        exit_on_close = (session_close(t, "16:00", tz, bar="1h") if seed % 2
                         else session_open(t, "10:00", tz) & (wd == 0.0))
        return Orders(entry=entry, exit=h < 2.0, exit_on_close=exit_on_close)

    return Strategy(rules, f"field_strategy{seed}", size=units(1), costs=Costs(commission_per_order=0.5))


def field_strategy_panel(seed):
    from weir.orders import Strategy

    base = field_strategy(seed)
    return Strategy(base.fn, f"field_panel{seed}", size=base.size, costs=base.costs, sleeves=4 + seed % 3)


def panel_index(seed, n=3, T=120):
    """A panel of ``n`` instruments on irregular hourly timestamps across DST, some rows missing."""
    rng = np.random.default_rng(seed)
    ts = times(T, seed, start="2024-10-20")
    keys = [(t, f"X{j}") for t in ts.unique() for j in range(n) if rng.random() > 0.15]
    return pd.MultiIndex.from_tuples(keys, names=["t", "inst"])


def panel_ohlc(seed):
    idx = panel_index(seed)
    df = bars(len(idx), 9000 + seed)
    df.index = idx
    return df


def cases():
    import cost_series_compat
    from test_time import random_time_signal

    out = list(cost_series_compat.cases())   # programs without calendar fields
    t = times(300, 1)
    for f in FIELDS:
        for tz in ZONES:
            out.append((f"field_{f}_{tz}", field_signal(f, tz), pd.DataFrame(index=t)))
    for i, tz in enumerate(ZONES):
        idx = times(400, 10 + i, start=["2024-03-01", "2024-10-20"][i % 2])
        x = np.cumsum(np.random.default_rng(i).integers(-50, 51, 400)) / SCALE
        out.append((f"fields_{tz}", fields_signal(tz), pd.DataFrame({"x": x}, index=idx)))
    from test_sessions import ny_calendar, regular_hours
    out.append(("calendar_close", calendar_close_signal(ny_calendar()),
                pd.DataFrame(index=regular_hours(200).tz_convert("UTC"))))
    for seed in range(12):
        T = [7, 150, 400][seed % 3]
        x = np.cumsum(np.random.default_rng(seed).integers(-50, 51, T)) / SCALE
        out.append((f"time{seed}", random_time_signal(seed), pd.DataFrame({"x": x}, index=times(T, 100 + seed))))
    for seed in range(8):
        T = 400
        out.append((f"field_strategy{seed}", field_strategy(seed), ohlc(T, 7000 + seed, times(T, 200 + seed))))
    for seed in range(4):
        out.append((f"field_panel{seed}", field_strategy_panel(seed), panel_ohlc(seed)))
    return out


_CALENDAR_STRATEGIES = None


def before_the_fix():
    """Programs compiled inside this context have ``session_close(t, at, tz, bar=)`` as every version up to 0.8.1
    wrote it: the bar's wall-clock start plus ``bar``, a bar off across a clock change (design 0042, after D9). The
    files saved then hold that form, so the records made then are checked against it."""
    from unittest import mock
    return mock.patch("weir.calendars.changes_clocks", lambda tz: False)


def newly_saved(test, name, key, want, now) -> bool:
    """For the earlier compatibility fixtures: True, after checking it, where an entry shows LUC-119's one intended
    change. ``margin_compat``'s ``timed*`` strategies read ``weekday`` and ``hour``; main refused to save them
    (``saved`` and ``version`` null), and they now save as IR 24 (``now``, the entry today). Every other key of
    theirs, and every key of every other case, must be as recorded."""
    global _CALENDAR_STRATEGIES
    if key not in ("saved", "version") or want is not None:
        return False
    if _CALENDAR_STRATEGIES is None:
        import margin_compat
        _CALENDAR_STRATEGIES = {n for n, s, _ in margin_compat.cases() if s.ir.derived}
    if name.rsplit("_", 1)[-1] not in _CALENDAR_STRATEGIES:
        return False
    from weir.compiler import CALENDAR_IR_VERSION
    if key == "version":
        test.assertEqual(now.get(key), f"weir-ir {CALENDAR_IR_VERSION}")
    else:
        test.assertIsNotNone(now.get(key))
    return True


def _outputs(s, res) -> np.ndarray:
    names = getattr(s, "output_names", None)
    if names is not None and hasattr(res, "bars"):
        return res.bars[list(names)].to_numpy(dtype=float)
    if isinstance(res, pd.DataFrame):
        return res.to_numpy(dtype=float)
    return np.asarray(res, dtype=float)


def _bars(x) -> str:
    """``_sha`` of outputs, every NaN written as the positive quiet NaN (LUC-137's output rule)."""
    a = np.asarray(x, dtype=np.float64)
    return _sha(np.where(np.isnan(a), np.nan, a))


def digests() -> dict:
    engines = ["python", "rust"] if weir.engine() == "rust" else ["python"]
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for name, s, df in cases():
            try:
                saved = "".join(line for line in s.saved_ir().splitlines(True) if not line.startswith("writer "))
                d = {"saved": _sha(saved), "version": saved.split("\n", 1)[0]}
            except WeirError as e:
                d = {"saved": "refused " + " ".join(sorted({x.code for x in e.diagnostics})), "version": None}
            try:
                d["text"] = _sha(s.ir.to_text())
            except ValueError:
                d["text"] = None
            d["fingerprint"] = f"{s._program(None).fingerprint:016x}"
            if any(n.op in TRANSCENDENTAL for n in s.ir.walk()):
                out[name] = d  # log / exp / pow come from each platform's libm: their bits differ
                continue
            single = "inst" not in (df.index.names or [])
            for engine in engines:
                res = s.backtest(df, engine=engine)
                d[f"bars_{engine}"] = _bars(_outputs(s, res))
                if hasattr(res, "trades"):
                    d[f"trades_{engine}"] = _trades(res.trades)
                if single and len(df) > 1:
                    d[f"snapshot_{engine}"] = _snapshot(s, df, engine)
            out[name] = d
    return out


if __name__ == "__main__":
    json.dump(digests(), sys.stdout, indent=1, sort_keys=True)
    print()
