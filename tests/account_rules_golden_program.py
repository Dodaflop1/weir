"""The programs and data of ``tests/golden/v25_account_*`` (design 0037, phase 2). Imported by the tests
(``tests/test_account_rules_rust.py``, ``Goldens``), which check that the golden files still describe them and that
the data hold what §8 asks of them; the files themselves were written once by the Python engine (``write``) and are
never regenerated. Rust's planted bugs (``engine/src/broker/account.rs``) must each be caught by them.

- ``v25_account_rules``: a CME-like session calendar (Chicago, 17:00 to 16:00, a holiday, an early close at 12:15)
  with hourly bars on a quarter grid, rows missing (a day's last row among them: days closed late) and rows without
  prices; stop-and-reverse with a stop, 7 contracts cut to 5 (``max_contracts``) before 0022's margin, which would
  cut them to 6; borrow on shorts (breaches at a close, flattened at the next open); a daily loss that pauses, an
  intraday trailing drawdown locked at the start, ``flat_by="14:45"`` (a ``flatby`` table, the early close
  included), three trades a day, a profit target with ``min_days`` and ``max_day_share`` and
  ``on_pass="continue"``.
- ``v25_account_eod``: ``"24/7"`` days in New York across the spring DST change, off a grid; resting limit entries
  (paused days cancel them, the flat window and the trade limit keep them resting), a realized-basis daily loss,
  an end-of-day trailing drawdown without a lock, ``flat_by=before_close("90min")``, ``start=``, a target with
  ``on_pass="stop"``.
- ``v25_account_worst``: ``"24/7"`` UTC days, wide bars, stop entries with fill-bar brackets (design 0036), a tight
  daily loss that pauses, an intraday trailing drawdown, ``path="worst"`` (ambiguous bars taken the other way), a
  target held with a position open at the day's close.

Prices are integer walks over 4 (exact), every draw an integer or a comparison with ``rng.random()``: the same bits
on every platform.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Bool, Calendar, Costs, Margin, Orders, Price, Ratio, calendars, contracts,  # noqa: E402
                  from_entry, limit, stop)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown, before_close  # noqa: E402
from weir.orders import Strategy  # noqa: E402

from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402

QUARTER = Price(tick=0.25)
CME = Calendar.session("America/Chicago", "17:00", "16:00", holidays=["2024-07-04"],
                       early_closes={"2024-07-03": "12:15"}, start="2024-01-01", end="2025-12-31", name="CME")
NEW_YORK = Calendar("America/New_York", start="2024-01-01", end="2025-12-31", name="New York")
UTC = Calendar("UTC", start="2024-01-01", end="2025-12-31", name="UTC")
HOUR = 3_600_000_000
SEEDS = {"v25_account_rules": 7, "v25_account_eod": 7, "v25_account_worst": 2}


def _session_rows(cal, first, n_sessions, rng, drop=0.05, last_rows=()):
    """Hourly rows of ``n_sessions`` sessions of ``cal`` from the session starting at or after ``first``: some rows
    dropped at random, and the last row of the sessions at the positions ``last_rows`` (days closed late)."""
    starts, ends, _ = calendars.table("1D", cal).arrays()
    k0 = int(np.searchsorted(starts, pd.Timestamp(first).value // 1000))
    rows = []
    for j, (s0, e0) in enumerate(zip(starts[k0:k0 + n_sessions], ends[k0:k0 + n_sessions])):
        hours = list(range(int(s0), int(e0), HOUR))
        if j in last_rows:
            hours = hours[:-1]
        rows += hours
    t = np.array(rows, dtype=np.int64)
    keep = rng.random(len(t)) >= drop
    keep[:3] = True
    return pd.to_datetime(t[keep], unit="us", utc=True)


def _prices(rng, T, base, swing, wide, gaps=0.04):
    """OHLC on a quarter grid: an integer walk over 4 with jumps, gaps at the open and bars ``wide`` quarters wide
    at most on each side, some rows without prices."""
    step = rng.integers(-swing, swing + 1, T)
    step = np.where(rng.random(T) < 0.05, step * 6, step)
    c = (base * 4 + np.cumsum(step)).astype(np.float64) / 4.0
    o = np.r_[c[0], c[:-1]] + np.where(rng.random(T) < 0.3, rng.integers(-8, 9, T), 0) / 4.0
    o = o + np.where(rng.random(T) < gaps, rng.integers(-swing * 4, swing * 4 + 1, T), 0) / 4.0
    h = np.maximum(o, c) + (rng.integers(0, 1 << 20, T) % (wide + 1)) / 4.0
    lo = np.minimum(o, c) - (rng.integers(0, 1 << 20, T) % (wide + 1)) / 4.0
    nan = rng.random(T) < 0.02
    nan[:3] = False
    for x in (o, h, lo, c):
        x[nan] = np.nan
    return o, h, lo, c


def _signals(rng, T, p=0.35):
    side = np.where(rng.random(T) < 0.5, 1.0, -1.0)
    return side, np.where(rng.random(T) < p, side, 0.0)


# --- v25_account_rules --------------------------------------------------------------------------------------------
def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, ex: Bool,
              lvl: Price) -> Orders:
        return Orders(entry=sig, exit=ex, stop=lvl, target=from_entry(0.003), when_in_position="reverse")
    account = AccountRules(calendar=CME, daily_loss=DailyLoss(900), max_drawdown=MaxDrawdown(4_000, trail="intraday"),
                           max_contracts=5, max_trades_per_day=4, flat_by="14:45", target=2_500, min_days=2,
                           max_day_share=0.6, on_pass="continue")
    return Strategy(rules, "v25_account_rules", size=contracts(7, point_value=2.0),
                    costs=Costs(slippage_ticks=1, commission_per_unit=0.62), capital=50_000.0,
                    margin=Margin(0.2, 0.1, 0.5), borrow_pct=60.0, bar="1h", account_rules=account)


def frame(seed=SEEDS["v25_account_rules"]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = _session_rows(CME, "2024-06-23", 24, rng, last_rows=(3, 11))
    T = len(times)
    o, h, lo, c = _prices(rng, T, 18_000, 60, 120)
    side, sig = _signals(rng, T, p=0.25)
    ex = rng.random(T) < 0.06
    dist = rng.choice([25.0, 60.0, 150.0], T) + rng.integers(0, 4, T) / 4.0
    lvl = np.where(np.isnan(c), np.nan, c - side * dist)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "ex": ex, "lvl": lvl}, index=times)


# --- v25_account_eod ----------------------------------------------------------------------------------------------
def eod_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool, lim: Price,
              lvl: Price) -> Orders:
        return Orders(entry=sig, entry_type=limit(lim), exit=ex, stop=lvl)
    account = AccountRules(calendar=NEW_YORK, daily_loss=DailyLoss(500, basis="realized"),
                           max_drawdown=MaxDrawdown(2_500, trail="eod", lock_at=None),
                           flat_by=before_close("90min"), max_trades_per_day=4, target=2_000, min_days=3,
                           start="2024-03-06 12:00", on_pass="stop")
    return Strategy(rules, "v25_account_eod", size=contracts(10, point_value=2.0),
                    costs=Costs(slippage=0.5, commission_per_unit=0.62), capital=50_000.0, bar="1h",
                    account_rules=account)


def eod_frame(seed=SEEDS["v25_account_eod"]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = _session_rows(NEW_YORK, "2024-03-04", 16, rng, last_rows=(3, 6, 9, 12))
    T = len(times)
    o, h, lo, c = _prices(rng, T, 18_000, 40, 40)
    side, sig = _signals(rng, T, p=0.3)
    ex = rng.random(T) < 0.05
    lim = np.where(np.isnan(c), np.nan, c - side * (rng.integers(0, 40, T) / 4.0))
    lvl = np.where(np.isnan(c), np.nan, c - side * (rng.choice([10.0, 30.0], T) + rng.integers(0, 4, T) / 4.0))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "ex": ex, "lim": lim, "lvl": lvl},
                        index=times)


# --- v25_account_worst --------------------------------------------------------------------------------------------
def worst_strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, trig: Price) -> Orders:
        return Orders(entry=sig, entry_type=stop(trig), stop=from_entry(-0.002), target=from_entry(0.002),
                      exits_on_fill_bar=True)
    account = AccountRules(calendar=UTC, daily_loss=DailyLoss(300),
                           max_drawdown=MaxDrawdown(2_500, trail="intraday", lock_at=None), target=1_200, min_days=1,
                           on_pass="continue", path="worst")
    return Strategy(rules, "v25_account_worst", size=contracts(5, point_value=2.0),
                    costs=Costs(slippage_ticks=1), capital=50_000.0, bar="1h", account_rules=account)


def worst_frame(seed=SEEDS["v25_account_worst"]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    times = _session_rows(UTC, "2024-05-06", 14, rng)
    T = len(times)
    o, h, lo, c = _prices(rng, T, 18_000, 30, 240)
    side, sig = _signals(rng, T, p=0.4)
    trig = np.where(np.isnan(c), np.nan, c + side * (rng.integers(0, 24, T) / 4.0))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "sig": sig, "trig": trig}, index=times)


# --- v25_account_cases --------------------------------------------------------------------------------------------
def cases_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, ex: Bool) -> Orders:
        return Orders(entry=sig, exit=ex, when_in_position="reverse")
    account = AccountRules(calendar="24/7", daily_loss=DailyLoss(1_000),
                           max_drawdown=MaxDrawdown(2_000, trail="intraday"), target=3_000, min_days=1,
                           on_pass="continue")
    return Strategy(rules, "v25_account_cases", size=contracts(4, point_value=2.0), capital=50_000.0,
                    borrow_pct=100.0, bar="1h", account_rules=account)


def cases_frame() -> pd.DataFrame:
    """Four UTC days of hourly rows staging what the random goldens rarely reach (4 contracts, $8 a point):

    - day 1: a long from 18,000 on a bar whose low comes first (17,990) and whose high (18,300) lifts the
      intraday peak to 52,400, past the lock (the threshold stays 50,000); the day ends at 18,400 with the long
      open, equity 53,200: the target (3,000) is met on equity only, so no pass;
    - day 2: the long exits at the open (cash 53,200: passed at the day's close); a short from 18,400, then a
      reversal due at an open gapping to 18,560: the closing leg leaves 51,920, below the daily floor 52,200 (a
      pause), and the new long is not opened;
    - day 3: a short at the day's last open, 18,560; the bar trades to 18,684 (its account level is 18,685) and
      closes there, and an hour's borrow takes equity below the floor at the close: paused, flattened at day 4's
      first open after the day roll;
    - day 4: flat rows."""
    rows = []

    def flat(px, n, sig=0.0, ex=False):
        for _ in range(n):
            rows.append((px, px, px, px, sig, ex))

    flat(18_000.0, 1, sig=1.0)                                   # 00:00 day 1: long at the next open
    rows.append((18_000.0, 18_300.0, 17_990.0, 18_250.0, 0.0, False))  # 01:00: low first, then the high
    flat(18_300.0, 20)                                           # 02:00 to 21:00
    rows.append((18_300.0, 18_400.0, 18_300.0, 18_400.0, 0.0, False))  # 22:00
    flat(18_400.0, 1, ex=True)                                   # 23:00: the day closes with the long open
    flat(18_400.0, 1, sig=-1.0)                                  # 00:00 day 2: exit at the open; short next
    flat(18_400.0, 1, sig=1.0)                                   # 01:00: short filled; reversal due next open
    rows.append((18_560.0, 18_560.0, 18_560.0, 18_560.0, 0.0, False))  # 02:00: the gap, the closing leg breaches
    flat(18_560.0, 20)                                           # 03:00 to 22:00
    flat(18_560.0, 1)                                            # 23:00
    flat(18_560.0, 22)                                           # 00:00 to 21:00 day 3
    flat(18_560.0, 1, sig=-1.0)                                  # 22:00: short at the next open
    rows.append((18_560.0, 18_684.0, 18_560.0, 18_684.0, 0.0, False))  # 23:00: borrow breaches at the close
    flat(18_684.0, 8)                                            # day 4: flattened at the first open
    times = pd.date_range("2024-01-02 00:00", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "ex"], index=times)


GOLDENS = {
    "v25_account_rules": (strategy, frame, "design 0037's account rules (IR 25): stop-and-reverse on a quarter grid "
                          "on a CME-like calendar, a daily loss, an intraday trailing drawdown with its lock, "
                          "flat_by=\"14:45\", the trade and contract limits before margin, borrow, a target"),
    "v25_account_eod": (eod_strategy, eod_frame, "design 0037's account rules (IR 25): resting limit entries on New "
                        "York's 24/7 days across DST, a realized daily loss, an end-of-day trailing drawdown, "
                        "before_close, start=, a target that stops"),
    "v25_account_worst": (worst_strategy, worst_frame, "design 0037's account rules (IR 25): stop entries with "
                          "fill-bar brackets on wide bars, path=\"worst\", a tight daily loss and an intraday trail"),
    "v25_account_cases": (cases_strategy, cases_frame, "design 0037's account rules (IR 25): staged cases on UTC "
                          "days: an intraday peak past the lock, a target met with a position open, a reversal's "
                          "closing leg breaching at a gap, a borrow breach at a day's last close flattened after "
                          "the roll"),
}


def columns(name):
    make, data, _ = GOLDENS[name]
    s, df = make(), data()
    return s, df, [a for _, a in _inputs(s, df)]


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    from weir import engine_py
    for name, (_, _, what) in GOLDENS.items():
        s, _, cols = columns(name)
        prog = engine_py.PyProgram(s.ir, s.program_text)
        path = os.path.join(golden_dir, name)
        with open(path + ".weir-ir", "w") as f:
            f.write(f"# {what}\n")
            f.write(s.saved_ir())
        out = np.asarray(prog.batch(cols))
        with open(path + ".golden", "w") as f:
            f.write(f"# Expected output of {name}.weir-ir, written once by Weir's Python reference engine (the Rust "
                    "engine agreed).\n" + HEADER +
                    "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                    "Outputs match bit for bit, NaNs included.\n")
            for i in range(len(cols[0])):
                f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
