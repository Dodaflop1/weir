"""The bull flag under four cost models (design 0039, phase 2, §9).

    python ../bull-flag/fetch_data.py   # once: the bull-flag study's Yahoo bars (git-ignored, about 75 minutes)
    python costs.py                     # prints the report and writes results.txt

The bull-flag study (case-studies/bull-flag/) is read, never changed: its files are hashed by the live shadow
run, and its pre-registered rules can't change mid-run. This file loads its `study.py` and its data and reruns
the headline pattern on both timeframes with four cost rows:

1. the study's `commission_per_unit=0.01`: a cent a share charged as a fee;
2. `slippage=0.01`: the same cent, now moving the fill price, so the stops, targets and R see it;
3. `slippage_pct=0.2`, beside the study's `commission_pct=0.2` stand-in for it (3b);
4. an open-heavy timetable on top of row 2: three cents a share for 09:30-09:45 New York time, two until 10:30,
   then one. **These numbers are illustrative**, not measured: real ones come from design 0031's reconciliation of
   live fills.

Every fill is priced at its bar's start (design 0039, D5): the study's bars are stamped at their start, on a
shared New York clock. For each row the report gives the trades and how many enter in each window, the average
and median R after costs, the Sharpe with both of the study's intervals (its formula's and the bootstrap over
days), and the change against row 1. The real-data run needs the study's data on the owner's machine; nothing is
bought. The tests run on synthetic candles (tests/test_costs_over_time.py).
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FLAG_DIR = os.path.join(HERE, "..", "bull-flag")
for p in (os.path.join(HERE, "..", "..", "python"),):
    if p not in sys.path:
        sys.path.insert(0, p)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _flag_study():
    """The bull-flag study's `study.py`, loaded under its own name (every case study has a study.py), read-only."""
    if "bull_flag_study" in sys.modules:
        return sys.modules["bull_flag_study"]
    spec = importlib.util.spec_from_file_location("bull_flag_study", os.path.join(FLAG_DIR, "study.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bull_flag_study"] = mod
    spec.loader.exec_module(mod)
    return mod


FS = _flag_study()

from weir import Costs, Orders, Price, Ratio, Time, Volume, by_time, percent_of_equity, strategy, where  # noqa: E402

# illustrative opening-window slippage, dollars a share, New York time (design 0039, §9: until 0031 measures it)
WINDOWS = (("09:30", "09:45", 0.03), ("09:45", "10:30", 0.02))
OPEN_HEAVY = by_time(list(WINDOWS), default=0.01, tz=FS.TZ)
ROWS = {
    "1 commission 1c/sh": Costs(commission_per_unit=0.01),
    "2 slippage 1c/sh": Costs(slippage=0.01),
    "3 slippage 0.2%": Costs(slippage_pct=0.2),
    "3b commission 0.2%": Costs(commission_pct=0.2),
    "4 open-heavy (illustrative)": Costs(slippage=OPEN_HEAVY),
}
VARIANT = "pattern"  # the headline variant


def make_strategy(n: int, costs: Costs, variant: str = VARIANT):
    """The study's strategy (its `_orders`: pattern, filter, stop, target, room), with `costs`."""
    @strategy(size=percent_of_equity(100), costs=costs, capital=FS.SLEEVE * n, sleeves=n)
    def bull_flag(t: Time, open: Price, high: Price, low: Price, close: Price, volume: Volume, prev_close: Price,
                  base_vol: Volume, ctl_stop: Ratio) -> Orders:
        b, f, target, stop, room, setup = FS._orders(t, open, high, low, close, volume, prev_close, base_vol,
                                                     ctl_stop, variant)
        return Orders(entry=where(setup & f["ok"] & room, 1.0, 0.0), stop=stop, target=target, frozen=True)

    return bull_flag


def backtest(long: pd.DataFrame, costs: Costs, engine: str = "auto", variant: str = VARIANT):
    """The strategy over the study's stacked stock-days (each closed at its last bar, `_delist`)."""
    n = long.index.get_level_values("instrument").nunique()
    strat = make_strategy(n, costs, variant)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = strat.backtest(long[FS.INPUTS], engine=engine, **{strat.DELIST_INPUT: FS.delist_flags(long)})
    backtest.warnings.update(str(w.message)[:200] for w in caught if str(w.message)[:1] == "W")
    return res


backtest.warnings = set()


def window_of(times_utc) -> np.ndarray:
    """Each timestamp's window: 0-based index into WINDOWS by New York time of day, -1 outside them."""
    t = pd.DatetimeIndex(times_utc).tz_convert(FS.TZ)
    minute = t.hour * 60 + t.minute
    out = np.full(len(t), -1)
    for k, (a, b, _) in enumerate(WINDOWS):
        lo, hi = (int(x[:2]) * 60 + int(x[3:]) for x in (a, b))
        out[(minute >= lo) & (minute < hi)] = k
    return out


def by_window(trades: pd.DataFrame) -> dict:
    """Trades, average and median R, entering in each window and after them."""
    w = window_of(trades["entry_time"]) if len(trades) else np.zeros(0, dtype=int)
    out = {}
    for k, name in [(j, f"{a}-{b}") for j, (a, b, _) in enumerate(WINDOWS)] + [(-1, "later")]:
        part = trades[w == k] if len(trades) else trades
        out[name] = {"trades": len(part), "avg_R": float(np.nanmean(part["R"])) if len(part) else math.nan,
                     "med_R": float(np.nanmedian(part["R"])) if len(part) else math.nan}
    return out


def row_report(long: pd.DataFrame, all_days, costs: Costs, setups: int, engine: str = "auto") -> dict:
    s = FS.summarize(backtest(long, costs, engine), long, all_days, setups)
    return {"stats": s["stats"], "trades": s["trades"], "windows": by_window(s["trades"])}


def change(a: dict, b: dict) -> str:
    """Row `b` against row `a`: the average R and the Sharpe."""
    return (f"avg R {b['avg_R'] - a['avg_R']:+.3f}, median R {b['med_R'] - a['med_R']:+.3f}, "
            f"Sharpe {b['sharpe'] - a['sharpe']:+.2f}")


# =============================================================================
# Report
# =============================================================================
def main() -> None:
    import io

    class Tee(io.TextIOBase):
        def __init__(self, stream):
            self.stream, self.buf = stream, io.StringIO()

        def write(self, s):
            self.stream.write(s)
            self.buf.write(s)
            return len(s)

    tee = Tee(sys.stdout)
    say = lambda s="": print(s, file=tee, flush=True)  # noqa: E731
    t0 = time.time()
    b5 = FS.load("5m")
    splits = FS.Splits.load(os.path.join(FS.DATA, "splits.csv"))
    ses = FS.Sessions(b5, splits)
    say("THE BULL FLAG UNDER FOUR COST MODELS (design 0039, phase 2), on the bull-flag study's data")
    say("   row 4's opening-window costs are ILLUSTRATIVE, not measured: "
        + ", ".join(f"{a}-{b} ${v:.2f}" for a, b, v in WINDOWS) + ", then $0.01 a share (New York time)")
    for tf, minutes in FS.TIMEFRAMES.items():
        bars = b5 if tf == "5m" else FS.load("1m")
        first = None
        if tf == "1m":
            _, _, d = FS.ny(bars.index.get_level_values(0))
            first = sorted(set(d))[1]
        long, _ = FS.eligible_panel(FS.stock_days(bars, minutes, ses, first_day=first))
        days = sorted({pd.Timestamp(x) for x in FS.ny(bars.index.get_level_values(0))[2]})
        days = [d for d in days if d.date() >= first] if tf == "1m" else days[FS.RVOL_DAYS:]
        all_days = pd.DatetimeIndex(days)
        setups = int(FS.make_scanner(VARIANT).backtest(long[FS.INPUTS])["setup"].fillna(0).sum())
        say(f"\n=== {tf} bars: {all_days[0]:%Y-%m-%d} to {all_days[-1]:%Y-%m-%d}, {len(all_days)} trading days, "
            f"{long.index.get_level_values('instrument').nunique():,} eligible stock-days, {setups} setups ===")
        first_row = None
        for name, costs in ROWS.items():
            r = row_report(long, all_days, costs, setups)
            s = r["stats"]
            say(f"   {name:<30} {FS.fmt(s)}")
            say("      entries by window: " + "; ".join(
                f"{w}: {v['trades']} (avg R {v['avg_R']:+.2f})" for w, v in r["windows"].items()))
            if first_row is None:
                first_row = s
            else:
                say(f"      against row 1: {change(first_row, s)}")
    say(f"\nWeir runtime warnings: {'; '.join(sorted(backtest.warnings)) or 'none'}")
    say(f"\n(total run time {(time.time() - t0) / 60:.0f} min)")
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write(tee.buf.getvalue())


if __name__ == "__main__":
    main()
