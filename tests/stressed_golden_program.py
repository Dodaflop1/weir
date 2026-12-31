"""The programs and data of ``tests/golden/v29_*`` (IR 29: design 0026's delay and worst fill). Imported by
``tests/test_stressed_broker.py``, which checks that the golden files still describe them; the files themselves were
written by the Python engine (``write``) before the design was merged, and are never regenerated after it.

- ``v29_delay`` (``.golden``): one instrument on a cent grid, every order three bars late: stop-limit entries that
  expire or are cancelled, a trailing stop with an activation level, targets, a breakeven that moves the stop with an
  offset, brackets on the entry's bar, exits, market-on-close exits (not late); six splits, orders waiting across each,
  one on a bar without prices.
- ``v29_delay_panel`` (``.panel-golden``): stop-and-reverse rules with sleeves on four instruments, two bars late, one
  listing late, one delisting with a position open (its close isn't late), gaps, each instrument's own splits.
- ``v29_worst_fill`` (``.golden``): one instrument on a cent grid that fills at the worst price, with capacity: stop
  entries, brackets on the entry's bar, rests carried to later opens, market-on-close exits. ``save()`` refuses such a
  program, so its file is written from the same text without it.

The data are ``splits_golden_program``'s: integer draws only (prices in whole cents), so the module gives the same bits
on every platform."""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import splits_golden_program as sg  # noqa: E402
from weir import (Bool, Breakeven, Capacity, Costs, Orders, Price, Ratio, Volume, from_entry, lag, stop,  # noqa: E402
                  stop_limit, trail, units)
from weir.compiler import STRESSED_IR_VERSION  # noqa: E402
from weir.orders import Strategy  # noqa: E402

CENT = sg.CENT


def _late(open: CENT, high: CENT, low: CENT, close: CENT, sig: Ratio, trig: CENT, lim: CENT, dist: CENT, act: CENT,
          tgt: CENT, be: CENT, out: Bool, drop: Bool, moc: Bool) -> Orders:
    return Orders(entry=sig, exit=out, entry_type=stop_limit(trig, lim), expire=4, cancel=drop,
                  stop=trail(dist, activate=act), target=tgt, breakeven=Breakeven(be, offset=from_entry(0.005)),
                  exits_on_fill_bar=True, exit_on_close=lag(moc, 1))


def _reversing(open: CENT, high: CENT, low: CENT, close: CENT, sig: Ratio, sl: CENT) -> Orders:
    return Orders(entry=sig, stop=sl, target=from_entry(0.04), when_in_position="reverse")


def _worst(open: CENT, high: CENT, low: CENT, close: CENT, volume: Volume, sig: Ratio, trig: CENT, sl: CENT, tgt: CENT,
           out: Bool, moc: Bool) -> Orders:
    return Orders(entry=sig, exit=out, entry_type=stop(trig), stop=sl, target=tgt, exits_on_fill_bar=True,
                  exit_on_close=lag(moc, 1))


def strategy() -> Strategy:
    return Strategy(_late, "v29_delay", size=units(100), costs=Costs(commission_pct=0.02, slippage_ticks=1),
                    capital=1_000_000.0, splits=True)._stressed(delay=3)


def panel_strategy() -> Strategy:
    return Strategy(_reversing, "v29_delay_panel", size=units(100), costs=Costs(commission_pct=0.02),
                    capital=100_000.0 * sg.LANES, sleeves=sg.LANES, splits=True)._stressed(delay=2)


def worst_strategy() -> Strategy:
    return Strategy(_worst, "v29_worst_fill", size=units(300), costs=Costs(commission_pct=0.02, slippage_ticks=1),
                    capital=1_000_000.0, capacity=Capacity(0.2, impact=0.01))._stressed(worst_fill=True)


def _levels(df, seed) -> pd.DataFrame:
    """More order columns, in whole cents around the close."""
    rng = np.random.default_rng(seed)
    n = len(df)
    cents = np.round(df["close"].to_numpy() * 100.0)
    side = np.where(df["sig"].to_numpy() < 0, -1.0, 1.0)
    at = lambda lo, hi: (cents + side * rng.integers(lo, hi, n)) / 100.0  # noqa: E731
    df = df.assign(trig=at(-20, 40), dist=rng.integers(20, 90, n) / 100.0, act=at(0, 60), tgt=at(60, 200), be=at(20, 90),
                   out=(rng.random(n) < 0.05).astype(float), drop=(rng.random(n) < 0.1).astype(float))
    lim = np.round(df["trig"].to_numpy() * 100.0) + side * rng.integers(0, 40, n)
    return df.assign(lim=lim / 100.0)


def frame() -> pd.DataFrame:
    df = sg.frame()
    rng = np.random.default_rng(2901)
    return _levels(df.assign(sig=np.where(rng.random(len(df)) < 0.4, rng.choice([-1.0, 1.0], len(df)), 0.0)), 2902)


def worst_frame() -> pd.DataFrame:
    rng = np.random.default_rng(2903)
    df = pd.DataFrame(sg._lane(rng, sg.ROWS, 0), index=pd.date_range("2024-03-01", periods=sg.ROWS, freq="1h", tz="UTC"))
    sig = np.where(rng.random(len(df)) < 0.4, rng.choice([-1.0, 1.0], len(df)), 0.0)
    return _levels(df.assign(sig=sig).drop(columns="_split"), 2904)


def saved_text(prog) -> str:
    """What ``save()`` would write (it refuses the worst fill, design 0026, D6)."""
    return prog._saved_text(STRESSED_IR_VERSION) if prog._worst_fill else prog.saved_ir()


def columns():
    return sg.columns(strategy(), frame())


def worst_columns():
    return sg.columns(worst_strategy(), worst_frame())


def panel_columns():
    return sg.panel_columns(panel_strategy(), sg.panel_frame())


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    import warnings
    warnings.simplefilter("ignore")
    s, cols = columns()
    sg._write_one(os.path.join(golden_dir, s.name), saved_text(s), s, cols,
                  "# design 0026's delay (IR 29, flag bit 6) with splits, entry orders and trade management, on a cent grid\n",
                  "Every order three bars late, six splits, one on a bar without prices.")
    s, cols = worst_columns()
    sg._write_one(os.path.join(golden_dir, s.name), saved_text(s), s, cols,
                  "# design 0026's worst fill (IR 29, flag bit 5) with capacity and entry orders, on a cent grid\n",
                  "Stop entries, fill-bar brackets, rests carried to later opens.")
    p, grids, presence = panel_columns()
    path = os.path.join(golden_dir, p.name)
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0026's delay (IR 29, flag bit 6) with sleeves and splits, on a cent grid\n")
        f.write(saved_text(p))
    sg._write_panel(path, p, grids, presence, "Four instruments two bars late, one listing late, one delisting.")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
