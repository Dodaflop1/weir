"""The programs and data of ``tests/golden/v32_scaling*`` (design 0036, phase
5). Imported by the tests (``tests/test_scaling.py``, ``Goldens``), which
check that the golden files still describe them and that the data holds what
§8 asks of them; the files themselves were written once by the Python engine
(``write``) and are never regenerated.

- ``v32_scaling`` (``.golden``): one instrument on a quarter grid, up to four
  entries by buy and sell stops, three target legs, frozen brackets that act
  on the fill bar, a part closed when the open profit fades, lots of 5, account
  rules on the bar's worst path, bars without prices and splits inside trades.
- ``v32_scaling_panel`` (``.panel-golden``): sleeves on five instruments off a
  grid, stop-and-reverse market entries that add once, two legs, percent costs,
  lanes listing late, delisting with a position open, and gaps.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import (Costs, Orders, Price, Ratio, Time, Trade, as_float, from_entry, lag, leg, part, risk, stop,  # noqa: E402
                  units, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.orders import Strategy, delist_flags  # noqa: E402
from weir import panel as _panel  # noqa: E402

from entry_orders_golden_program import _prices  # noqa: E402
from margin_golden_program import HEADER, _hex, _inputs  # noqa: E402
import trade_state_golden_program as before  # noqa: E402

QUARTER = Price(tick=0.25)
ROWS = 400
LANES, PANEL_ROWS = before.LANES, before.PANEL_ROWS


def strategy() -> Strategy:
    def rules(open: QUARTER, high: QUARTER, low: QUARTER, close: QUARTER, sig: Ratio, trade: Trade,
              t: Time) -> Orders:
        level = where(sig > 0.0, as_float(high), as_float(low)) * (1.0 + 0.001 * sig)
        fading = (trade.open_pnl < lag(trade.open_pnl, 2)) & (trade.bars >= 3.0)
        return Orders(entry=sig, entry_type=stop(level), expire=3, exits_on_fill_bar=True, frozen=True,
                      stop=from_entry(-0.03), pyramiding=4, exit=part(where(fading, 0.3, 0.0)),
                      target=[leg(from_entry(0.02), 0.2), leg(from_entry(0.03), 0.4), leg(from_entry(0.06))])
    return Strategy(rules, "v32_scaling", splits=True, capital=8_000.0, size=units(23), lot=5, bar="1h",
                    account_rules=AccountRules(daily_loss=DailyLoss(150.0), calendar="24/7", path="worst",
                                               max_drawdown=MaxDrawdown(4_000.0, trail="intraday", lock_at=None),
                                               max_contracts=60),
                    costs=Costs(commission_pct=0.03, slippage_ticks=1))


def panel_strategy() -> Strategy:
    def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
        return Orders(entry=sig, when_in_position="reverse", stop=from_entry(-0.03), pyramiding=2,
                      target=[leg(from_entry(0.02), 0.5), leg(from_entry(0.05))], size=risk(70.0))
    return Strategy(rules, "v32_scaling_panel", capital=10_000.0 * LANES, sleeves=LANES,
                    costs=Costs(commission_per_unit=0.01, slippage_pct=0.02, half_spread_pct=0.01))


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(3_660)
    o, h, lo, c = _prices(rng, ROWS, tick=0.25)
    nan = np.zeros(ROWS, bool)
    nan[[41, 42, 97, 190, 191, 333]] = True
    for x in (o, h, lo, c):
        x[nan] = np.nan
    split = np.ones(ROWS)
    split[[42, 112, 205, 299]] = 2.0, 0.5, 1.5, 0.5
    o, h, lo, c = (np.round(x / np.cumprod(split) * 4.0) / 4.0 for x in (o, h, lo, c))
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c,
                         "sig": np.where(rng.random(ROWS) < 0.6, np.where(rng.random(ROWS) < 0.75, 1.0, -1.0), 0.0),
                         "_split": split}, index=pd.date_range("2024-03-01", periods=ROWS, freq="1h", tz="UTC", name="t"))


def panel_frame() -> pd.DataFrame:
    df = before.panel_frame()
    rng = np.random.default_rng(3_661)
    return df.assign(sig=np.where(rng.random(len(df)) < 0.35, rng.choice([1.0, 1.0, -1.0], len(df)), 0.0))


def columns():
    s, df = strategy(), frame()
    return s, [a for _, a in _inputs(s, df.assign(t=df.index.as_unit("us").asi8))]


def panel_columns():
    s, df = panel_strategy(), panel_frame()
    g = _panel.grid(_panel.from_long(df, {}))
    flags = delist_flags(g)
    arrays = [_panel.lay_out(g, flags.astype(float) if name == s.DELIST_INPUT else a) for name, a in _inputs(s, df)]
    return s, arrays, g.presence


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the four files with the Python engine."""
    from weir import engine_py
    s, cols = columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    path = os.path.join(golden_dir, "v32_scaling")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's scaling (IR 32): up to four stop entries a position on a quarter grid, across splits, three "
                "target legs, parts, lots and account rules\n")
        f.write(s.saved_ir())
    out = np.asarray(prog.batch(cols))
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v32_scaling.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed).\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(cols[0])):
            f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    s, grids, presence = panel_columns()
    prog = engine_py.PyProgram(s.ir, s.program_text)
    T, N = presence.shape
    cube = prog.batch_panel(grids, presence)   # (outputs, T, N)
    path = os.path.join(golden_dir, "v32_scaling_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0036's scaling (IR 32) with sleeves: stop-and-reverse that adds once, two target legs, percent "
                "costs, on five instruments with late listings, delistings and gaps\n")
        f.write(s.saved_ir())
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v32_scaling_panel.weir-ir on a panel, written once by Weir's Python "
                "reference engine (the Rust engine agreed).\n# Five instruments, one listing late, three delisting, "
                "gaps in each one's rows.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for "
                "bit, NaNs included.\n")
        f.write(f"lanes {N} rows {T}\n")
        for r in range(T):
            for lane in range(N):
                if presence[r, lane]:
                    ins = " ".join(_hex(c[r, lane]) for c in grids)
                    f.write(f"{r} {lane}: {ins} -> " + " ".join(_hex(v) for v in cube[:, r, lane]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
