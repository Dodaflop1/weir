"""The programs and data of ``tests/golden/v33_dividends*`` and ``v33_portfolio_dividends*`` (design 0020, phase 4).
Imported by the tests (``tests/test_broker_dividends.py``, ``Goldens``), which check that the golden files still
describe them; the files themselves were written once by the Python engine (``write``) and are never regenerated.

- ``v33_dividends`` (``.golden``): ``v18_splits``' rules and data (one instrument on a cent grid, capacity, splits)
  with cash dividends (flag bit 4), margin and financing: dividends on longs and shorts, on entry, exit and flat
  bars, on a split's bar, on a bar without prices, and on exits' rests.
- ``v33_dividends_panel`` (``.panel-golden``): ``v18_splits_panel``'s rules and data with dividends per instrument.
- ``v33_portfolio_dividends`` (``.golden``, lane ``P0`` alone, and ``.panel-golden``): ``v18_portfolio_splits``'
  long/short portfolio and data with dividends, some on a split's bar.

The data come from integer draws only (prices and dividends in whole cents), so the module gives the same bits on
every platform.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import splits_golden_program as g  # noqa: E402
from weir import Capacity, Costs, Margin, portfolio, units  # noqa: E402
from weir.orders import Strategy  # noqa: E402


def strategy() -> Strategy:
    return Strategy(g._rules, "v33_dividends", size=units(300), costs=Costs(commission_pct=0.02, slippage_ticks=1),
                    capital=6_000.0, capacity=Capacity(0.2, impact=0.01), margin=Margin(0.5, 0.25, liquidation_fee_pct=0.1),
                    borrow_pct=3.0, cash_pct=5.0, dividends="cash")


def panel_strategy() -> Strategy:
    return Strategy(g._rules, "v33_dividends_panel", size=units(300),
                    costs=Costs(commission_pct=0.02, slippage_ticks=1), capital=250_000.0 * g.LANES, sleeves=g.LANES,
                    capacity=Capacity(0.2, impact=0.01), dividends="cash")


pf = portfolio(name="v33_portfolio_dividends", capital=100_000.0, long_only=False, max_gross=1.5, cash_buffer=0.0,
               min_notional=200.0, costs=Costs(commission_per_order=1.0, slippage_ticks=1), dividends="cash")(g.pf.fn)


def with_dividends(df, seed) -> pd.DataFrame:
    """``df`` with ``_cash``: a dividend of 1 to 80 cents on a quarter of the rows, on every other split's bar and on
    each bar without prices."""
    rng = np.random.default_rng(seed)
    pays = rng.random(len(df)) < 0.25
    split = np.flatnonzero(df["_split"].to_numpy() != 1.0)
    pays[split[::2]] = True
    pays |= df["close"].isna().to_numpy()
    return df.assign(_cash=np.where(pays, rng.integers(1, 81, len(df)) / 100.0, 0.0))


def frame() -> pd.DataFrame:
    return with_dividends(g.frame(), 3330)


def panel_frame() -> pd.DataFrame:
    return with_dividends(g.panel_frame(), 3331)


def portfolio_frame() -> pd.DataFrame:
    return with_dividends(g.portfolio_frame(), 3332)


def columns():
    s, df = strategy(), frame()
    return g.columns(s, df)


def portfolio_one():
    """The portfolio's ``.golden``: lane P0 alone, delisting on its last bar."""
    df = portfolio_frame().xs("P0", level=1)
    df = df.assign(_delist=0.0)
    df.iloc[-1, df.columns.get_loc("_delist")] = 1.0
    return g.columns(pf, df)


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    import warnings
    warnings.simplefilter("ignore")
    s, cols = columns()
    g._write_one(os.path.join(golden_dir, "v33_dividends"), s.saved_ir(), s, cols,
                 "# design 0020's broker paid cash dividends (IR 33, flag bit 4) across splits, with capacity, margin "
                 "and financing, on a cent grid\n",
                 "Dividends on longs, shorts, entry, exit and flat bars, on splits' bars and on bars without prices.")
    p = panel_strategy()
    _, grids, presence = g.panel_columns(p, panel_frame())
    path = os.path.join(golden_dir, "v33_dividends_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0020's broker paid cash dividends (IR 33, flag bit 4) with sleeves and capacity, on a cent "
                "grid\n")
        f.write(p.saved_ir())
    g._write_panel(path, p, grids, presence, "Four instruments, one listing late, one delisting, each with its "
                   "own splits and dividends.")
    _, cols = portfolio_one()
    path = os.path.join(golden_dir, "v33_portfolio_dividends")
    g._write_one(path, pf.saved_ir(), pf, cols,
                 "# design 0020's portfolio paid cash dividends (IR 33, flag bit 4) across splits: lots, a cent grid\n",
                 "Lane P0 alone, delisting on its last bar.")
    _, grids, presence = g.panel_columns(pf, portfolio_frame())
    g._write_panel(path, pf, grids, presence, "Five instruments with lots of 1, 5 and 0.5 and fractional units, "
                   "one listing late, one delisting, each with its own splits and dividends.")


if __name__ == "__main__":  # pragma: no cover
    write(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "golden"))
