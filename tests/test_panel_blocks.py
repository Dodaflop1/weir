"""Design 0032, D4: the Rust engine runs a panel in blocks of 2^18 cells (``BLOCK_CELLS`` in engine/src/panel.rs), and
an ordinary panel backtest keeps every bit where one block ends and the next begins. The other panels in the suite are
smaller than a block, so this one is made larger than it: a signal against the Python engine, which has no blocks, and
a strategy and a portfolio against hashes recorded with the engine as it was before it had them (9557bd8)."""

import hashlib
import os
import re
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402
from weir import Costs, Orders, Price, Ratio, Weights, cs_demean, cs_top, ema, lag, rolling_mean, where  # noqa: E402

BLOCK_CELLS = 1 << 18
LANES, ROWS = 300, 1000
# Never record these again: a change to them is a change to what ordinary backtests compute.
RECORDED = {"strategy": "4130c488ad3eaf658c5f66a2f2b3496b", "portfolio": "3aca0b88bd01c99792373e7c00f67327"}


def draws(n, k):
    """``n`` whole numbers below 2^16, the same on every platform and numpy."""
    x = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(k)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    return ((x ^ (x >> np.uint64(27))) >> np.uint64(40)).astype(np.int64) & 0xFFFF


def panel():
    """Prices on a 1/64 grid from whole-number walks; one bar in 32 is missing, and a few lanes delist."""
    step = draws(LANES * ROWS, 1).reshape(ROWS, LANES) % 65 - 32
    close = 6400 + np.cumsum(step, axis=0)
    close = np.maximum(close, 640) / 64.0
    here = draws(LANES * ROWS, 2).reshape(ROWS, LANES) % 32 != 0
    here[600:, :5] = False
    t, lane = np.nonzero(here)
    c = close[t, lane]
    o = c + (draws(LANES * ROWS, 3).reshape(ROWS, LANES)[t, lane] % 17 - 8) / 64.0
    index = pd.MultiIndex.from_arrays([pd.date_range("2024-01-01", periods=ROWS, freq="h")[t],
                                       np.array([f"N{j:03d}" for j in range(LANES)], dtype=object)[lane]])
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.25, "low": np.minimum(o, c) - 0.25, "close": c},
                        index=index)


@weir.signal
def signal(close: Price) -> Ratio:
    return cs_demean(close / lag(close, 5)) + ema(close, 50) / rolling_mean(close, 20)


@weir.strategy(sleeves=LANES, capital=3_000_000.0, costs=Costs(commission_pct=0.05))
def strategy(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 40)
    return Orders(entry=where(fast > slow, 1.0, -1.0), exit=close < lag(low, 3), stop=weir.from_entry(-0.03))


@weir.portfolio(capital=1_000_000.0, costs=Costs(commission_pct=0.05))
def portfolio(open: Price, close: Price) -> Weights:
    return Weights(where(cs_top(close / lag(close, 20), 20), 0.05, 0.0))


def quiet(prog, df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return prog.backtest(df, **kw)


def digest(prog, df):
    """A hash of the columns the engine wrote."""
    bars = quiet(prog, df, engine="rust").bars
    h = hashlib.sha256()
    for name in prog.output_names:
        h.update(np.ascontiguousarray(bars[name].to_numpy(), dtype="<f8").tobytes())
    return h.hexdigest()[:32]


@unittest.skipUnless(weir.engine() == "rust", "the Python engine has no blocks")
class ShippedBlocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = panel()

    def test_the_panel_crosses_a_block_end(self):
        self.assertGreater(len(self.df), BLOCK_CELLS + 10 * LANES)
        source = os.path.join(ROOT, "engine", "src", "panel.rs")
        if os.path.exists(source):  # not beside an installed wheel
            with open(source, encoding="utf-8") as f:
                shift = re.search(r"const BLOCK_CELLS: usize = 1 << (\d+);", f.read())
            self.assertEqual(1 << int(shift[1]), BLOCK_CELLS, "make this panel cross the new block size too")

    def test_a_signal_equals_the_python_engine(self):
        rust, python = (quiet(signal, self.df, engine=e).to_numpy() for e in ("rust", "python"))
        self.assertEqual(rust.tobytes(), python.tobytes())

    def test_a_strategy_and_a_portfolio_equal_the_engine_without_blocks(self):
        for prog in (strategy, portfolio):
            with self.subTest(prog.name):
                self.assertEqual(digest(prog, self.df), RECORDED[prog.name])

    def test_state_lost_at_the_block_end_would_show(self):
        """The same rows with fresh state from the block's end on: what a block that kept nothing would give."""
        t = self.df.index.get_level_values(0)
        cut = t.searchsorted(t[BLOCK_CELLS], side="right")
        for prog in (signal, strategy, portfolio):
            whole, rest = quiet(prog, self.df, engine="rust"), quiet(prog, self.df.iloc[cut:], engine="rust")
            whole, rest = ((r if prog is signal else r.bars).to_numpy() for r in (whole, rest))
            self.assertNotEqual(whole[cut:].tobytes(), rest.tobytes(), prog.name)


if __name__ == "__main__":
    unittest.main()
