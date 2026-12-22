"""LUC-173: prices at or below 0 in a portfolio.

- An account whose equity is exactly 0 while it holds units (a book whose only instrument closes at 0, or a gain and
  a loss that cancel): the drifted ``weight`` divides by it. Python raised ``ZeroDivisionError``, in a backtest and,
  after the portfolio's state had changed, in live; the Rust engine carries on. Both now carry on: the weight is what
  IEEE division gives, the account is stopped and what it holds is closed at the next open.
"""

import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_portfolio import quiet  # noqa: E402
from weir import Price, Ratio, Weights, portfolio  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
DAYS = pd.date_range("2024-01-01", periods=5, freq="D")


def book(**kw):
    @portfolio(name="book", capital=100_000.0, cash_buffer=0.0, **kw)
    def pf(open: Price, close: Price, w: Ratio) -> Weights:
        return Weights(w)
    return pf


def panel(**lanes):
    """``name=(closes, weights)`` or ``name=(closes, weights, opens)``, one value a day; opens are 10 by default."""
    out = {}
    for name, (c, w, *o) in lanes.items():
        n = len(c)
        out[name] = pd.DataFrame({"open": o[0] if o else [10.0] * n, "close": c, "w": w}, index=DAYS[:n], dtype=float)
    return pd.concat(out, names=["instrument", "time"]).swaplevel().sort_index()


def live(pf, df, engine, restore=None):
    """The portfolio fed one cross-section at a time: each step's values and account, as one list."""
    lv = pf.live(universe=list(df.index.unique(1)), engine=engine)
    out = []
    for i, (t, g) in enumerate(df.groupby(level=0, sort=True)):
        if restore is not None:
            lv = weir.load_state(pf, lv.state_bytes(), engine=restore[i % len(restore)])
        step = quiet(lv.update, t, {name: dict(row) for (_, name), row in g.iterrows()})
        out.append({name: {**v, **step.account} for name, v in step.values.items()})
    return out


class EquityOfZero(unittest.TestCase):
    CASES = {
        "one instrument at 0": (book(), panel(A=([10, 10, 0, 0, 10], [1] * 5))),
        "a gain and a loss that cancel": (book(long_only=False, max_gross=2.0),
                                          panel(A=([10, 10, 5, 5, 5], [1] * 5), B=([10, 10, 15, 15, 15], [-1] * 5))),
    }

    def test_both_engines_carry_on_and_live_is_the_backtest(self):
        for name, (pf, df) in self.CASES.items():
            ref = None
            for engine in ENGINES:
                with self.subTest(name, engine=engine):
                    bars = quiet(pf.backtest, df, engine=engine).bars
                    a = bars.xs("A", level=1)
                    self.assertEqual(a["equity"].tolist()[:3], [100_000.0, 100_000.0, 0.0])
                    self.assertEqual(a["stopped"].tolist(), [0.0, 0.0, 1.0, 1.0, 1.0])
                    self.assertEqual(a["units"].tolist(), [0.0, 10_000.0, 10_000.0, 0.0, 0.0])
                    w = a["weight"].iloc[2]
                    self.assertTrue(math.isnan(w) if name == "one instrument at 0" else w == math.inf, w)
                    if ref is None:
                        ref = bars
                    for c in bars.columns:
                        self.assertTrue(same(bars[c].to_numpy(), ref[c].to_numpy()), c)
                    for t, step in zip(DAYS, live(pf, df, engine)):
                        for inst, values in step.items():
                            for c, v in values.items():
                                self.assertTrue(same(np.array([v]), bars.loc[(t, inst), [c]].to_numpy()), (t, inst, c))


if __name__ == "__main__":
    unittest.main()
