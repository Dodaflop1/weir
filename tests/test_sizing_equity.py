"""LUC-128: `percent_of_equity()` sizes from the account's cash. Once a loss takes
it to 0 or below, a long entry used to come out short (and a short long): the
negative base flipped the side. Now such an entry places nothing, on both
engines and live, like a price at or below 0 (LUC-111)."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Margin, Orders, Price, Ratio, percent_of_equity, strategy  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = float("nan")


def bars():
    """A short at 100 (bar 1), covered at 400 (bar 4): cash 10,000 - 100 * 300 = -20,000. Then a long signal
    (bar 5, filled at bar 6's open) and a short one (bar 8)."""
    px = np.array([100.0, 100.0, 200.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0, 400.0])
    sig = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    out = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    idx = pd.date_range("2024-01-01", periods=len(px), freq="D")
    return pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "sig": sig, "out": out}, index=idx)


def make(margin=None):
    @strategy(size=percent_of_equity(100), margin=margin)
    def flips(open: Price, high: Price, low: Price, close: Price, sig: Ratio, out: Ratio):
        return Orders(entry=sig, exit=out == 1.0)
    return flips


class NegativeEquity(unittest.TestCase):
    def run_engines(self, s):
        df = bars()
        outs = []
        for engine in ENGINES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", weir.WeirWarning)   # W0910: the account is ruined
                res = s.backtest(df, engine=engine)
            outs.append(res)
            live = s.live(engine=engine)
            pos = [live.update(**{c: df[c].iloc[i] for c in df.columns})["position"] for i in range(len(df))]
            self.assertEqual(pos, list(res.bars["position"]), engine)
        for r in outs[1:]:
            self.assertTrue(r.bars.equals(outs[0].bars))
        return outs[0]

    def test_no_entry_once_cash_is_negative(self):
        res = self.run_engines(make())
        b = res.bars
        self.assertEqual(b["position"].iloc[1], -100.0)            # the short, 100% of 10,000 at 100
        self.assertEqual(b["cash"].iloc[3], -20_000.0)             # covered at 400
        self.assertTrue((b["position"].iloc[3:] == 0.0).all())     # the long and the later short place nothing
        self.assertEqual(len(res.trades), 1)

    def test_with_margin_it_already_entered_nothing(self):
        """Margin's initial-margin check already refused this entry before the fix (an account at or below 0
        never enters again, design 0022 D8); kept as a guard. A maintenance of 0 lets the loss run to the exit."""
        res = self.run_engines(make(Margin(initial=1.0, maintenance=0.0, liquidation_fee_pct=0.0)))
        self.assertTrue((res.bars["position"].iloc[3:] == 0.0).all())


if __name__ == "__main__":
    unittest.main()
