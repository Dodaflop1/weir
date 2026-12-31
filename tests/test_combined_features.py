"""Features of different designs in one program: what each design's own tests can't see (written for the rehearsal
of the merges after 0.9.0)."""

import os
import sys
import tempfile
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import (Orders, Price, Time, TrainingSet, Weights, lag, portfolio, rolling_mean, strategy,  # noqa: E402
                  training_set, units, where)
from weir.labels import fwd_return  # noqa: E402
from weir.reconcile import SimBroker, reconcile  # noqa: E402


def bars(n=60, seed=1, **more):
    rng = np.random.default_rng(seed)
    c = np.round(100.0 + np.cumsum(rng.normal(size=n)), 2)
    o = np.r_[c[0], c[:-1]]
    t = pd.date_range("2026-01-05", periods=n, freq="D", tz="UTC")
    return pd.DataFrame({"t": t, "open": o, "high": np.maximum(o, c) + 1.0, "low": np.minimum(o, c) - 1.0,
                         "close": c, **more}, index=t)


class ReconcileRefuses(unittest.TestCase):
    """0031 with what later designs add to the account: refused by name, never "a bug in Weir"."""

    def test_cash_dividends(self):
        @strategy(size=units(10), dividends="cash")
        def held(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0))

        log = bars(_split=1.0, _cash=0.0)
        log.iloc[20, -1] = 0.5
        with self.assertRaisesRegex(ValueError, "`held` is paid cash dividends"):
            SimBroker().fills(held, log)

        @portfolio(dividends="cash")
        def pf(t: Time, open: Price, close: Price):
            return Weights(where(close > rolling_mean(close, 5), 0.5, 0.0))

        with self.assertRaisesRegex(ValueError, "`pf` is paid cash dividends"):
            SimBroker().fills(pf, log.assign(symbol="A"))


class TrackedDatasets(unittest.TestCase):
    """0027's ledger and locked holdout with the runs that 0030 and 0031 add."""

    def test_training_frames_and_reconciliations(self):
        @strategy(size=units(10))
        def held(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0))

        @training_set
        def model(t: Time, close: Price):
            return TrainingSet(features={"m": close / lag(close, 3)}, labels={"y": fwd_return(close, 5)})

        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "bars.csv")
            log = bars(300)
            log.to_csv(path, index=False)
            ds = weir.dataset(path, track=True, holdout="2026-09-01", freq="D", periods=365, who="x")
            for data in (ds, ds.frame()):  # the dataset itself, and a plain frame of its rows, are recorded alike
                n = len(ds.ledger.entries())
                got = model.frame(data, bar="1D")
                self.assertLess(got.y.index[-1], pd.Timestamp("2026-09-01", tz="UTC"))
                self.assertEqual(len(ds.ledger.entries()), n + 1)
            with self.assertWarnsRegex(weir.WeirWarning, "W0927: this frame holds rows of bars.csv's locked holdout"):
                model.frame(log, bar="1D")
            n = len(ds.ledger.entries())
            fills = SimBroker().fills(held, log[:200])
            reconcile(held, log[:200], fills)
            self.assertEqual(len(ds.ledger.entries()), n)  # a check of what traded, not a trial


if __name__ == "__main__":
    unittest.main()
