"""Features of different designs in one program: what each design's own tests can't see (written for the rehearsal
of the merges after 0.9.0)."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import weir  # noqa: E402
from test_broker_dividends import ENGINES, quiet, same  # noqa: E402
from weir import Orders, Price, Time, Weights, portfolio, rolling_mean, strategy, units, where  # noqa: E402
from weir.orders import Strategy  # noqa: E402
from weir.reconcile import SimBroker  # noqa: E402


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


class DividendsOnTheOrderLayer(unittest.TestCase):
    """0020's phase 4 with 0021's volume cap."""

    def test_an_exit_cut_by_the_volume_cap_takes_its_share(self):
        """What is left of the trade keeps the dividends of the shares still held."""
        n = 9
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0, "_split": 1.0,
                           "_cash": 0.0}, index=pd.date_range("2026-01-05", periods=n, freq="D", tz="UTC"))
        df.iloc[3, -1] = 0.5
        df.iloc[4:6, 4] = [30.0, 20.0]  # each cuts the next bar's open: of 100 shares 30 are sold, then 20, then 50

        for side, paid in ((1.0, 50.0), (-1.0, -50.0)):
            def rules(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume):
                k = weir.cumsum(close / close)
                return Orders(entry=where(k == 1.0, side, 0.0), exit=k == 5.0)

            s = Strategy(rules, "cut", capacity=weir.Capacity(1.0), size=units(100), dividends="cash", capital=1e5)
            with self.subTest(side=side):
                r = [quiet(s.backtest, df, engine=e) for e in ENGINES]
                self.assertTrue(same(r[0].bars.to_numpy(dtype=float), r[-1].bars.to_numpy(dtype=float)))
                self.assertEqual((r[0].trades["pnl"].tolist(), r[0].trades["dividends"].tolist()), ([paid], [paid]))
                sold = r[0].bars["trade_pnl"].dropna()
                np.testing.assert_allclose(sold[sold != 0.0], [paid * x for x in (0.3, 0.2, 0.5)], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
