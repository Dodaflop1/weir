"""Features of different designs in one program: what each design's own tests can't see (written for the rehearsal
of the merges after 0.9.0)."""

import functools
import os
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_scaling as sc  # noqa: E402
import test_trade_state as ts  # noqa: E402
import weir  # noqa: E402
from test_broker_dividends import ENGINES, quiet, same, swept, with_dividends  # noqa: E402
from weir import (Orders, Price, Time, TrainingSet, Weights, lag, portfolio, rolling_mean, strategy,  # noqa: E402
                  training_set, units, where)
from weir import Category, Ratio, from_entry, leg  # noqa: E402
from weir import fragility  # noqa: E402
from weir.labels import fwd_return  # noqa: E402
from weir.orders import Strategy  # noqa: E402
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


    def test_scaling(self):
        @strategy(size=units(10))
        def legs(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0), stop=from_entry(-0.05),
                          target=[leg(from_entry(0.01), 0.5), leg(from_entry(0.02))])

        with self.assertRaisesRegex(ValueError, "`legs` adds to its trades or closes them in parts"):
            SimBroker().fills(legs, bars())

    def test_what_an_entry_asks_for_with_the_rules_size(self):
        """``requested`` of an entry that neither side filled, sized in ``Orders(size=)`` (0036, D4)."""
        def rules(**more):
            def f(t: Time, open: Price, high: Price, low: Price, close: Price):
                return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 3),
                              entry_type=weir.limit(close * 0.985), expire=2, **more)
            return f

        def series(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 3),
                          entry_type=weir.limit(close * 0.985), expire=2, size=units(where(close > 100.0, 10.0, 20.0)))

        for s, asked in ((Strategy(rules(), "s", size=units(10)), {10.0}),
                         (Strategy(rules(size=units(10)), "s"), {10.0}),
                         (Strategy(rules(size=weir.notional(5000)), "s"), {None}), (Strategy(series, "s"), {None})):
            o = quiet(reconcile, s, bars(), SimBroker().fills(s, bars())).orders
            missed = o[(o["reason"] == "entry") & (o["status"] == "both_missed")]["requested"]
            self.assertGreaterEqual(len(missed), 2)
            self.assertEqual({None if np.isnan(x) else x for x in missed}, asked)

    def test_the_fragility_stresses(self):
        """0026: a delayed strategy's orders reconcile; the worst fill is a bound, not a price to compare with."""
        @strategy(size=units(10))
        def turns(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0), stop=from_entry(-0.02),
                          exit=lag(close, 4) > close)

        df, late = bars(), turns._stressed(delay=2)
        self.assertGreater(len(reconcile(late, df, SimBroker().fills(late, df)).orders), 5)
        with self.assertRaisesRegex(ValueError, "`turns` fills at the bar's worst price"):
            SimBroker().fills(turns._stressed(worst_fill=True), df)


def dividend_cases():
    """0036's random strategies (sizes, lots, rules that read the trade, adds, parts and legs), paid 0020's dividends."""
    for module, base, seeds in ((sc, 7_000, range(48)), (ts, 5_000, range(24))):
        for seed in seeds:
            sp = module.draw(base + seed)
            with mock.patch.object(ts, "Strategy", functools.partial(Strategy, dividends="cash")):
                s = ts.build(sp, "read" if seed % 3 else "none")
            rng = np.random.default_rng(seed)
            df = ts.frame(np.random.default_rng(base + seed + 7), 260, sp)
            df.index = pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC")
            df = with_dividends(ts.with_time(s, df if "_split" in df else df.assign(_split=1.0)), rng)
            yield (module.__name__, seed), sp, s, df


class DividendsOnTheOrderLayer(unittest.TestCase):
    """0020's phase 4 with 0036's phases 3 to 5: neither design's text says how they meet."""

    def test_engines_tables_and_states(self):
        paid = parts = 0
        for label, sp, s, df in dividend_cases():
            with self.subTest(label):
                out = [quiet(s.backtest, df, engine=e) for e in ENGINES]
                for r in out[1:]:
                    self.assertTrue(same(r.bars.to_numpy(dtype=float), out[0].bars.to_numpy(dtype=float)))
                r, t = out[-1], out[-1].trades
                r.costs()
                self.assertEqual(len(quiet(r.excursions, df)), len(t))
                self.assertEqual(int(swept(s, df)["trades"]), len(t))
                paid += int((t["dividends"] != 0.0).sum())
                # closed trades' P&L is the change of the cash while flat, their dividends in it
                b = r.bars
                pnl = sum(b[c].fillna(0.0) for c in b if c == "trade_pnl" or c.startswith("exit") and c.endswith("_pnl"))
                flat = (b["position"] == 0.0).to_numpy()
                if sp["block"] != "financing":
                    np.testing.assert_allclose(b["cash"][flat], s.capital + pnl.cumsum()[flat], atol=1e-6)
                if "entries" in t:
                    parts += int(((t["exit_fills"] > 1) & (t["dividends"] != 0.0)).sum())
                    if sp["block"] not in ("financing", "split"):  # what no entry owns (0036, D13) is left out of these
                        pieces = r.trades_by_entry().groupby("trade")["pnl"].sum()
                        np.testing.assert_allclose(pieces + t["dividends"], t["pnl"], atol=1e-6)
                for k in (97, 180):
                    states = []
                    for a, z in zip(ENGINES, reversed(ENGINES)):
                        live = s.live(engine=a)
                        quiet(live.warmup, df.iloc[:k])
                        states.append(live.state_bytes())
                        rest = quiet(weir.load_state(s, states[-1], engine=z).warmup, df.iloc[k:])
                        self.assertTrue(same(sc.matrix(rest), sc.matrix(r)[k:]))
                    self.assertEqual(states[0], states[-1])
        self.assertGreater(min(paid, parts), 100, (paid, parts))

    def test_the_dividends_count_the_rules_point_value(self):
        """``trades.dividends`` with a size given in ``Orders(size=)``, as with one in the decorator: alone, in a panel
        and in parts."""
        n = 8
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "_split": 1.0, "_cash": 0.0},
                          index=pd.date_range("2026-01-05", periods=n, freq="D", tz="UTC"))
        df.iloc[3, -1] = 0.5
        panel = pd.concat({k: df for k in "AB"}, names=["symbol", "t"]).swaplevel().sort_index()
        size = weir.contracts(2, point_value=50)

        def rules(more, parts):
            def f(open: Price, high: Price, low: Price, close: Price):
                k = weir.cumsum(close / close)
                out = where(k == 5.0, 0.5, where(k == 6.0, 1.0, 0.0))
                return Orders(entry=where(k == 1.0, 1.0, 0.0), exit=weir.part(out) if parts else k == 5.0, **more)
            return f

        for parts in (False, True):
            for sleeves, data in ((None, df), (2, panel)):
                kw = dict(capital=1e5, dividends="cash", **({} if sleeves is None else {"sleeves": sleeves}))
                for s in (Strategy(rules({}, parts), "s", size=size, **kw), Strategy(rules({"size": size}, parts), "s", **kw)):
                    t = quiet(s.backtest, data).trades
                    self.assertEqual(t["dividends"].tolist(), [50.0] * (sleeves or 1))
                    self.assertEqual(t["pnl"].tolist(), [50.0] * (sleeves or 1))

    def test_the_trade_reads_its_dividends(self):
        """``trade.open_pnl`` has the dividends paid, so on every bar the closed P&L and it are the equity's change."""
        for label, sp, s, df in dividend_cases():
            if sp["block"] == "financing" or not any(n.op == "trade" for n in s.ir.nodes) or "scale" in sp:
                continue
            with self.subTest(label):
                f = ts.trade_fields(s, df)
                b = quiet(s.backtest, df, engine="python").bars
                held = (b["position"] != 0.0) & f["open_pnl"].notna().to_numpy()
                closed = sum(b[c].fillna(0.0) for c in b if c == "trade_pnl" or c.startswith("exit") and c.endswith("_pnl"))
                got = s.capital + closed.cumsum()[held] + f["open_pnl"].to_numpy()[held.to_numpy()]
                np.testing.assert_allclose(got, b["equity"][held], atol=1e-6)

    def test_an_exit_cut_by_the_volume_cap_takes_its_share(self):
        """As a ``part()`` or a leg: what is left of the trade keeps the dividends of the shares still held."""
        n = 9
        df = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000.0, "_split": 1.0,
                           "_cash": 0.0}, index=pd.date_range("2026-01-05", periods=n, freq="D", tz="UTC"))
        df.iloc[3, -1] = 0.5
        df.iloc[4:6, 4] = [30.0, 20.0]  # each cuts the next bar's open: of 100 shares 30 are sold, then 20, then 50

        def rules(parts):
            def f(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, trade: weir.Trade):
                k = weir.cumsum(close / close)
                out = k == 5.0
                if parts:
                    out = weir.part(where(k == 5.0, 0.3, where(k == 6.0, 2.0 / 7.0, where(k == 7.0, 1.0, 0.0))))
                return Orders(entry=where((k == 1.0) & ~trade.in_position, 1.0, 0.0), exit=out)
            return f

        def read(s):
            f = ts.trade_fields(s, df)["open_pnl"].to_numpy()
            r = [quiet(s.backtest, df, engine=e) for e in ENGINES]
            self.assertTrue(same(r[0].bars.to_numpy(dtype=float), r[-1].bars.to_numpy(dtype=float)))
            self.assertEqual((r[0].trades["pnl"].tolist(), r[0].trades["dividends"].tolist()), ([50.0], [50.0]))
            b = r[0].bars
            return f, [b[c].dropna().tolist() for c in ("exit_pnl", "trade_pnl") if c in b]

        kw = dict(size=units(100), dividends="cash", capital=1e5)
        cut, a = read(Strategy(rules(False), "cut", capacity=weir.Capacity(1.0), **kw))
        part, b = read(Strategy(rules(True), "part", **kw))
        np.testing.assert_allclose(cut, [np.nan, 0, 0, 50, 50, 35, 25, np.nan, np.nan], atol=1e-9)
        np.testing.assert_allclose(cut, part, atol=1e-9)
        np.testing.assert_allclose(a, b, atol=1e-9)

    def test_a_cut_exit_of_rules_that_dont_read_the_trade(self):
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


# The strategies of StressesOfTheOrderLayer.test_the_rest_is_refused, at the module's top level: a worker that is spawned
# (Windows, macOS) imports them.
@strategy(size=units(100), lot=5)
def late_lot(t: Time, open: Price, high: Price, low: Price, close: Price):
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1))


@strategy(size=units(100), size_at="decision")
def late_decision(t: Time, open: Price, high: Price, low: Price, close: Price):
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1))


@strategy(size=units(100))
def late_adds(t: Time, open: Price, high: Price, low: Price, close: Price):
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=close < lag(close, 1), pyramiding=2)


@strategy(size=units(100))
def late_trade(t: Time, open: Price, high: Price, low: Price, close: Price, trade: weir.Trade):
    return Orders(entry=where(close > lag(close, 1), 1.0, 0.0), exit=trade.bars > 3.0)


class StressesOfTheOrderLayer(unittest.TestCase):
    """0026's delay and worst fill on 0020's and 0036's brokers."""

    def test_dividends_under_every_stress(self):
        """A dividend is the market's, not an order: it is paid on the shares held when it comes, whatever the delay."""
        df = bars(80, seed=3)
        cash = pd.DataFrame({"effective": df.index[8::6], "kind": "dividend", "value": 0.4})
        for how in ({"delay": 1}, {"delay": 3}, {"worst_fill": True}, {"delay": 2, "worst_fill": True, "costs_x": 2}):
            @strategy(size=weir.units(100), costs=weir.Costs(commission_pct=0.02), capital=100_000, dividends="cash")
            def paid(t: Time, open: Price, high: Price, low: Price, close: Price):
                up = close > rolling_mean(close, 5)
                return Orders(entry=where(up, 1.0, -1.0), exit=lag(close, 4) > close, stop=from_entry(-0.08))
            with self.subTest(how=how):
                late = paid._stressed(**how)
                self.assertTrue(late.ir.to_text().startswith("weir-ir 33\n"))
                got = [late.backtest(df, actions=cash, engine=e) for e in ENGINES]
                pd.testing.assert_frame_equal(got[0].bars, got[1].bars, check_exact=True)
                pd.testing.assert_frame_equal(got[0].trades, got[1].trades, check_exact=True)
                with_cash = got[0].bars
                bare = weir.Strategy(paid.fn, "bare", size=weir.units(100), costs=weir.Costs(commission_pct=0.02),
                                     capital=100_000)._stressed(**how).backtest(df).bars
                np.testing.assert_array_equal(with_cash["position"], bare["position"])
                held = bare["position"].shift(1).fillna(0.0).to_numpy()
                paid_out = np.zeros(len(df))
                paid_out[8::6] = held[8::6] * 0.4
                self.assertGreater(np.count_nonzero(paid_out), 3)
                np.testing.assert_allclose(with_cash["equity"] - bare["equity"], np.cumsum(paid_out), atol=1e-6)
                if not how.get("worst_fill"):
                    self.assertEqual(len(got[0].excursions(df, actions=cash)), len(got[0].trades))

    def test_the_rest_is_refused(self):
        """REHEARSAL: what a late order's size, trade and legs are is a design's to say."""
        for name, s in {"lot": late_lot, "decision": late_decision, "adds": late_adds, "trade": late_trade}.items():
            for how in ({"delay": 1}, {"worst_fill": True}):
                with self.subTest(name, how=how), self.assertRaisesRegex(ValueError, "don't work yet with a size series"):
                    s._stressed(**how)
            with self.subTest(name), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rep = fragility.fragility(s, bars(120, seed=5), control=0, shifts=(), workers=2)
                table = rep.table
                self.assertIn("don't work yet with a size series", table.loc["delay_1", "note"])
                self.assertEqual(table.loc["drop_best_1", "status"], "ran")


class CrossSectionsOfLabels(unittest.TestCase):
    """0030's labels through 0024's operators: a residual forward return is what factor research trains on."""

    def panel(self, n=40, lanes=9):
        rng = np.random.default_rng(4)
        frames = []
        for j in range(lanes):
            f = bars(n if j else n - 9, seed=10 + j).assign(symbol=f"S{j}", sector=1 + j % 2)
            f["size"] = np.round(rng.uniform(1.0, 9.0, len(f)), 3)
            frames.append(f)
        df = pd.concat(frames)
        return df.set_index([df["t"], "symbol"]).sort_index()

    def test_a_residual_return_and_a_bucket(self):
        df = self.panel()

        @training_set
        def model(t: Time, close: Price, size: Ratio, sector: Category):
            fwd = fwd_return(close, 3)
            return TrainingSet(
                features={"mom": weir.cs_winsorize(close / lag(close, 2) - 1.0, 0.1), "size": weir.cs_bucket(size, 3) == 3},
                labels={"resid": weir.cs_residual(fwd, size, absorb=sector), "top": where(weir.cs_bucket(fwd, 3) == 3, 1.0, 0.0),
                        "ranked": weir.cs_rank(fwd, by=weir.cs_bucket(size, 2))})
        got = [model.frame(df, engine=e, bar="1D") for e in ENGINES]
        self.assertEqual([*got[0].X.columns], ["mom", "size"])  # no hidden count among them
        c = df["close"].unstack()
        fwd = (c.shift(-3) / c - 1.0).where(c.notna())
        size, sector = df["size"].unstack(), df["sector"].unstack()
        seen = 0
        for g in got:
            y = g.y["resid"].dropna()
            for day, part in y.groupby(level=0):
                use = fwd.loc[day].dropna().index
                self.assertEqual([*part.index.get_level_values(1)], [*use])
                X = np.c_[size.loc[day, use], sector.loc[day, use] == 1, sector.loc[day, use] == 2].astype(float)
                fit = X @ np.linalg.lstsq(X, fwd.loc[day, use].to_numpy(), rcond=None)[0]
                np.testing.assert_allclose(part, fwd.loc[day, use] - fit, atol=1e-10)
                seen += 1
            top = g.y["top"].dropna().unstack()
            for day in top.index:
                use = fwd.loc[day].dropna()
                rank = use.rank()
                np.testing.assert_array_equal(top.loc[day, use.index], np.ceil(3 * rank / len(use)) == 3)
        self.assertGreater(seen, 40)

    def test_what_a_group_or_a_filter_may_not_be(self):
        for what in ("by", "absorb", "among"):
            def make():
                @training_set
                def leaky(t: Time, close: Price, size: Ratio):
                    fwd = fwd_return(close, 3)
                    key = weir.cs_bucket(fwd, 3) if what != "among" else fwd > 0.0
                    return TrainingSet(features={"f": weir.cs_residual(size, close / lag(close, 1), **{what: key})},
                                       labels={"y": fwd})
            with self.subTest(what), self.assertRaises(weir.WeirError) as e:
                make()
            self.assertEqual({d.code for d in e.exception.diagnostics}, {"W0108"})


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
