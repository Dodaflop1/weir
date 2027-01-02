"""Features of different designs in one program: what each design's own tests can't see (written for the rehearsal
of the merges after 0.9.0)."""

import contextlib
import functools
import glob
import hashlib
import importlib.util
import itertools
import json
import os
import random
import shutil
import sys
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_broker_dividends as dv  # noqa: E402
import test_chunked as tc  # noqa: E402
import test_scaling as sc  # noqa: E402
import test_sizing as sz  # noqa: E402
import test_stressed_broker as sb  # noqa: E402
import test_trade_state as ts  # noqa: E402
import weir  # noqa: E402
from test_broker_dividends import ENGINES, quiet, same, swept, with_dividends  # noqa: E402
from venue_cases import BAR, by_order, events_of, fills_of, panel_bars, steps_of  # noqa: E402
from venue_cases import venue_portfolio, venue_strategy  # noqa: E402
from weir import (Orders, Price, Time, TrainingSet, Weights, lag, portfolio, rolling_mean, signal,  # noqa: E402
                  strategy, training_set, units, where)
from weir import Capacity, Category, Ratio, Trade, Volume, ema, from_entry, leg, notional, part  # noqa: E402
from weir import fragility, lint  # noqa: E402
from weir.account_rules import AccountRules  # noqa: E402
from weir.labels import fwd_return  # noqa: E402
from weir.orders import Strategy  # noqa: E402
from weir.reconcile import SimBroker, read_fills, reconcile  # noqa: E402
from weir.run import CsvBars, Halted, Limits, Refused, Runner, SimExchange, replay  # noqa: E402

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None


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
        """``trades.dividends`` with a size given in ``Orders(size=)``, as with one in the decorator: alone, in a panel,
        in parts and in chunks."""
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
                    for source in (data, weir.chunks([data[:6], data[6:]])):
                        t = quiet(s.backtest, source).trades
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


class InChunks(unittest.TestCase):
    """0032: whatever the other designs keep (a delay's line, a resting part or leg, the trade's own values, a dividend
    due in a gap between two chunks) goes on in the next chunk, and what they write is in the ``ChunkedResult``: the
    whole backtest's bits and warnings, on both engines."""

    def corpus(self, cases, codes=(), most=(1, 9, 80), engines=ENGINES):
        rng, said, trades, programs = random.Random(3), set(), 0, []
        for k, (label, s, df) in enumerate(cases):
            e, df = engines[k % len(engines)], tc.by_time(df) if isinstance(df.index, pd.MultiIndex) else df
            with self.subTest(label, engine=e):
                said |= {w[:5] for w in tc.told(s.backtest, df, engine=e)[1]}
                whole = tc.compare(self, s, df, rng, e, freqs=("B",), most=most[k % len(most)])
                trades += len(getattr(whole, "trades", ()))
            programs.append(s)
        self.assertLessEqual(set(codes), said)
        return trades, programs

    def test_dividends_with_sizes_trades_parts_and_legs(self):
        n, _ = self.corpus([(label, s, df) for label, _, s, df in dividend_cases()], {"W0953", "W0956"})
        self.assertGreater(n, 500)

    def test_scaling_and_the_trade(self):
        n, made = self.corpus([(sp["seed"], s, df) for sp, s, df, _ in sc.corpus()[:36] + sc.panel_corpus()[:10]])
        self.assertGreater(n, 500)
        self.assertGreater(sum("exit3_price" in s.bar_columns for s in made), 5)
        self.corpus([(sp["seed"], *runs["read"][:2]) for sp, _, runs in ts.corpus()[:20]])
        self.corpus([(sp["seed"], runs["read"], df) for sp, df, runs in ts.panel_corpus()[:8]])

    def test_sizes(self):
        self.corpus([(sp["seed"], s, df) for sp, s, df, _ in sz.single_corpus()[:20]]
                    + [(seed, s, df) for seed, s, df, _ in sz.wide_corpus()[:20] + sz.panel_corpus()[:10]],
                    {"W0952", "W0953", "W0954"})

    def test_dividends_and_splits(self):
        self.corpus([c[:3] for c in dv.corpus()])
        rng = np.random.default_rng(6)
        for seed in range(12):
            df, r = dv.pf_panel(6_500 + seed, False)
            df = with_dividends(dv.pf_split(df, r, n=3, qs=(2.0, 3.0, 0.25, 1.0 / 3.0)), rng)
            self.corpus([(seed, dv.paying_pf(seed, lots=seed % 3 != 2, tick=None), df)])

    def test_dividends_from_an_actions_table(self):
        """The first row of a chunk takes the dividends and splits due since the last row of the one before."""
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0), when_in_position="reverse")

        def held(open: Price, close: Price):
            return Weights(where(close > rolling_mean(close, 5), 0.5, 0.0))
        one = weir.Strategy(rules, "one", size=units(100), dividends="cash", capital=1e6)
        many = weir.Strategy(rules, "many", size=units(100), dividends="cash", capital=1e6, sleeves=2)
        pf = portfolio(dividends="cash")(held)
        rng = np.random.default_rng(2)
        for seed in range(6):
            a, b = (bars(80, seed=seed + j)[rng.random(80) > 0.4] for j in (0, 50))
            days = pd.date_range("2026-01-03", periods=90, freq="D", tz="UTC")
            table = pd.concat([pd.DataFrame({"effective": days[np.sort(rng.choice(90, 14, replace=False))],
                                             "kind": ["dividend", "dividend", "split", "dividend", "dividend"] * 2 + ["dividend"] * 4,
                                             "value": [0.5, 0.25, 2.0, 1.0, 0.75] * 2 + [0.5] * 4, "instrument": name})
                               for name in "AB"], ignore_index=True)
            long = pd.concat([a.assign(symbol="A"), b.assign(symbol="B")])
            long = long.set_index([long.index, "symbol"]).sort_index()
            for e in ENGINES:
                for s, df, acts in ((one, a, table[table["instrument"] == "A"].drop(columns="instrument")),
                                    (many, long, table), (pf, long, table)):
                    with self.subTest(seed=seed, engine=e, name=s.name):
                        whole = tc.compare(self, s, df, random.Random(seed), e, most=3, cols={"actions": acts})
                        self.assertGreater((whole.trades["dividends"] != 0.0).sum(), 1)

    def test_a_cut_inside_a_delay_and_a_worst_fill(self):
        def late(cases):
            for k, (name, s, df) in enumerate(cases):
                for how in ({"delay": 1 + k % 5}, {"worst_fill": True}, {"delay": 2, "worst_fill": True}):
                    try:
                        yield (name, *how.items()), quiet(s._stressed, **how), df
                    except ValueError:  # what no stress takes
                        continue
        made = [*late(sb.cases()[::3] + sb.panel_cases() + sb.account_cases()[::3] + sb.margin_cases()[::3])]
        self.assertGreater(len(made), 40)
        self.corpus(made, most=(1, 3, 40))
        paid = [(label, s, df) for label, s, df, _ in dv.corpus()][::4]
        self.corpus(late(paid), most=(1, 3))

    def test_every_cut_of_a_trade_in_parts(self):
        """Two chunks, cut at every row: inside the legs, the part, the add, the exit that waits for volume and the pay
        date."""
        def rules(t: Time, open: Price, high: Price, low: Price, close: Price, trade: weir.Trade):
            return Orders(entry=where(close > lag(close, 2), 1.0, 0.0), pyramiding=3, stop=from_entry(-0.04),
                          exit=weir.part(where(trade.bars == 4.0, 0.5, 0.0)),
                          target=[leg(from_entry(0.01), 0.5), leg(from_entry(0.03))])

        def thin(t: Time, open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, trade: weir.Trade):
            return Orders(entry=where(close > lag(close, 2), 1.0, 0.0), exit=trade.bars >= 5.0)
        df = bars(40, seed=8, volume=np.where(np.arange(40) % 5 < 2, 2000.0, 300.0), _split=1.0, _cash=0.0)
        df.iloc[10::7, -1] = 0.5
        df.iloc[23, -2] = 2.0
        for name, make, opts in (("parts", rules, {}), ("thin", thin, {"capacity": weir.Capacity(0.1, impact=0.1)})):
            s = weir.Strategy(make, name, size=units(100), dividends="cash", **opts)
            for e in ENGINES:
                whole, said = tc.told(s.backtest, df, engine=e)
                self.assertTrue(((whole.trades["exit_fills"] > 1) & (whole.trades["dividends"] != 0.0)).any())
                for k in range(1, len(df)):
                    with self.subTest(k, name=name, engine=e):
                        res, got = tc.told(s.backtest, weir.chunks([df.iloc[:k], df.iloc[k:]]), engine=e, keep=True)
                        self.assertEqual(got, said)
                        tc.exact(self, res.outputs, whole.bars, "bars")
                        tc.exact(self, res.trades, whole.trades, "trades")
                        self.assertEqual(repr(res.open_trade), repr(whole.open_trade))

    def test_research_operators(self):
        """0024's operators, whose hidden group sizes are counted chunk by chunk and are in no output."""
        import test_cross_section as cross
        import test_cs_research as cr
        self.corpus([(seed, cr.random_signal(seed), cross.program_panel(seed)) for seed in range(60)
                     if len(cross.program_panel(seed))], {"W0921"})

        def resid(close: Price, size: Ratio, sector: Category):
            return weir.cs_winsorize(weir.cs_residual(close / lag(close, 1) - 1.0, size, absorb=sector), 0.1)

        def book(open: Price, close: Price, size: Ratio, sector: Category):
            r = weir.cs_residual(close / lag(close, 1) - 1.0, size, absorb=sector)
            return Weights(where(weir.cs_bucket(r, 3) == 3, 0.2, 0.0))
        df = CrossSectionsOfLabels().panel()
        df.loc[df.index.get_level_values(0) == df.index[90][0], "size"] = 1.0  # collinear with the constant
        for e in ENGINES:
            self.corpus([("signal", weir.Signal(resid, "resid"), df), ("book", portfolio(book), df)], {"W0922"},
                        engines=[e])

    def test_the_order_checks(self):
        """W0949 and W0957 on their own tests' strategies."""
        import test_order_checks as oc
        seen, plain = [], oc.told

        def told(s, df, engine=None):
            out = plain(s, df, engine)
            for most in (1, 2, 5):
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    s.backtest(weir.chunks(tc.cut(df, random.Random(most), most)), engine=engine)
                self.assertEqual([str(x.message) for x in w if str(x.message)[:5] in ("W0949", "W0957")], out)
            seen.extend(m[:5] for m in out)
            return out
        with mock.patch.object(oc, "told", told):
            suite = unittest.defaultTestLoader.loadTestsFromModule(oc)
            got = unittest.TestResult()
            suite.run(got)
        self.assertEqual([e[1][-900:] for e in got.failures + got.errors], [])
        self.assertGreater(min(seen.count("W0949"), seen.count("W0957")), 5)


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

    @staticmethod
    def held():
        @strategy(size=units(10), sleeves=2)
        def held(open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > rolling_mean(close, 5), 1.0, -1.0))
        return held

    def refused(self, ds, name, *sources):
        """Each source is refused by name, whatever the chunks' size, and leaves no line in the ledger."""
        n = len(ds.ledger.entries())
        for source in sources:
            with tempfile.TemporaryDirectory() as d:
                with self.assertRaisesRegex(ValueError, f"{name}.* a tracked dataset"):
                    quiet(self.held().backtest, source, **({"out": os.path.join(d, "out.parquet")} if HAS_PYARROW else {}))
                self.assertEqual(os.listdir(d), [])
        self.assertEqual(len(ds.ledger.entries()), n)

    @unittest.skipUnless(HAS_PYARROW, "needs pyarrow")
    def test_a_tracked_file_is_not_read_in_chunks(self):
        """0032's result has no returns to record, and nothing would keep the holdout's rows out."""
        for beside in (True, False):
            with self.subTest(beside=beside), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "bars.parquet")
                bars(300).drop(columns="t").to_parquet(path)
                self.assertGreater(self.held().backtest(weir.read_parquet(path)).rows, 0)
                ds = weir.dataset(path, track=True, holdout="2026-09-01", who="x",
                                  **({} if beside else {"ledger_dir": os.path.join(d, "records")}))
                self.refused(ds, "bars.parquet", weir.read_parquet(path), weir.read_parquet([path]), weir.read_parquet(d),
                             weir.chunks(weir.read_parquet(path)), weir.read_parquet(path, filters=[("close", ">", 0.0)]))

    def test_a_datasets_rows_are_not_read_in_chunks(self):
        """Frames of an open dataset, whole or only the locked rows: one instrument's and a panel's, in chunks of a
        timestamp and in large ones, of pandas and Polars."""
        self.rows_in_chunks(parquet=False)

    @unittest.skipUnless(HAS_PYARROW, "needs pyarrow")
    def test_a_parquet_datasets_rows_are_not_read_in_chunks(self):
        """The same of a Parquet file, and the file itself and a copy of it, in Arrow's chunks too."""
        self.rows_in_chunks(parquet=True)

    def rows_in_chunks(self, parquet):
        name = "bars.parquet" if parquet else "bars.pkl"
        for many in (False, True):
            with self.subTest(many=many), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, name)
                df = bars(3000 if not many else 700).drop(columns="t")
                other = bars(len(df), seed=2).drop(columns="t")
                if many:
                    df, other = (pd.concat({"a": x, "b": x * 1.5}, names=["i", "t"]).swaplevel().sort_index()
                                 for x in (df, other))
                df.to_parquet(path) if parquet else df.to_pickle(path)
                start = df.index.get_level_values(-2 if many else 0)[-len(df) // 5]
                ds = weir.dataset(path, track=True, holdout=start, who="x",
                                  **({} if parquet else {"loader": pd.read_pickle}))
                step = 2 if many else 1
                cut = lambda x, k: weir.chunks([x[i:i + k] for i in range(0, len(x), k)])  # noqa: E731
                locked = df[df.index.get_level_values(-2 if many else 0) >= start]
                sources = [cut(df, 500), cut(ds.frame(), 500), cut(locked, 100), cut(locked[-60:], step),
                           cut(pd.concat([df[:-200], other[-200:]]), 500), cut(df.astype(object), 1000)]
                if parquet:
                    copy = os.path.join(d, "copy.parquet")
                    shutil.copy(path, copy)
                    sources += [weir.chunks(list(weir.read_parquet(path, chunk_rows=400))),
                                weir.read_parquet(copy, chunk_rows=70)]
                if not many:
                    sources += [cut(df.reset_index(names="when"), 500), cut(df.reset_index(drop=True), 500),
                                cut(ds.frame().reset_index(drop=True), 7)]
                    with contextlib.suppress(ImportError):
                        import polars as pl
                        sources.append(weir.chunks([pl.from_pandas(df.reset_index(names="when"))]))
                self.refused(ds, name, *sources)
                # other data at the same times is no dataset's, nor is a run after recognition was turned off, which the
                # ledger says
                self.assertEqual(quiet(self.held().backtest, cut(other, 500)).rows, len(df))
                weir.ledger.recognise(False)
                try:
                    self.assertEqual(quiet(self.held().backtest, cut(df, 500)).rows, len(df))
                    if parquet:
                        self.refused(ds, name, weir.read_parquet(path))
                finally:
                    weir.ledger.recognise(True)

    def test_rows_that_share_one_column_are_not_the_datasets(self):
        """A program reads one column. Where a resampled copy, or other data with the same closes, holds the dataset's
        values, it runs, as it does whole; a copy is still refused, whatever is read of it."""
        def read(df, other, chunk_rows=None, columns=None, filters=()):
            for column, _, least in filters:
                df = df[df[column] > least]
            if columns is not None:
                df = df[[c for c in columns if c in df.columns]]
            k = chunk_rows or len(df)
            return weir.chunks([df[i:i + k] for i in range(0, len(df), k)])
        self.one_column(read, "bars.pkl", pd.DataFrame.to_pickle, loader=pd.read_pickle)

    @unittest.skipUnless(HAS_PYARROW, "needs pyarrow")
    def test_a_file_that_shares_one_column_is_not_the_datasets(self):
        """The same of Parquet files."""
        def read(df, other, **how):
            df.to_parquet(other)
            return weir.read_parquet(other, **how)
        self.one_column(read, "bars.parquet", pd.DataFrame.to_parquet)

    def one_column(self, read, name, write, **opts):
        @signal
        def of_open(open: Price):
            return rolling_mean(open, 3)

        @signal
        def of_close(close: Price):
            return rolling_mean(close, 3)

        n = 3000
        rng = np.random.default_rng(1)
        c = (100.0 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))).round(2)
        one = pd.DataFrame({"open": np.r_[100.0, c[:-1]] + 0.01, "close": c, "volume": rng.integers(1, 5000, n) * 1.0},
                           index=pd.date_range("2024-01-01", periods=n, freq="h", name="t"))
        agg = {"open": "first", "close": "last", "volume": "sum"}
        near = {"left": (of_open, one.resample("2h").agg(agg)),
                "right": (of_close, one.resample("2h", label="right", closed="right").agg(agg)),
                "daily": (of_open, one.resample("D").agg(agg)),
                "same closes": (of_close, one.assign(open=one.open + 3.0, volume=np.arange(n) * 1.0))}
        for many in (False, True):
            wide = (lambda x: pd.concat({"a": x, "b": x * 1.5}, names=["i", "t"]).swaplevel().sort_index()) if many \
                else (lambda x: x)
            with tempfile.TemporaryDirectory() as d:
                path, other = os.path.join(d, name), os.path.join(d, "other.parquet")
                write(wide(one), path)
                ds = weir.dataset(path, track=True, holdout="2024-04-01", who="x", **opts)
                lines = len(ds.ledger.entries())
                for case, (sig, df) in near.items():
                    df = wide(df)
                    for how in ({}, {"chunk_rows": 70}, {"columns": [*df.index.names, sig.inputs[0][0]]},
                                {"filters": [("volume", ">", 100.0)]}):
                        if "columns" in how and not name.endswith(".parquet"):
                            continue  # a frame of that column alone does hold the dataset's rows; a file has the others
                        with self.subTest(case, many=many, **how):
                            self.assertGreater(quiet(sig.backtest, read(df, other, **how)).rows, 0)
                            self.assertGreater(quiet(sig.backtest, weir.chunks(read(df, other, **how))).rows, 0)
                self.assertEqual(len(ds.ledger.entries()), lines)
                copies = [wide(one), wide(one)[-len(wide(one)) // 4:], wide(one).drop(columns="volume")]
                if not many:
                    copies += [one.reset_index(names="when"), one.reset_index(drop=True)]
                for i, df in enumerate(copies):
                    for sig in (of_open, of_close):
                        for how in ({}, {"chunk_rows": 70}, {"filters": [("close", ">", 0.0)]},
                                    {"columns": [*(x for x in df.index.names if x), sig.inputs[0][0]]}):
                            with self.subTest(copy=i, sig=sig.name, many=many, **how):
                                with self.assertRaisesRegex(ValueError, f"{name}, a tracked dataset"):
                                    quiet(sig.backtest, read(df, other, **how))

    @unittest.skipUnless(HAS_PYARROW, "needs pyarrow")
    def test_other_names_of_a_tracked_file(self):
        """A link of either kind and a folder that is a dataset, in a process that hasn't opened it."""
        with tempfile.TemporaryDirectory() as d:
            path, folder = os.path.join(d, "bars.parquet"), os.path.join(d, "many")
            os.makedirs(folder)
            df = bars(300).drop(columns="t")
            df.to_parquet(path)
            os.link(path, os.path.join(d, "hard.parquet"))
            os.makedirs(os.path.join(d, "links"))
            links = [os.path.join(d, "links", "soft.parquet"), os.path.join(d, "links", "folder")]
            for target, link in ((path, links[0]), (d, links[1])):
                try:
                    os.symlink(target, link)
                except OSError:  # Windows without the right to
                    links.remove(link)
            df[:150].to_parquet(os.path.join(folder, "1.parquet"))
            df[150:].to_parquet(os.path.join(folder, "2.parquet"))
            ds = weir.dataset(path, track=True, holdout="2026-09-01", who="x")
            two = weir.dataset(folder, track=True, holdout="2026-09-01", who="x", loader=pd.read_parquet)
            with mock.patch.dict(weir.ledger._OPEN, clear=True):
                self.refused(ds, "bars.parquet", weir.read_parquet(os.path.join(d, "hard.parquet")),
                             weir.read_parquet(os.path.join(folder, "..", "bars.parquet")),
                             *(weir.read_parquet(x if x.endswith(".parquet") else os.path.join(x, "bars.parquet"))
                               for x in links))
                self.refused(two, "many", weir.read_parquet(folder), weir.read_parquet(folder + os.sep),
                             weir.read_parquet(os.path.join(folder, "2.parquet")))
                for lost in ("ledger.jsonl", "manifest.json", "ledger-last.json"):  # one file of the record taken away
                    at = os.path.join(path + ".weir", lost)
                    os.rename(at, at + ".away")
                    with self.assertRaisesRegex(ValueError, "bars.parquet is a tracked dataset"):
                        self.held().backtest(weir.read_parquet(path))
                    os.rename(at + ".away", at)


class RunsAtABroker(unittest.TestCase):
    """0034's broker runs and limits with the sizes, parts and adds of 0036, the delay of 0026 and the dividends of
    0020: sent as the model decides them, or refused by name."""

    @staticmethod
    def rules(**more):
        def p(open: Price, high: Price, low: Price, close: Price) -> Orders:
            fast, slow = ema(close, 3), ema(close, 9)
            up, down = (fast > slow) & (lag(fast, 1) <= lag(slow, 1)), (fast < slow) & (lag(fast, 1) >= lag(slow, 1))
            given = {k: v(close, slow) if callable(v) else v for k, v in more.items()}
            return Orders(**{"entry": where(up, 1.0, where(down, -1.0, 0.0)), "stop": from_entry(-0.01), **given})
        return p

    @classmethod
    def make(cls, rules=None, **kw):
        return Strategy(cls.rules(**(rules or {})), "p", capital=100_000.0, **kw)

    @staticmethod
    def bars():
        return panel_bars(300, "A", 7)

    def run_it(self, s, df, **kw):
        """A run on paper, or at the simulated exchange with ``sim=True``: its directory."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        at = os.path.join(d, "run")
        if kw.pop("sim", False):
            sim = SimExchange(df, bar=BAR)
            run = Runner(s, bars=sim, broker=sim, run_dir=at, bar=BAR, **kw)
        else:
            df.to_csv(os.path.join(d, "bars.csv"))
            run = Runner(s, bars=CsvBars(os.path.join(d, "bars.csv")), run_dir=at, bar=BAR, **kw)
        quiet(run.until_end)
        return at

    def test_a_reversal_shares_one_cap_in_whole_lots(self):
        """What closes takes of the bar's volume first, in any quantity; what is left of it opens whole lots."""
        def turns(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio) -> Orders:
            return Orders(entry=go, when_in_position="reverse", stop=from_entry(-0.5))
        for lot, size_at, (cap, after) in itertools.product((None, 5), ("fill", "decision"), (
                (25, (-10.0, -10.0)), (17, (-7.0, -5.0)), (12, (-2.0, 0.0)), (9, (1.0, 1.0)), (4, (6.0, 6.0)))):
            df = self.bars().iloc[:10].assign(open=100.0, high=101.0, low=99.0, close=100.0, volume=1000.0, go=0.0)
            df.iloc[1, df.columns.get_loc("go")], df.iloc[4, df.columns.get_loc("go")] = 1.0, -1.0
            df.iloc[4, df.columns.get_loc("volume")] = cap * 10.0
            s = Strategy(turns, "turns", size=units(10), size_at=size_at, lot=lot, capital=100_000.0,
                         capacity=Capacity(0.1))
            with self.subTest(lot=lot, size_at=size_at, cap=cap):
                at = self.run_it(s, df, sim=True)
                model, venue = by_order(steps_of(at, "fill")), by_order(fills_of(at))
                self.assertEqual(model, venue)
                self.assertEqual(events_of(at, "apart", "partial", "doubt"), [])
                held = s.backtest(df.drop(columns="instrument")).bars.position
                self.assertAlmostEqual(held.iloc[5], after[lot is not None], 9)

    def test_the_exchange_fills_what_the_model_fills(self):
        def traded(open: Price, high: Price, low: Price, close: Price, trade: Trade) -> Orders:
            fast, slow = ema(close, 3), ema(close, 9)
            return Orders(entry=where((fast > slow) & (lag(fast, 1) <= lag(slow, 1)), 1.0, 0.0),
                          exit=(trade.bars > 6) | (trade.open_r > 1.0), stop=from_entry(-0.01))
        plain = self.make(size=units(10))
        programs = {"the rules' size": self.make({"size": units(20)}),
                    "decided at the close": self.make(size=units(10), size_at="decision"),
                    "whole lots": self.make(size=units(10), lot=5),
                    "all that max_contracts= allows": self.make({"size": units(20)}, lot=5, bar=BAR,
                                                                account_rules=AccountRules("24/7", max_contracts=20)),
                    "one leg": self.make({"target": [leg(from_entry(0.005))]}, size=units(10)),
                    "trade state": Strategy(traded, "traded", size=units(10), capital=100_000.0),
                    "a bar late": plain._stressed(delay=1), "three bars late": plain._stressed(delay=3)}
        df = self.bars()
        for name, s in programs.items():
            with self.subTest(name):
                d = self.run_it(s, df, sim=True)
                want, got = by_order(steps_of(d, "fill")), by_order(fills_of(d))
                self.assertGreater(len(want), 4)
                self.assertEqual(got, want)
                self.assertEqual(events_of(d, "apart"), [])
                rec = quiet(reconcile, s, df.drop(columns="instrument"), read_fills(os.path.join(d, "fills.csv")),
                            instrument="A")
                self.assertEqual((len(rec.unexpected), len(rec.divergence)), (0, 0))
                quiet(replay, d, s)

    def test_what_a_broker_cannot_be_sent_is_refused(self):
        def ruled(most):
            return dict(bar=BAR, account_rules=AccountRules("24/7", max_contracts=most))

        parts, series = "in parts .*`pyramiding=`, `part", "a size that changes from bar to bar"
        for why, rules, kw in (
                (parts, {"pyramiding": 3}, dict(size=units(10))),
                (parts, {"exit": part(0.5)}, dict(size=units(10))),
                (parts, {"target": [leg(from_entry(0.005), 0.5), leg(from_entry(0.01))]}, dict(size=units(10))),
                (series, {"size": lambda close, slow: units(where(close > slow, 10.0, 20.0))}, {}),
                (series, {"size": lambda close, slow: notional(where(close > slow, 3000.0, 5000.0))}, {}),
                ("sizes with `notional.*depends on the next open", {"size": notional(5000)}, {}),
                ("sizes with `notional.*, and a run at a real broker sends one fixed quantity",
                 {"size": notional(5000)}, dict(size_at="decision")),
                (r"to whole lots \(`lot=3.*already whole lots", {}, dict(size=units(10), lot=3)),
                ("across splits", {}, dict(size=units(10), dividends="cash")),
                ("sizes with 20 and its account rules hold 5 at most", {"size": units(20)}, ruled(5)),
                ("sizes with 10 and its account rules hold 7 at most", {}, dict(size=units(10), lot=5, **ruled(7))),
                ("sizes with 10 and its account rules hold 5 at most", {},
                 dict(size=units(10), size_at="decision", **ruled(5)))):
            with self.subTest(why, **{k: str(v) for k, v in kw.items()}):
                s = self.make(rules, **kw)
                df = self.bars().assign(_split=1.0, _cash=0.0) if kw.get("dividends") else self.bars()
                with self.assertRaisesRegex(Refused, why):
                    self.run_it(s, df, sim=True)
                self.run_it(s, df)  # on paper it runs

    def test_max_order_reads_the_size_that_is_used(self):
        """In a run, and in ``check`` over a backtest: the rules' own size, whole lots, and a quantity decided at the
        close."""
        df = self.bars()
        frame = df.drop(columns="instrument")
        changes = {"size": lambda close, slow: units(where(close > slow, 10.0, 20.0))}
        for rules, kw, passes, halts in (
                ({"size": units(20)}, {}, 20, 19), ({}, dict(size=units(10), lot=3), 9, 8.5),
                (changes, dict(size_at="decision"), 20, 9), ({"size": notional(5000)}, dict(size_at="decision"), 20, 1)):
            s = self.make(rules, **kw)
            res = quiet(s.backtest, frame)
            for most, held in ((passes, False), (halts, True)):
                with self.subTest(rules=str(rules), most=most):
                    limits = Limits(max_order=most)
                    self.assertEqual(bool(limits.check(res, frame)), held)
                    if held:
                        with self.assertRaisesRegex(Halted, "halted by max_order"):
                            self.run_it(s, df, limits=limits)
                    else:
                        self.run_it(s, df, limits=limits)
        s = self.make(changes)
        res = quiet(s.backtest, frame)
        for run, names in (
                (lambda: self.run_it(s, df, limits=Limits(max_order=50)), "so `max_order` can't.*leave it out"),
                (lambda: Limits(max_order_notional=1e9).check(res, frame), "so `max_order_notional` can't.*leave it out"),
                (lambda: Limits(max_order=50, max_order_notional=1e9).check(res, frame),
                 "so `max_order` and `max_order_notional` can't.*leave them out")):
            with self.subTest(names), self.assertRaisesRegex(Refused, f"changes from bar to bar.*{names}.*on paper"):
                run()
        self.run_it(s, df, limits=Limits(max_loss=0.9))

    def test_max_order_checks_each_add(self):
        """The first entry is small enough, an add isn't."""
        s = self.make({"entry": lambda close, slow: where(close > slow, 1.0, 0.0), "exit": lambda close, slow: close < slow,
                       "pyramiding": 3, "size": lambda close, slow: units(where(lag(close, 1) > lag(slow, 1), 30.0, 5.0))},
                      size_at="decision")
        df = self.bars()
        frame = df.drop(columns="instrument")
        found, = Limits(max_order=20).check(quiet(s.backtest, frame), frame)
        self.assertIn("the add order of p", found.detail)
        self.assertEqual(found.value, 30.0)
        with self.assertRaisesRegex(Halted, "max_order: the add order of A"):
            self.run_it(s, df, limits=Limits(max_order=20))


class RunsBegunBefore(unittest.TestCase):
    """A paper run that an earlier Weir began, under the same version number: its snapshot keeps the book without what
    0020 and 0036 added to it."""

    def test_it_goes_on_from_its_journal(self):
        df = panel_bars(300, "AB", 7)
        programs = {"portfolio": venue_portfolio(3), "entries that rest": venue_strategy(1, sleeves=2)}

        def read(path):
            with open(path, "rb") as f:
                return f.read()

        def older(path):
            """The snapshot as it was written before: in version 1, a portfolio's trades without ``dividends``, and
            an entry without its id's reason."""
            with open(path, encoding="utf-8") as f:
                body = json.loads(f.read().partition("\n")[2])
            body["state"] = 1

            def strip(x):
                if isinstance(x, list):
                    return [strip(v) for v in x]
                if not isinstance(x, dict):
                    return x
                x = {k: strip(v) for k, v in x.items()}
                if "object" in x:
                    x["fields"]["dict"] = [
                        [k, {"tuple": v["tuple"][:2]} if k == "entry" and v is not None else v]
                        for k, v in x["fields"]["dict"] if k != "dividends"]
                return x
            text = json.dumps(strip(body), separators=(",", ":"))
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(f"{hashlib.sha256(text.encode()).hexdigest()}\n{text}\n")

        for name, s in programs.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                data = os.path.join(d, "bars.csv")
                df.to_csv(data)
                files = []
                for cut in (False, True):
                    at = os.path.join(d, str(cut))
                    run = Runner(s, bars=CsvBars(data), run_dir=at, bar=BAR)
                    if cut:
                        for _ in range(170):
                            quiet(run.step)
                        run.close()
                        for file in ("state.json", "state-day.json"):
                            older(os.path.join(at, file))
                        run = Runner(s, bars=CsvBars(data), run_dir=at, bar=BAR)
                    quiet(run.until_end)
                    quiet(replay, at, s)
                    files.append({os.path.relpath(f, at): read(f) for part in (
                        "steps/*", "outputs/*", "trades.csv", "fills.csv") for f in glob.glob(os.path.join(at, part))})
                self.assertGreater(len(files[0]["trades.csv"].splitlines()), 10)
                self.assertEqual(*files)
                self.assertIn("because state.json is in the format of another version", events_of(at, "restart")[0]["detail"])


class ImportedFromPine(unittest.TestCase):
    """The importer (0033) with the broker of 0036, chunks (0032), the stresses (0026), and the linter (0029)."""

    ENTRY = 'if ta.crossover(close, ta.sma(close, 20))\n    strategy.entry("L", strategy.long)\n'
    CORPUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pine")

    def translate(self, body, settings="", **options):
        from weir import pine
        return pine.translate(f'//@version=6\nstrategy("T"{settings})\n{self.ENTRY}{body}\n', **options)

    def corpus(self):
        """Each script of the importer's own corpus that translates."""
        from weir import pine
        for name in sorted(f for f in os.listdir(self.CORPUS) if f.endswith(".pine")):
            with open(os.path.join(self.CORPUS, name), encoding="utf-8") as f:
                source = f.read()
            for options in ({}, dict(bar="1h", tz="UTC"),
                            dict(tick=0.01, point_value=1.0, bar="1h", tz="UTC", calendar="24/7")):
                t = pine.translate(source, **options)
                if t.ok:
                    yield name, t
                    break

    @staticmethod
    def hours(n=1500):
        rng = np.random.default_rng(1)
        c = 100.0 * np.exp(np.cumsum(rng.normal(size=n)) * 0.01)
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.003, "low": np.minimum(o, c) * 0.997, "close": c,
                             "volume": rng.integers(1, 1000, n) * 1.0},
                            index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))

    def test_what_the_broker_now_can_is_still_refused_never_dropped(self):
        close, exits = 'if close < open\n    strategy.close("L"%s)', "if strategy.position_size > 0\n"
        level = '    strategy.exit("%s", "L", limit = strategy.position_avg_price * %s%s)\n'
        for body, settings, code in (
                (close % "", ", pyramiding = 1", "P0302"),
                (close % "", ', close_entries_rule = "ANY"', "P0302"),
                (close % ", qty_percent = 50", "", "P0303"),
                (close % ", qty = 1", "", "P0303"),
                (exits + level % ("A", 1.02, ", qty_percent = 50"), "", "P0303"),
                (exits + level % ("A", 1.02, ", qty_percent = 50") + level % ("B", 1.04, ""), "", "P0303"),
                (exits + level % ("A", 1.02, "") + level % ("B", 1.04, ""), "", "P0307")):
            with self.subTest(body=body, settings=settings):
                t = self.translate(body, settings)
                self.assertFalse(t.ok)
                self.assertIn(code, [d.code for d in t.diagnostics])
                # what is left out of a partial translation is named in the file; a setting leaves nothing
                t = self.translate(body, settings, partial=True)
                self.assertEqual(t.ok, not settings)
                if t.ok:
                    self.assertIn("# LEFT OUT: the order at line", t.source)
        for body, settings in ((close % ", qty_percent = 100", ""), (close % "", ", pyramiding = 0")):
            self.assertTrue(self.translate(body, settings).ok)

    def test_the_explanations_name_what_weir_has(self):
        for code, option in (("P0301", "trade: Trade"), ("P0302", "Orders(pyramiding=)"), ("P0303", "exit=part("),
                             ("P0307", "target=[leg(")):
            self.assertIn(option, weir.explain_error(code))
            self.assertNotIn("can't read", weir.explain_error(code))
        for body, code in (("n = strategy.position_size * 2\nif n > 3\n    strategy.close(\"L\")", "P0301"),
                           ("if strategy.openprofit > 5\n    strategy.close(\"L\")", "P0301")):
            said = str(self.translate(body))
            self.assertIn(code, said)
            self.assertNotIn("Weir's rules", said)
        self.assertNotIn("P0302", lint.EXPLANATIONS)

    def test_the_translations_in_chunks_and_under_a_stress(self):
        df, traded, n = self.hours(), 0, 0
        for name, t in self.corpus():
            with self.subTest(name):
                s, n = t.make(), n + 1
                data = df.assign(t=df.index) if "t" in dict(s.inputs) else df
                for engine in ENGINES:
                    tc.compare(self, s, data, random.Random(name), engine, freqs=("B",))
                    traded += len(quiet(s.backtest, data, engine=engine).trades)
                late = s._stressed(delay=3)
                a, b = (quiet(late.backtest, data, engine=e) for e in ("rust", "python"))
                pd.testing.assert_frame_equal(a.trades, b.trades, check_exact=True)
                pd.testing.assert_frame_equal(a.bars, b.bars, check_exact=True)
        self.assertGreaterEqual(n, 23)
        self.assertGreater(traded, 200)

    def test_the_translations_are_clean_and_break_no_order_check(self):
        df, n = self.hours(), 0
        for name, t in self.corpus():
            with self.subTest(name):
                n += 1
                self.assertEqual([str(f) for f in lint.lint_source(t.source, name + ".py")], [])
                s = t.make()
                data = df.assign(t=df.index) if "t" in dict(s.inputs) else df
                _, said = tc.told(s.backtest, data)
                self.assertEqual([w for w in said if w[:5] in ("W0949", "W0957", "W0952", "W0956")], [])
        self.assertGreaterEqual(n, 23)


if __name__ == "__main__":
    unittest.main()
