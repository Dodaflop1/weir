"""The broker's two stresses (design 0026, phase 2): the delay (flag bit 6) and the worst fill (bit 5).

Checked here: the stressed program is the baseline's but for the broker line (D3); the broker's delay equals the same
rules with their order args lagged in the compiler (§3.2, D3a), bit for bit, on every structure of the random
strategies here, single and with sleeves, on both engines; what isn't late (a market-on-close, a delisting close); the
first bars; a delay out of range; the waiting levels across a split; every row of §3.3's table by hand, on a tick grid
and off it, and against a rule written apart from the broker on the random strategies; Rust == Python, batch == live,
causality, and snapshots split at random bars and inside the delay's first bars; ``live()`` and ``save()`` refuse the
worst fill, and design 0021's intra-bar causality fails with it and holds with the delay; ``res.costs()`` and
``res.excursions()``; the goldens; and §6's planted bugs, each caught.
"""

import math
import os
import sys
import tempfile
import unittest
import warnings
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import sweep_factories as sf  # noqa: E402
import test_account_rules as ta  # noqa: E402
import test_capacity as tc  # noqa: E402
import test_margin as tg  # noqa: E402
import test_snapshots as ts  # noqa: E402
import test_trade_management as tm  # noqa: E402
import weir  # noqa: E402
from weir import (Breakeven, Capacity, Costs, Orders, Price, Ratio, Volume, WeirError, from_entry, isnan,  # noqa: E402
                  lag, limit, load_state, stop, stop_limit, trail, units, valuewhen, where)
from weir import engine_py as ep  # noqa: E402
from weir.expr import Expr  # noqa: E402
from weir.orders import FromEntry, Limit, Stop, StopLimit, Strategy, Trail  # noqa: E402
from weir.units import Bool  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = math.nan


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def same(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and np.array_equal(a.view(np.uint64)[~np.isnan(a)], b.view(np.uint64)[~np.isnan(b)]) \
        and np.array_equal(np.isnan(a), np.isnan(b))


def matrix(res):
    return res.bars.to_numpy(dtype=float)


class Lagged(Strategy):
    """The test oracle (D3a): the same rules with their order args lagged ``bars`` bars with prices in the compiler."""

    bars = 0

    def _broker(self, ohlc, o, *rest, **kw):
        d, close = self.bars, ohlc[3]
        priced = ~(isnan(ohlc[0]) | isnan(ohlc[1]) | isnan(ohlc[2]) | isnan(close))

        def lag(x, d):  # the value on the bar `d` bars with prices before
            return valuewhen(priced, x, d)

        def series(x):  # a constant decided at every close, so that it is lagged too
            return x if isinstance(x, Expr) else where(isnan(close), float(x), float(x))

        def flag(x, first):  # before the first decision: no entry, no exit
            if x is None:
                return None
            if isinstance(x, bool) or not isinstance(x, Expr):
                x = where(isnan(close), float(x), float(x))
            late = lag(x, d)
            seen = lag(where(isnan(close), 1.0, 1.0), d) > 0.0
            return (late & seen) if x.ty == Bool else where(seen, late, first)

        def level(x):
            if x is None:
                return None
            if isinstance(x, FromEntry):
                return FromEntry(lag(series(x.r), d))
            return lag(x if isinstance(x, Expr) else Expr("const", (), (float(x),), Price, None), d)

        et = o.entry_type
        if isinstance(et, StopLimit):
            et = StopLimit(level(et.stop), level(et.limit))
        elif isinstance(et, (Limit, Stop)):
            et = type(et)(level(et.price))
        st = Trail(level(o.stop.distance), level(o.stop.activate)) if isinstance(o.stop, Trail) else level(o.stop)
        be = o.breakeven
        be = (Breakeven(level(be.trigger), be.moves, level(be.offset) if be.offset else be.offset)
              if isinstance(be, Breakeven) else level(be))
        more = {} if o.cancel is None else {"cancel": flag(o.cancel, 0.0)}
        return super()._broker(ohlc, o.replace(entry=flag(o.entry, 0.0), exit=flag(o.exit, 0.0), stop=st,
                                               target=level(o.target), entry_type=et, breakeven=be, **more), *rest, **kw)


def lagged(s: Strategy, d: int) -> Strategy:
    cls = type("Lagged", (Lagged,), {"bars": d})
    return cls(s.fn, s.name, size=s.size, costs=s.costs, capital=s.capital, sleeves=s.sleeves, capacity=s.capacity,
               margin=s.margin, splits=s.splits, borrow_pct=s.borrow_pct, cash_pct=s.cash_pct,
               funding_pct=s.funding_pct, funding_every=s.funding_every, bar=s.bar, account_rules=s.account_rules,
               _resolved_signature=s._resolved_signature)


def cases():
    """(name, strategy, data): the random structures of the sweeps' factories, the two-exit brokers and the
    trade-management corpus (capacity, margin, percent costs, stops, limits, expiry, trails, ticks)."""
    out = [(f"orders {n}", sf.orders_factory(n), sf.single(T=260, seed=n)) for n in range(24)]
    out += [(f"reversing {n}", sf.reversing_factory(n), sf.two_exit_single(n).iloc[:260]) for n in range(6)]
    out += [(f"wide {seed}", s, df) for seed, s, df, _ in tm.wide_corpus()[:24]]
    return out


def panel_cases():
    out = [(f"orders panel {n}", sf.orders_factory(n, sleeves=5), sf.a_panel(seed=n, n=5, T=120)) for n in range(6)]
    out += [(f"reversing panel {n}", sf.reversing_factory(n, sleeves=8), sf.two_exit_panel(n)) for n in range(2)]
    return out + [(f"wide panel {seed}", s, df) for seed, s, df, _ in tm.panel_corpus()[:6]]


def account_cases():
    """Strategies with account rules (design 0037): one-block ones, and with stops, trails, margin, borrow, cost series
    and timetables."""
    out = [(f"account {sp['seed']}", s, df) for sp, s, df, _ in ta.corpus()[:12]]
    return out + [(f"account wide {seed}", *ta.wide(seed)) for seed in range(12)]


def margin_cases():
    """Design 0022's random strategies: margin and financing, with a volume cap for some, so that what the cap leaves of
    a stop is liquidated on the same bar."""
    out = [(f"margin {sp['seed']}", s, df) for sp, s, df, _ in tg.single_corpus()]
    both = [c for c in out if c[1].margin is not None and c[1].capacity is not None]
    return both[:12] + [c for c in out if c not in both][:6]


def with_gaps(df, seed):
    """``df`` with a tenth of its rows without prices, alone and in runs: all four gone, or only one."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    gone = rng.random(len(df)) < 0.06
    gone |= np.r_[False, gone[:-1]] & (rng.random(len(df)) < 0.5)
    one = gone & (rng.random(len(df)) < 0.3)
    which = rng.integers(0, 4, len(df))
    for j, k in enumerate(("open", "high", "low", "close")):
        out.loc[gone & (~one | (which == j)), k] = NAN
    return out


def oracle_failures(all_cases, engine, delays=(1, 2, 5), gaps=False) -> list:
    out = []
    for i, (name, s, df) in enumerate(all_cases):
        d = delays[i % len(delays)]
        if gaps:
            df = with_gaps(df, i)
        a = quiet(s._stressed(delay=d).backtest, df, engine=engine)
        b = quiet(lagged(s, d).backtest, df, engine=engine)
        if not same(matrix(a), matrix(b)):
            out.append((name, d))
    return out


# ----------------------------------------------------------------------------- the program (D3, D15)
class Programs(unittest.TestCase):
    def test_only_the_broker_line_differs(self):
        for name, s, _ in cases()[::4] + panel_cases()[::4]:
            a = s.ir.legacy_text().splitlines()
            for how, bit in (({"delay": 3}, 64), ({"worst_fill": True}, 32), ({"delay": 1, "costs_x": 2}, 64)):
                p = s._stressed(**how)
                b = p.ir.legacy_text().splitlines()
                with self.subTest(name=name, how=how):
                    diff = [(x, y) for x, y in zip(a, b) if x != y]
                    self.assertEqual((len(a), len(diff)), (len(b), 1))
                    self.assertTrue(diff[0][0].startswith("broker ") and diff[0][1].startswith("broker "))
                    self.assertTrue(p.ir.to_text().startswith("weir-ir 29\n"))
                    params = next(n for n in p.ir.nodes if n.op == "broker").params
                    self.assertTrue(ep.broker_flags(params) & bit)
                    self.assertEqual(p.bar_columns, s.bar_columns)

    def test_carried_through_with_entries(self):
        s = sf.orders_factory(1)._stressed(delay=2)._stressed(delay=1, worst_fill=True)
        for p in (s, s.with_entries(), s._stressed(costs_x=2)):
            params = next(n for n in p.ir.nodes if n.op == "broker").params
            self.assertEqual((ep.broker_delay(params), ep.broker_worst_fill(params)), (3, True))

    def test_nothing_asked_is_the_strategy(self):
        s = sf.orders_factory(2)
        self.assertEqual(s._stressed(delay=0, worst_fill=False).ir.to_text(), s.ir.to_text())

    def test_the_range_of_a_delay(self):
        s = sf.orders_factory(2)
        for bad in (-1, 65, 1.0, True, "1"):
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "whole number of bars from 0 to 64"):
                s._stressed(delay=bad)
        text = s._stressed(delay=64).ir.to_text()
        params = next(n for n in s._stressed(delay=64).ir.nodes if n.op == "broker").params
        at = ep.broker_blocks(params)[ep.FLAG_DELAY][0]
        for bad in (0.0, 65.0, 1.5, -1.0):
            p = params[:at] + (bad,) + params[at + 1:]
            with self.subTest(bad), self.assertRaisesRegex(ValueError, "from 1 to 64"):
                ep.Broker(p)
            if "rust" in ENGINES:
                from weir import engine_rust
                self.assertEqual(text.count(" 64 64.0"), 1)  # the flag word, then the delay
                with self.assertRaisesRegex(Exception, "from 1 to 64"):
                    engine_rust.RustProgram(s._stressed(delay=64).ir, text.replace(" 64 64.0", f" 64 {bad!r}"))

    def test_an_older_file_is_refused(self):
        if "rust" not in ENGINES:
            self.skipTest("needs the Rust engine")
        from weir import engine_rust
        p = sf.orders_factory(2)._stressed(delay=1)
        text = p.ir.to_text()
        for v, says in ((27, "needs IR 29"), (28, "unsupported IR version 28")):
            with self.subTest(v), self.assertRaisesRegex(Exception, says):
                engine_rust.RustProgram(p.ir, text.replace("weir-ir 29", f"weir-ir {v}", 1))

    def test_what_isnt_supported(self):
        import weir.futures as wf
        from weir import contracts

        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > open, 1.0, 0.0))
        fut = Strategy(rules, "fut", futures=wf.Futures(wf.NQ, bar="1h"), size=contracts(1))
        for how in ({"delay": 1}, {"worst_fill": True}):
            with self.assertRaisesRegex(ValueError, "not supported with futures rolls"):
                fut._stressed(**how)
        base = (0.0, 0.0, 1.0, 1.0, 1e4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0)
        with self.assertRaisesRegex(ValueError, "futures rolls"):
            ep.Broker(base + (64 | 4096, 1.0) + (0.0,) * 9)


# ----------------------------------------------------------------------------- the delay (§3.2)
class Delay(unittest.TestCase):
    def test_the_lagged_rules_single(self):
        for engine in ENGINES:
            self.assertEqual(oracle_failures(cases(), engine), [])

    def test_the_lagged_rules_with_sleeves(self):
        for engine in ENGINES:
            self.assertEqual(oracle_failures(panel_cases(), engine), [])

    def test_the_lagged_rules_with_account_rules(self):
        """Design 0037, §9: the delay holds back the orders, not the account's checks."""
        for engine in ENGINES:
            self.assertEqual(oracle_failures(account_cases(), engine), [])

    def test_the_lagged_rules_with_margin(self):
        self.assertGreater(sum(s.margin is not None and s.capacity is not None for _, s, _ in margin_cases()), 5)
        for engine in ENGINES:
            self.assertEqual(oracle_failures(margin_cases(), engine), [])

    def test_the_lagged_rules_with_gaps(self):
        """Rows without prices: the delay counts the bars with prices, as the oracle does."""
        for corpus in (cases, panel_cases, account_cases, margin_cases):
            for engine in ENGINES:
                with self.subTest(corpus=corpus.__name__, engine=engine):
                    self.assertEqual(oracle_failures(corpus(), engine, gaps=True), [])

    def test_a_bar_without_prices_loses_no_order(self):
        """By hand: an exit, an entry or a cancel given on one row only, whose turn would come on a row without prices,
        comes on the next bar with prices."""
        gap = {k: {4: NAN} for k in ("open", "high", "low", "close")}
        gap2 = {k: {4: NAN, 5: NAN} for k in ("open", "high", "low", "close")}
        one = {k: {4: NAN} for k in ("high",)}
        for engine in ENGINES:
            # (delay, the rows without prices) -> the bar of a fill decided on row 3
            for d, holes, at in ((0, gap, 5), (1, {}, 5), (1, gap, 6), (1, one, 6), (1, gap2, 7), (2, gap, 7),
                                 (2, gap2, 8)):
                with self.subTest(engine=engine, d=d, holes=holes):
                    b = self.hand(d, engine, sig={0: 1.0}, out={3: 1.0}, **holes)
                    self.assertEqual(b["exit_price"].first_valid_index(), at)
                    self.assertEqual(b["exit_price"][at], 100.0 + at)
                    b = self.hand(d, engine, sig={3: 1.0}, **holes)
                    self.assertEqual(b["entry_price"].first_valid_index(), at)
                    self.assertEqual(b["next_entry"].to_numpy().nonzero()[0][-1], at - 1)

    def test_a_cancel_waits_too(self):
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, drop: Bool) -> Orders:
            return Orders(entry=sig, entry_type=limit(50.0), cancel=drop)
        px = np.full(9, 100.0)
        px[4] = NAN
        df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "sig": 0.0, "drop": 0.0})
        df.loc[0, "sig"], df.loc[3, "drop"] = 1.0, 1.0
        for engine in ENGINES:
            for d, first, last in ((1, 1, 4), (2, 2, 5)):  # placed at the close of `first`; cancelled after `last`
                b = quiet(Strategy(rules, "c")._stressed(delay=d).backtest, df, engine=engine).bars
                self.assertEqual(list(b["next_entry"].to_numpy().nonzero()[0]), list(range(first, last + 1)))

    def test_rows_without_prices_change_nothing(self):
        """The delayed strategy on data with rows without prices, orders on them too, is itself without those rows: what
        the broker does without a delay."""
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, sl: Price, tp: Price, lv: Price,
                  out: Bool, drop: Bool) -> Orders:
            return Orders(entry=sig, exit=out, stop=sl, target=tp, entry_type=stop(lv), cancel=drop, expire=3)

        def market(open: Price, high: Price, low: Price, close: Price, sig: Ratio, sl: Price, tp: Price,
                   out: Bool) -> Orders:
            return Orders(entry=sig, exit=out, stop=sl, target=tp, when_in_position="reverse")
        trades = 0
        for seed in range(12):
            rng = np.random.default_rng(seed)
            df = with_gaps(sf.single(T=300, seed=seed)[["open", "high", "low", "close"]], seed)
            c = sf.single(T=300, seed=seed)["close"].to_numpy()
            df = df.assign(sig=rng.choice([0.0, 0.0, 1.0, -1.0], 300), out=(rng.random(300) < 0.15).astype(float),
                           drop=(rng.random(300) < 0.1).astype(float), lv=c * (1.0 + rng.normal(0.0, 0.004, 300)))
            df["sl"] = np.where(df["sig"] < 0, c * 1.02, c * 0.98)
            df["tp"] = np.where(df["sig"] < 0, c * 0.97, c * 1.03)
            priced = df[["open", "high", "low", "close"]].notna().all(axis=1).to_numpy()
            self.assertGreater((~priced).sum(), 5)
            for fn in (rules, market):
                for d in (0, 1, 2, 5):
                    s = Strategy(fn, "gaps")
                    s = s._stressed(delay=d) if d else s
                    whole = {}
                    for engine in ENGINES:
                        cols = [k for k in df if k not in ("lv", "drop")] if fn is market else list(df)
                        a = quiet(s.backtest, df[cols], engine=engine)
                        b = quiet(s.backtest, df[cols][priced], engine=engine)
                        whole[engine] = a
                        trades += len(a.trades)
                        with self.subTest(seed=seed, fn=fn.__name__, d=d, engine=engine):
                            self.assertTrue(same(matrix(a)[priced], matrix(b)))
        self.assertGreater(trades, 1000)

    def test_the_live_orders_give_the_fills(self):
        """backtest == live as an executor sees it: a matcher that knows only each step's intents and the next bar
        makes the fills of the delayed strategy."""
        n = 0
        for seed, s, df, _ in [c for c in tc.single_corpus() if tc.tick_of(c[0]) is None][:12]:  # its matcher has no grid
            p = s._stressed(delay=2)
            steps, _ = quiet(tc.live_bars, p, df)
            n += sum(len(st.expected_fills) for st in steps)
            with self.subTest(seed=seed):
                self.assertEqual(tc.replay_failures(p, df, steps), [])
        self.assertGreater(n, 100)

    def test_the_corpus_trades(self):
        n = sum(len(quiet(s._stressed(delay=2).backtest, df, engine="python").trades) for _, s, df in cases())
        self.assertGreater(n, 400)

    def test_rules_lagged_by_hand(self):
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, sl: Price) -> Orders:
            return Orders(entry=sig, stop=sl, target=from_entry(0.02), when_in_position="reverse")

        def late(open: Price, high: Price, low: Price, close: Price, sig: Ratio, sl: Price) -> Orders:
            return Orders(entry=where(isnan(lag(sig, 2)), 0.0, lag(sig, 2)), stop=lag(sl, 2), target=from_entry(0.02),
                          when_in_position="reverse")
        df = sf.single(T=320, seed=8)
        df = df[df[["open", "high", "low", "close"]].notna().all(axis=1)].iloc[:300]  # `lag` counts every row
        rng = np.random.default_rng(8)
        df = df.assign(sig=rng.integers(-1, 2, 300).astype(float), sl=df["close"] * 0.99)
        for engine in ENGINES:
            a = quiet(Strategy(rules, "r")._stressed(delay=2).backtest, df, engine=engine)
            b = quiet(Strategy(late, "l").backtest, df, engine=engine)
            self.assertGreater(len(a.trades), 20)
            self.assertTrue(same(matrix(a), matrix(b)))

    def hand(self, d, engine="python", **cols):
        def rules(open: Price, high: Price, low: Price, close: Price, sig: Ratio, sl: Price, out: Bool,
                  moc: Bool) -> Orders:
            return Orders(entry=sig, stop=sl, exit=out, exit_on_close=lag(moc, 1))
        n = 12
        px = 100.0 + np.arange(n)
        df = pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px + 0.25, "sig": 0.0, "sl": 50.0,
                           "out": 0.0, "moc": 0.0})
        for k, at in cols.items():
            for t, v in at.items():
                df.loc[t, k] = v
        s = Strategy(rules, "hand")
        return (s._stressed(delay=d) if d else s).backtest(df, engine=engine).bars

    def test_by_hand(self):
        for engine in ENGINES:
            for d in (1, 2, 5):
                b = self.hand(d, engine, sig={0: 1.0}, out={3: 1.0})
                with self.subTest(engine=engine, d=d):
                    self.assertEqual(b["entry_price"].first_valid_index(), 1 + d)  # open[t + 1 + d]
                    self.assertEqual(b["entry_price"][1 + d], 101.0 + d)
                    self.assertEqual(b["exit_price"].first_valid_index(), 4 + d)
                    # the first `d` bars place nothing, and the stop's level is the one read `d` bars before
                    self.assertTrue((b["next_entry"][:d] == 0.0).all())
                    self.assertEqual(b["next_entry"][d], 1.0)
                    self.assertTrue(b["stop"][:1 + d].isna().all())
                    self.assertEqual(b["stop"][1 + d], 50.0)

    def test_a_market_on_close_is_not_late(self):
        for engine in ENGINES:
            b = self.hand(2, engine, sig={0: 1.0}, moc={4: 1.0})
            self.assertEqual((b["exit_price"].first_valid_index(), b["exit_price"][5]), (5, 105.25))

    def test_a_delisting_close_is_not_late(self):
        def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        px = np.full(8, 100.0)
        one = pd.DataFrame({"open": px, "high": px, "low": px, "close": px}, index=pd.date_range("2024-01-01", periods=8))
        df = pd.concat({"A": one, "B": one.iloc[:5]}, names=["i", "t"]).swaplevel().sort_index()
        for engine in ENGINES:
            res = quiet(Strategy(rules, "p", sleeves=2)._stressed(delay=2).backtest, df, engine=engine)
            b = res["B"].bars
            self.assertEqual(b["entry_price"].notna().to_numpy().nonzero()[0].tolist(), [3])
            self.assertEqual(b["exit_reason"].iloc[-1], ep.CLOSE)
            self.assertEqual(b["position"].iloc[-1], 0.0)

    def test_the_volume_reference_is_not_late(self):
        """With design 0021's cap, a delayed entry is capped by the volume of the close before its fill, not of the
        one that decided it (the planted bug "delayed `open_volume`")."""
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio) -> Orders:
            return Orders(entry=sig)
        px = np.full(8, 10.0)
        df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 100.0 * np.arange(1.0, 9.0),
                           "sig": [0.0, 1.0] + [0.0] * 6})
        s = Strategy(rules, "v", size=units(1000), capacity=Capacity(0.5))._stressed(delay=2)
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            self.assertEqual((b["entry_qty"].first_valid_index(), b["entry_qty"][4]), (4, 0.5 * 400.0))


class AcrossASplit(unittest.TestCase):
    """An order decided before a split and still waiting in the delay: its prices are put in the new shares, as the
    broker does with a pending order (design 0020, §6.3), so a 2-for-1 split changes nothing but the share count."""

    @staticmethod
    def strategy(kind, splits):
        P = Price

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, a: P, b: P, c: P) -> Orders:
            kw = {"levels": dict(stop=a, target=b, breakeven=c),
                  "limit": dict(stop=a, target=b, entry_type=limit(c)),
                  "stop": dict(stop=a, target=b, entry_type=stop(b), expire=3),
                  "stop_limit": dict(stop=a, entry_type=stop_limit(c, b)),
                  "ratios": dict(stop=from_entry(-0.02), target=from_entry(0.03)),
                  "trail": dict(stop=trail(close - a, activate=c), target=b),
                  "floor": dict(stop=a, breakeven=Breakeven(c, offset=(c - close) * 0.25))}[kind]
            return Orders(entry=sig, **kw)
        return Strategy(rules, kind, size=units(8), splits=splits)

    @staticmethod
    def frame(seed, T=200):
        rng = np.random.default_rng(seed)
        c = 128.0 + np.cumsum(rng.integers(-8, 9, T)) * 0.25
        o = np.r_[c[0], c[:-1]] + rng.integers(-2, 3, T) * 0.25
        return pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.5, "low": np.minimum(o, c) - 0.5, "close": c,
                             "sig": rng.choice([0.0, 0.0, 1.0], T), "a": c - rng.integers(4, 12, T) * 0.25,
                             "b": c + rng.integers(4, 16, T) * 0.25, "c": c + rng.integers(1, 6, T) * 0.25})

    def failures(self, engine):
        out = []
        for kind in ("levels", "limit", "stop", "stop_limit", "ratios", "trail", "floor"):
            for d in (1, 3):
                df = self.frame(d + 5)
                plain = quiet(self.strategy(kind, False)._stressed(delay=d).backtest, df, engine=engine)
                split, f = np.ones(len(df)), np.ones(len(df))
                for t in range(9, len(df), 17):
                    split[t] = 2.0 if (t // 17) % 2 == 0 else 0.5
                f = np.cumprod(split)
                adj = df.copy()
                for k in ("open", "high", "low", "close", "a", "b", "c"):
                    adj[k] = df[k] / f
                res = quiet(self.strategy(kind, True)._stressed(delay=d).backtest, adj.assign(_split=split), engine=engine)
                # `units(8)` would be 8 of the new shares: only the trades' bars and prices are compared
                a, b = plain.bars, res.bars
                got = [np.array_equal(a[k].to_numpy(), b[k].to_numpy() * f, equal_nan=True)
                       for k in ("entry_price", "exit_price", "stop", "target", "entry_limit", "entry_stop")]
                if not all(got) or len(plain.trades) < 5:
                    out.append((kind, d, got, len(plain.trades)))
        return out

    def test_it_changes_nothing(self):
        for engine in ENGINES:
            self.assertEqual(self.failures(engine), [])

    def test_waiting_prices_left_in_the_old_shares(self):
        with mock.patch.object(ep.Broker, "_split_row", lambda self, row, q, side, bracket: None):
            self.assertNotEqual(self.failures("python"), [])

    def test_levels_go_back_on_a_tick_grid_by_direction(self):
        P = Price(tick=0.01)

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, sl: P, tp: P) -> Orders:
            return Orders(entry=sig, stop=sl, target=tp, frozen=True)
        for side, stop_, target in ((1.0, 33.33, 33.34), (-1.0, 33.34, 33.33)):  # 100.00 / 3, away from the price
            px = np.array([100.0, 100.0, 33.33, 33.33, 33.33])
            df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "sig": [side, 0.0, 0.0, 0.0, 0.0],
                               "sl": 100.0, "tp": 100.0, "_split": [1.0, 1.0, 3.0, 1.0, 1.0]})
            s = Strategy(rules, "t", splits=True)._stressed(delay=2)
            for engine in ENGINES:
                b = quiet(s.backtest, df, engine=engine).bars
                self.assertEqual((b["stop"][3], b["target"][3]), (stop_, target))


    def test_the_side_of_a_waiting_level(self):
        """110.00 / 3 is 36.666...: a short's stop is reached by a rise, so it goes to 36.67, a long's to 36.66. A row
        without its own entry takes the side of the trade its levels will act on. By hand."""
        P = Price(tick=0.01)

        def first_stop(policy, d, sig, out=(), level=3, split=4, resting=None, lv=100.0, frozen=False):
            def fn(open: P, high: P, low: P, close: P, sig: Ratio, out: Bool, sl: P, lv: P) -> Orders:
                return Orders(entry=sig, exit=out, stop=sl, when_in_position=policy, frozen=frozen,
                              entry_type="market" if resting is None else resting(lv))
            n = 12
            df = pd.DataFrame({k: np.where(np.arange(n) < split, 100.0, 33.0) for k in ("open", "high", "low", "close")})
            df = df.assign(sig=0.0, out=0.0, lv=lv, sl=NAN, _split=1.0)
            for t, v in sig.items():
                df.loc[t, "sig"] = v
            df.loc[list(out), "out"] = 1.0
            df.loc[level, "sl"], df.loc[split, "_split"] = 110.0, 3.0  # one row has a level
            got = {quiet(Strategy(fn, "side", splits=True)._stressed(delay=d).backtest, df, engine=e).bars["stop"]
                   .dropna().iloc[0] for e in ENGINES}
            self.assertEqual(len(got), 1)
            return got.pop()
        short, long_ = 36.67, 36.66
        for policy, d, sig, more, want in (
                ("ignore", 1, {0: -1.0}, {}, short), ("ignore", 1, {0: 1.0}, {}, long_),  # the position's side
                ("ignore", 1, {2: -1.0}, {}, short), ("ignore", 1, {2: 1.0}, {}, long_),  # the pending order's
                ("ignore", 2, {2: -1.0}, {}, short), ("ignore", 3, {1: -1.0}, {}, short),  # an entry's ahead of it
                ("ignore", 2, {2: 1.0}, {}, long_),
                ("reverse", 1, {0: 1.0, 2: -1.0}, {}, short), ("reverse", 1, {0: -1.0, 2: 1.0}, {}, long_),  # reversals,
                ("reverse", 2, {0: 1.0, 2: -1.0}, {}, short), ("reverse", 3, {0: 1.0, 2: -1.0}, {}, short),  # and waiting
                # an entry the policy ignores changes no side, on a row ahead of the level's or on its own
                ("ignore", 2, {0: 1.0, 2: -1.0}, {}, long_), ("ignore", 1, {0: -1.0, 3: 1.0}, {}, short),
                ("ignore", 1, {0: 1.0, 3: -1.0}, {}, long_), ("ignore", 1, {0: -1.0, 3: -1.0}, {}, short),
                ("ignore", 3, {0: -1.0, 3: 1.0}, {}, short),
                # ... but one an exit on an earlier row makes room for is taken: its own side, with frozen levels
                ("ignore", 2, {0: 1.0, 3: -1.0}, {"out": (2,), "frozen": True}, short),
                ("ignore", 1, {3: -1.0}, {"frozen": True}, short), ("ignore", 1, {3: 1.0}, {"frozen": True}, long_),
                # an exit ahead of the entry: the long is closed, and the short taken
                ("ignore", 3, {0: 1.0, 3: -1.0}, {"out": (2,), "level": 4, "split": 5}, short),
                ("ignore", 1, {2: -1.0}, {"resting": limit, "lv": 90.0}, short), ("ignore", 2, {2: -1.0}, {"resting": stop}, short)):
            with self.subTest(policy=policy, d=d, sig=sig, **more):
                self.assertEqual(first_stop(policy, d, sig, **more), want)

    def test_the_side_of_a_waiting_level_at_random(self):
        """On random rules with splits, reversing or not, each stop is the level given `d` bars before in the new shares, back
        on the grid by the side of the position it protects."""
        P = Price(tick=0.01)

        def rules(policy):
            def fn(open: P, high: P, low: P, close: P, sig: Ratio, out: Bool, sl: P) -> Orders:
                return Orders(entry=sig, exit=out, stop=sl, when_in_position=policy)
            return fn
        checked, ignored = 0, 0
        for policy, seed in [(p, n) for p in ("reverse", "ignore") for n in range(12)]:
            rng, T, d = np.random.default_rng(seed), 300, 1 + seed % 4
            q = np.where(rng.random(T) < 0.12, rng.choice([3.0, 1.5, 7.0, 1.0 / 3.0], T), 1.0)
            cents = np.round(20000.0 / np.cumprod(q) + 500.0)
            px = cents / 100.0
            df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "_split": q,
                               "sig": rng.choice([0.0] * 6 + [1.0, -1.0], T), "out": (rng.random(T) < 0.06) * 1.0})
            sl = np.round(cents * rng.uniform(0.8, 1.2, T))
            df["sl"] = sl / 100.0
            for engine in ENGINES:
                b = quiet(Strategy(rules(policy), "r", splits=True)._stressed(delay=d).backtest, df, engine=engine).bars
                for t in range(d, T):
                    side, qs = b["position"][t], q[t - d + 1:t + 1]
                    if side == 0.0 or b["next_entry"][t] != 0.0 or (qs != 1.0).sum() != 1:  # one split: one rounding
                        continue
                    if policy == "ignore":
                        at = t - d + 1 + int(np.flatnonzero(qs != 1.0)[0])
                        if (b["exit_reason"][at:t + 1] == ep.STOP).any():
                            continue  # a stop filled after the split: nobody could know then which entry is taken
                        ignored += df["sig"][t - d] == -side
                    exact = Fraction(int(sl[t - d])) / Fraction(qs.prod()).limit_denominator(100)
                    want = math.floor(exact) if side > 0.0 else math.ceil(exact)
                    checked += 1
                    with self.subTest(policy=policy, seed=seed, t=t, engine=engine):
                        self.assertEqual(round(b["stop"][t] * 100.0), want)
        self.assertGreater(checked, 600)
        self.assertGreater(ignored, 40)

    def test_a_stop_limits_rounding_cannot_cross_it(self):
        """A stop-limit with both levels at one price: a split's rounding keeps the limit on its stop's side, as it does
        for one already resting, whatever form each level has. So it's placed, not refused (W0955)."""
        P = Price(tick=0.01)
        from weir import as_float

        def rules(kind):
            def fn(open: P, high: P, low: P, close: P, sig: Ratio, lv: P) -> Orders:
                a, b = (as_float(lv) if k == "f" else lv for k in kind)
                return Orders(entry=sig, entry_type=stop_limit(a, b))
            return fn
        for side in (1.0, -1.0):
            px = np.array([100.0, 100.0, 33.0, 33.0, 33.0]) if side > 0.0 else np.array([100.0, 100.0, 34.0, 34.0, 34.0])
            df = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "sig": [side, 0.0, 0.0, 0.0, 0.0],
                               "lv": 100.0, "_split": [1.0, 1.0, 3.0, 1.0, 1.0]})
            want = 33.34 if side > 0.0 else 33.33
            for kind in ("tt", "tf", "ft", "ff"):
                s = Strategy(rules(kind), "sl", splits=True)._stressed(delay=2)
                for engine in ENGINES:
                    b = quiet(s.backtest, df, engine=engine).bars
                    with self.subTest(side=side, kind=kind, engine=engine):
                        self.assertEqual(b["stop_limit_refused"].sum(), 0.0)
                        self.assertEqual((b["entry_stop"][2], b["entry_limit"][2]), (want, want))


# ----------------------------------------------------------------------------- the worst fill (§3.3)
def worst_reference(s, df, b, plain_levels) -> list:
    """§3.3's table, apart from the broker: every fill's price before costs, from the bar and the levels the broker
    showed at the last close. Off a tick grid, with a constant adverse move, without margin or fill-bar brackets."""
    out = []
    a = s.costs.slippage + s.costs.half_spread
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    v = {k: b[k].to_numpy() for k in b.columns}
    for t in range(1, len(b)):
        for slot, px in (("exit", v["exit_price"][t]), ("exit2", v["exit2_price"][t])):
            if np.isnan(px):
                continue
            held = v["position"][t - 1] if slot == "exit" and v["position"][t - 1] != 0.0 else v["entry_qty"][t]
            side = 1.0 if held > 0.0 else -1.0
            why = v[f"{slot}_reason"][t]
            extreme = l[t] if side > 0.0 else h[t]
            if why in (ep.EXIT, ep.REVERSE, ep.REST, ep.STOP):
                raw = extreme
            elif why == ep.CLOSE:
                raw = c[t]
            else:  # a target: its level, or the open beyond it, and then the bar never reached the stop
                lv, st = v["target"][t - 1], v["stop"][t - 1]
                raw = max(lv, o[t]) if side > 0.0 else min(lv, o[t])
                if raw == lv and (l[t] <= st if side > 0.0 else h[t] >= st):
                    out.append((t, "the stop didn't come first"))
            if abs(raw - side * a - px) > 1e-9:
                out.append((t, slot, why, px, raw))
        px = v["entry_price"][t]
        if not np.isnan(px):
            side = 1.0 if v["entry_qty"][t] > 0.0 else -1.0
            lim, trig = v["entry_limit"][t - 1], v["entry_stop"][t - 1]
            raw = h[t] if side > 0.0 else l[t]
            if np.isnan(trig) and not np.isnan(lim):
                raw = min(lim, o[t]) if side > 0.0 else max(lim, o[t])
            if abs(raw + side * a - px) > 1e-9:
                out.append((t, "entry", px, raw))
    return out


class WorstFill(unittest.TestCase):
    WIDE = (100.0, 103.0, 98.0, 101.0)

    def run_(self, rows, engine="python", tick=None, slip=0.25, **kw):
        """``rows``: (open, high, low, close), then the orders decided at its close."""
        P = Price if tick is None else Price(tick=tick)

        def rules(open: P, high: P, low: P, close: P, sig: Ratio, out: Bool, sl: P, tp: P, lim: P, trig: P,
                  moc: Bool) -> Orders:
            et = {"limit": lambda: limit(lim), "stop": lambda: stop(trig),
                  "stop_limit": lambda: stop_limit(trig, lim)}.get(kw.get("entry", ""), lambda: "market")()
            return Orders(entry=sig, exit=out, stop=sl, target=tp, entry_type=et, exit_on_close=lag(moc, 1),
                          when_in_position=kw.get("policy", "ignore"), exits_on_fill_bar=kw.get("fill_bar", False))
        d = [dict(zip(("open", "high", "low", "close"), r[0])) | {"sig": 0.0, "out": 0.0, "sl": NAN, "tp": NAN,
                                                                  "lim": NAN, "trig": NAN, "moc": 0.0} | r[1]
             for r in rows]
        costs = Costs(slippage=slip) if tick is None else Costs(slippage_ticks=int(round(slip / tick)))
        s = Strategy(rules, "hand", costs=costs)
        return quiet(s._stressed(worst_fill=True).backtest, pd.DataFrame(d), engine=engine).bars

    def table(self, engine, tick):
        """Each row of §3.3, (what, the price, the price wanted)."""
        W, run = self.WIDE, lambda rows, **kw: self.run_(rows, engine, tick, **kw)  # noqa: E731
        out = []
        for side, hi, lo in ((1.0, 103.25, 97.75), (-1.0, 97.75, 103.25)):
            b = run([(W, {"sig": side}), (W, {"out": 1.0}), (W, {})])
            out += [("market entry", b["entry_price"][1], hi), ("market exit", b["exit_price"][2], lo)]
            b = run([(W, {"sig": side}), (W, {"sig": -side}), (W, {})], policy="reverse")
            out += [("a reversal's close", b["exit_price"][2], lo), ("its entry", b["entry_price"][2], lo)]
            b = run([(W, {"sig": side}), (W, {"moc": 1.0}), (W, {})])
            out.append(("market-on-close", b["exit_price"][2], 101.0 - side * 0.25))
        far = {"sl": 99.0, "tp": 102.0}
        for what, bar, px, why in (
                ("a stop crossed", (100.0, 101.0, 97.0, 98.0), 96.75, ep.STOP),
                ("a stop gapped", (98.5, 101.0, 97.0, 98.0), 96.75, ep.STOP),
                ("a target", (100.0, 102.5, 99.5, 100.0), 101.75, ep.TARGET),
                ("a target gapped", (102.5, 104.0, 97.0, 98.0), 102.25, ep.TARGET),
                ("both, the high nearer", (100.0, 102.0, 97.0, 98.0), 96.75, ep.STOP),
                ("both, the low nearer", (100.0, 104.0, 98.5, 98.75), 98.25, ep.STOP)):
            b = run([(W, {"sig": 1.0}), (W, far), (bar, {})])
            out += [(what, b["exit_price"][2], px), (what + ": reason", b["exit_reason"][2], why)]
        b = run([(W, {"sig": -1.0}), (W, {"sl": 102.0, "tp": 99.0}), ((100.0, 103.5, 98.5, 100.0), {})])
        out += [("a short's stop first", b["exit_price"][2], 103.75)]
        for entry, side, lim, trig, px in (
                ("limit", 1.0, 99.0, NAN, 99.0), ("limit", 1.0, 101.0, NAN, 100.0), ("limit", -1.0, 102.0, NAN, 102.0),
                ("stop", 1.0, NAN, 102.0, 103.0), ("stop", 1.0, NAN, 99.0, 103.0), ("stop", -1.0, NAN, 99.0, 98.0),
                ("stop_limit", 1.0, 102.5, 102.0, 102.5), ("stop_limit", 1.0, 104.0, 102.0, 103.0),
                ("stop_limit", 1.0, 99.5, 99.0, 99.5), ("stop_limit", -1.0, 98.5, 99.0, 98.5)):
            b = run([(W, {"sig": side, "lim": lim, "trig": trig}), (W, {})], entry=entry)
            out.append((f"{entry} {side} {lim} {trig}", b["entry_price"][1], px + side * 0.25))
        # a fill-bar bracket: the stop at the low, though its bar went to the target first
        b = run([(W, {"sig": 1.0, "sl": 99.0, "tp": 102.0}), ((100.0, 102.0, 97.0, 98.0), {})], fill_bar=True)
        out.append(("a stop on the entry's bar", b["exit_price"][1], 96.75))
        return out

    def test_the_table(self):
        for engine in ENGINES:
            for tick in (None, 0.25):
                with self.subTest(engine=engine, tick=tick):
                    self.assertEqual([x for x in self.table(engine, tick) if x[1] != x[2]], [])

    def test_a_carried_rest(self):
        """Design 0021's rest: the rest of a capped exit fills at the next bar's low, with that bar's impact."""
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, out: Bool) -> Orders:
            return Orders(entry=sig, exit=out)
        W = np.array([self.WIDE] * 5)
        df = pd.DataFrame(W, columns=["open", "high", "low", "close"]).assign(
            volume=[1000.0, 600.0, 1000.0, 1000.0, 1000.0], sig=[1.0, 0.0, 0.0, 0.0, 0.0], out=[0.0, 1.0, 0.0, 0.0, 0.0])
        s = Strategy(rules, "rest", size=units(100), capacity=Capacity(0.1))._stressed(worst_fill=True)
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            self.assertEqual(b["exit_qty"][2:4].tolist(), [-60.0, -40.0])
            self.assertEqual(b["exit_reason"][2:4].tolist(), [ep.EXIT, ep.REST])
            self.assertEqual(b["exit_price"][2:4].tolist(), [98.0, 98.0])

    def test_the_reference_on_random_strategies(self):
        n = 0
        for name, s, df in cases():
            params = next(x for x in s.ir.nodes if x.op == "broker").params
            if name.startswith("wide") and (s.capacity is not None or s.margin is not None or ep.broker_fill_bar(params)
                                            or ep.broker_percent_costs(params) or ep.broker_costs(params)["tick"]):
                continue
            res = quiet(s._stressed(worst_fill=True).backtest, df, engine="python")
            n += len(res.trades)
            with self.subTest(name):
                self.assertEqual(worst_reference(s, df, res.bars, None), [])
        self.assertGreater(n, 200)

    def test_a_liquidation_keeps_its_rule(self):
        """§9: a run that hits a margin call is liquidated by design 0022's rules: at the level, not at the low."""
        seen = 0
        for _, s, df in cases():
            if s.margin is None:
                continue
            res = quiet(s._stressed(worst_fill=True).backtest, df, engine="python")
            b = res.bars
            for t in np.flatnonzero(b["exit_reason"].to_numpy() == ep.LIQUIDATION):
                if np.isnan(b["entry_price"].iloc[t]) and b["position"].iloc[t - 1] > 0.0:
                    level = min(b["liq_price"].iloc[t - 1], df["open"].iloc[t])
                    self.assertLessEqual(abs(b["exit_price"].iloc[t] - level), 0.02 * level)
                    self.assertGreaterEqual(level, df["low"].iloc[t])
                    seen += 1
        self.assertGreater(seen, 3)

    def test_account_rules(self):
        """Design 0037, §9: the worst fill moves the fills, and the account's checks follow them."""
        from weir.account_rules import DailyLoss, MaxDrawdown
        bar = ta.bar
        # a stop crossed at 95 fills at the bar's low, 80: the $420 it loses at $20 a point is past the daily limit
        # of $300, which the $100 at its level is not. The account level, 86, is further than the stop
        rows = [bar(100, sig=1.0, lvl=95.0), bar(100, 101, 99, 100, lvl=95.0), bar(100, 101, 80, 90, lvl=95.0),
                bar(90), bar(90)]
        s, df, plain = ta.hand(rows, ta.utc(daily_loss=DailyLoss(300)), stop=True)
        for engine in ENGINES:
            b = quiet(s._stressed(worst_fill=True).backtest, df, engine=engine).bars
            self.assertEqual((b["entry_price"].iloc[1], b["exit_price"].iloc[2], b["exit_reason"].iloc[2]),
                             (101.0, 80.0, ep.STOP))
            self.assertEqual(b["eval_event"].iloc[2], ep.EV_DAILY)
        self.assertEqual((plain.bars["exit_price"].iloc[2], plain.bars["eval_event"].iloc[2]), (95.0, 0.0))
        # the account's level keeps its price, as a liquidation does; a flatten due at the next open is a market order
        rows = [bar(100, sig=1.0), bar(100), bar(100, 101, 60, 90), bar(90)]
        s, df, _ = ta.hand(rows, ta.utc(daily_loss=DailyLoss(300)))
        for engine in ENGINES:
            b = quiet(s._stressed(worst_fill=True).backtest, df, engine=engine).bars
            self.assertEqual((b["exit_price"].iloc[2], b["exit_reason"].iloc[2]), (85.0, ep.ACCOUNT_EXIT))
        rows = [bar(100, sig=1.0), bar(100), bar(96, 97, 91, 95), bar(95)]
        times = pd.DatetimeIndex(["2024-01-02 19:00", "2024-01-02 20:00", "2024-01-02 23:00", "2024-01-03 00:00"],
                                 tz="UTC")  # the gap goes past the flat-by instant
        s, df, plain = ta.hand(rows, ta.utc(max_drawdown=MaxDrawdown(1000), flat_by="22:30"), times=times)
        self.assertEqual((plain.bars["exit_reason"].iloc[2], plain.bars["exit_price"].iloc[2]), (ep.FLAT_TIME, 96.0))
        for engine in ENGINES:
            b = quiet(s._stressed(worst_fill=True).backtest, df, engine=engine).bars
            self.assertEqual((b["exit_reason"].iloc[2], b["exit_price"].iloc[2], b["rule_fill"].iloc[2]),
                             (ep.FLAT_TIME, 91.0, 91.0))

    def test_live_and_save_refuse_it(self):
        s, p = (sf.orders_factory(1, sleeves=n)._stressed(worst_fill=True) for n in (None, 3))
        for engine in ENGINES:
            with self.assertRaisesRegex(ValueError, "worst price"):
                s.live(engine=engine)
            with self.assertRaisesRegex(ValueError, "worst price"):
                p.live(universe=["A"], engine=engine)
        with tempfile.TemporaryDirectory() as d:
            for x in (s, p, s._stressed(delay=1)):
                with self.assertRaisesRegex(WeirError, "W0501"):
                    x.save(os.path.join(d, "x.weir-ir"))
            self.assertEqual(os.listdir(d), [])

    def test_intra_bar_causality_sees_it(self):
        """Design 0021's test (§3.6 there): a fill at the open doesn't move with the rest of its bar. The delay keeps
        that; the worst fill, a bound, breaks it, so the test is known to see it."""
        some = [(seed, s, df, res) for seed, s, df, res in tc.single_corpus() if tc.tick_of(seed) is None][:6]
        late = [(seed, s._stressed(delay=2), df) for seed, s, df, _ in some]
        self.assertGreater(tc.intra_bar_check([(a, s, df, quiet(s.backtest, df, engine="python")) for a, s, df in late]), 5)
        worst = [(seed, s._stressed(worst_fill=True), df) for seed, s, df, _ in some]
        with self.assertRaisesRegex(AssertionError, "a fill at the open moved"):
            tc.intra_bar_check([(a, s, df, quiet(s.backtest, df, engine="python")) for a, s, df in worst])


# ----------------------------------------------------------------------------- the guarantees
class Guarantees(unittest.TestCase):
    HOW = ({"delay": 1}, {"delay": 3}, {"worst_fill": True}, {"delay": 2, "worst_fill": True, "costs_x": 2})

    @unittest.skipUnless("rust" in ENGINES, "needs the Rust engine")
    def test_rust_equals_python(self):
        for i, (name, s, df) in enumerate(cases() + panel_cases() + account_cases() + margin_cases()):
            p = s._stressed(**self.HOW[i % 4])
            with self.subTest(name, how=self.HOW[i % 4]):
                self.assertTrue(same(matrix(quiet(p.backtest, df, engine="rust")),
                                     matrix(quiet(p.backtest, df, engine="python"))))

    def test_batch_equals_live(self):
        for i, (name, s, df) in enumerate(cases()[::3]):
            p = s._stressed(delay=1 + i % 3)
            for engine in ENGINES:
                want = quiet(p.backtest, df, engine=engine)
                live = p.live(engine=engine)
                own = [n for n, _ in p.inputs]
                steps = [quiet(live.update, **{n: r[n] for n in own}) for r in df.to_dict("records")]
                with self.subTest(name, engine=engine):
                    self.assertTrue(same([[st.values[k] for k in p.bar_columns] for st in steps], matrix(want)))

    def test_live_panels_and_the_log(self):
        some = [(seed, s._stressed(delay=2), df) for seed, s, df, _ in tm.panel_corpus()[:4]]
        for engine in ENGINES:
            self.assertEqual(quiet(tm.check_live, some, engine), [])

    def test_causality(self):
        rng = np.random.default_rng(4)
        for seed, s, df, _ in tm.wide_corpus()[:10]:
            p = s._stressed(delay=2)
            cut = int(rng.integers(5, len(df)))
            noisy = tm.perturb(df, np.arange(len(df)) > cut, np.random.default_rng(seed), tm.wide(seed)[1])
            for engine in ENGINES:
                a, b = (matrix(quiet(p.backtest, x, engine=engine))[:cut + 1] for x in (df, noisy))
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(same(a, b))

    def snapshot_failures(self):
        out = []
        pairs = [(a, b) for a in ENGINES for b in ENGINES]
        for i, (name, s, df) in enumerate(cases()[::5]):
            d = (3, 5, 8)[i % 3]
            p = s._stressed(delay=d)
            data = {n: df[n].to_numpy() for n, _ in p.inputs}
            engine, cont = pairs[i % len(pairs)]
            for k in (0, 1, d - 1, d, d + 1, 97 + i):  # inside the first `d` bars, and after them
                try:
                    bad = ts.split_mismatch(p, data, k, engine, cont)
                except Exception as e:  # noqa: BLE001 (a planted bug may make the restore itself fail)
                    bad = str(e)
                if bad is not None:
                    out.append((name, k, bad))
        return out

    def test_snapshots(self):
        self.assertEqual(self.snapshot_failures(), [])

    def test_snapshots_with_account_rules(self):
        for i, (name, s, df) in enumerate(account_cases()[::4]):
            p = s._stressed(delay=4)
            for engine in ENGINES:
                want = matrix(quiet(p.backtest, df, engine=engine))
                for k in (2, 5, 90 + i):
                    live = p.live(engine=engine)
                    quiet(live.warmup, df.iloc[:k])
                    again = load_state(p, live.state_bytes(), engine=ENGINES[-1])
                    with self.subTest(name, k=k, engine=engine):
                        self.assertTrue(same(matrix(quiet(again.warmup, df.iloc[k:])), want[k:]))

    def test_panel_snapshots(self):
        for i, (seed, s, df, _) in enumerate(tm.panel_corpus()[:4]):
            for k in (2, 40):
                self.assertIsNone(ts.panel_split_mismatch(s._stressed(delay=4), df, k, ENGINES[i % len(ENGINES)],
                                                          ENGINES[-1]))

    def test_a_line_not_saved(self):
        save = ep.Broker.save

        def forget(self, w):
            line, self.line = self.line, [list(r) for r in ep.Broker(PARAMS).line]
            save(self, w)
            self.line = line
        PARAMS = next(n for n in sf.orders_factory(0)._stressed(delay=3).ir.nodes if n.op == "broker").params
        p = sf.orders_factory(0)._stressed(delay=3)
        df = sf.single(T=260, seed=0)
        data = {n: df[n].to_numpy() for n, _ in p.inputs}
        with mock.patch.object(ep.Broker, "save", forget):
            bad = [k for k in range(1, 260, 7) if ts.split_mismatch(p, data, k, "python", "python") is not None]
        self.assertTrue(bad)

    def test_a_line_out_of_range_is_refused(self):
        p = sf.orders_factory(0)._stressed(delay=3)
        live = p.live(engine="python")
        for r in sf.single(T=5, seed=0).to_dict("records"):
            live.update(**r)
        br = next(f for f in live._stream.rows.fns if isinstance(getattr(f, "__self__", f), ep.Broker))
        br = getattr(br, "__self__", br)
        for at in (3, -1, -0.0):
            br.d_at = at
            state = live.state_bytes()
            for engine in ENGINES:
                with self.subTest(at=at, engine=engine), self.assertRaisesRegex(Exception, "delay line out of range"):
                    load_state(p, state, engine=engine)


# ----------------------------------------------------------------------------- what a result computes from its bars
class Results(unittest.TestCase):
    def test_excursions_of_a_delayed_strategy(self):
        """They are the lagged rules', whose order args are in the program."""
        for i, (name, s, df) in enumerate(cases()[::4] + panel_cases()[::3]):
            d = 1 + i % 3
            a = quiet(s._stressed(delay=d).backtest, df, engine="python")
            b = quiet(lagged(s, d).backtest, df, engine="python")
            with self.subTest(name):
                pd.testing.assert_frame_equal(quiet(a.excursions, df), quiet(b.excursions, df), check_exact=True)

    def test_excursions_of_a_warmup_that_continues_another(self):
        for name, s, df in cases()[1:24:5]:
            p, q = s._stressed(delay=3), lagged(s, 3)
            for engine in ENGINES:
                got = []
                for x in (p, q):
                    live = x.live(engine=engine)
                    quiet(live.warmup, df.iloc[:120])
                    rest = quiet(live.warmup, df.iloc[120:])
                    got.append(quiet(rest.excursions, df.iloc[120:]))
                with self.subTest(name, engine=engine):
                    pd.testing.assert_frame_equal(*got, check_exact=True)

    def test_excursions_across_splits(self):
        import stressed_golden_program as g
        df = g.frame()
        res = quiet(g.strategy().backtest, df, engine="python")
        ex = quiet(res.excursions, df)
        self.assertEqual(len(ex), len(res.trades))
        self.assertTrue((ex["mae"] * ex["side"] <= ex["fill_price"] * ex["side"] + 1e-9).all())

    def test_the_worst_fill_has_none(self):
        df = sf.single(T=100, seed=1)
        res = quiet(sf.orders_factory(1)._stressed(worst_fill=True).backtest, df)
        with self.assertRaisesRegex(ValueError, "isn't defined for the worst fill"):
            res.excursions(df)

    def test_costs(self):
        """``res.costs()`` adds up to what the fills paid: the trades' P&L before costs less their costs. With
        capacity it rebuilds each fill's impact from its price, and raises where that isn't the broker's."""
        n = 0
        corpus = cases() + [(f"capacity {seed}", s, df) for seed, s, df, _ in tc.single_corpus()[:12]]
        corpus += margin_cases()
        for name, s, df in corpus:
            for how in ({"worst_fill": True}, {"delay": 2}):
                res = quiet(s._stressed(**how).backtest, df, engine="python")
                try:
                    c = quiet(res.costs)
                except ValueError as e:
                    self.assertIn("exits_on_fill_bar", str(e))  # as without the stress
                    continue
                n += s.capacity is not None and len(c) > 0
                self.assertFalse(c["total"].isna().any(), name)
        self.assertGreater(n, 8)


# ----------------------------------------------------------------------------- the goldens
class Goldens(unittest.TestCase):
    """``tests/golden/v29_*`` were written once from ``stressed_golden_program``: its programs and data still match
    them. (``cargo test`` checks that Rust reproduces them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    @staticmethod
    def bits(text):
        return np.array([int(v, 16) for v in text.split()], dtype=np.uint64).view(np.float64)

    def text(self, prog, g):
        with open(os.path.join(HERE, "golden", prog.name + ".weir-ir"), encoding="utf-8") as f:
            strip = lambda t: [x for x in t.splitlines() if not x.startswith(("#", "writer "))]  # noqa: E731
            self.assertEqual(strip(f.read()), strip(g.saved_text(prog)))

    def test_one_instrument(self):
        import stressed_golden_program as g
        for prog, cols in (g.columns(), g.worst_columns()):
            self.text(prog, g)
            out = np.asarray(prog._program(None).batch(cols))
            golden = self.lines(prog.name + ".golden")
            self.assertEqual(len(golden), len(cols[0]))
            for i, line in enumerate(golden):
                ins, outs = line.split("->")
                self.assertTrue(same(self.bits(ins), [c[i] for c in cols]), i)
                self.assertTrue(same(self.bits(outs), out[:, i]), i)

    def test_the_panel(self):
        import stressed_golden_program as g
        prog, grids, presence = g.panel_columns()
        self.text(prog, g)
        cube = np.asarray(prog._program(None).batch_panel(grids, presence))
        golden = self.lines(prog.name + ".panel-golden")
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            ins, outs = rest.split("->")
            self.assertTrue(same(self.bits(ins), [c[r, lane] for c in grids]))
            self.assertTrue(same(self.bits(outs), cube[:, r, lane]))


# ----------------------------------------------------------------------------- planted bugs (§6)
class PlantedBugs(unittest.TestCase):
    def delay_failures(self):
        try:
            return oracle_failures(cases()[:12], "python")
        except Exception as e:  # noqa: BLE001
            return [str(e)]

    def table(self):
        return [x for x in WorstFill().table("python", None) if x[1] != x[2]]

    def test_the_checks_pass_without_a_bug(self):
        self.assertEqual((self.delay_failures(), self.table()), ([], []))

    def test_the_line_read_a_bar_early(self):
        def bug(self, args):
            args = list(args)
            at = (self.d_at + 1) % self.delay
            waiting = self.line[at]
            self.line[self.d_at] = [args[p] for p in self.d_pos]
            self.d_at = at
            for p, v in zip(self.d_pos, waiting):
                args[p] = v
            return args
        with mock.patch.object(ep.Broker, "_delayed", bug):
            self.assertTrue(self.delay_failures())

    def test_a_line_that_moves_without_prices(self):
        """The review's first finding: an order whose turn comes on a row without prices was lost."""
        def bug(self, args):
            args = list(args)
            waiting, self.line[self.d_at] = self.line[self.d_at], [args[p] for p in self.d_pos]
            self.d_at = (self.d_at + 1) % self.delay
            for p, v in zip(self.d_pos, waiting):
                args[p] = v
            return args
        with mock.patch.object(ep.Broker, "_delayed", bug):
            self.assertTrue(oracle_failures(cases()[:12], "python", gaps=True))
            self.assertEqual(oracle_failures([(n, s, df.dropna(subset=["open", "high", "low", "close"]))
                                              for n, s, df in cases()[:12]], "python"), [])

    def test_the_market_on_close_delayed(self):
        real = ep.broker_order_args
        with mock.patch.object(ep, "broker_order_args", lambda p: real(p)[:5] + (9,) + real(p)[5:]), \
                mock.patch.object(ep.Broker, "_order_fields", staticmethod(lambda flags: (0, 1, 2, 3, 4, 1, 5))):
            b = Delay().hand(2, sig={0: 1.0}, moc={4: 1.0})
        self.assertNotEqual(b["exit_price"].first_valid_index(), 5)

    def test_an_exit_before_the_first_decision(self):
        """The account is flat then, so no output can show it: the args are checked themselves."""
        params = next(n for n in sf.orders_factory(0)._stressed(delay=2).ir.nodes if n.op == "broker").params

        def first():
            br = ep.Broker(params)
            return [br._delayed([7.0] * 11)[4:11] for _ in range(3)]
        want = [[0.0, 0.0, NAN, NAN, NAN, 7.0, NAN]] * 2 + [[7.0] * 7]
        self.assertTrue(same(first(), want))
        with mock.patch.object(ep, "DELAY_EMPTY", (0.0, 1.0) + ep.DELAY_EMPTY[2:]):
            self.assertFalse(same(first(), want))

    def test_the_worst_fill_on_a_target(self):
        real = ep.Broker._close

        def bug(self, px, reason, out, *rest):
            return real(self, self.bar_low if reason == ep.TARGET else px, reason, out, *rest)
        step = ep.Broker.step

        def stepping(self, args):
            self.bar_low = args[2]
            return step(self, args)
        with mock.patch.object(ep.Broker, "_close", bug), mock.patch.object(ep.Broker, "step", stepping):
            self.assertTrue(any(x[0].startswith("a target") for x in self.table()))

    def test_both_touched_still_nearer_the_open(self):
        with mock.patch.object(ep, "worst_exit_at", ep.path_exit_at):
            self.assertTrue(any(x[0].startswith("both, the high nearer") for x in self.table()))

    def test_the_delay_not_carried_through_with_entries(self):
        real = Strategy.with_entries

        def bug(self):
            s = real(self)
            return Strategy(s.fn, s.name, size=s.size, costs=s.costs, _entries_from_data=True)
        s = sf.orders_factory(0)._stressed(delay=2)
        with mock.patch.object(Strategy, "with_entries", bug):
            self.assertNotIn(" 64 2.0", s.with_entries().ir.to_text())
        self.assertIn(" 64 2.0", s.with_entries().ir.to_text())


if __name__ == "__main__":
    unittest.main()
