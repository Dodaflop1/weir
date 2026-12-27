"""Design 0020, phase 4: cash dividends in the broker (``dividends="cash"``, §6.3).

On the bar where a dividend of ``D`` per share takes effect (its ex-date), given as ``_cash``, cash changes by ``D``
times the shares held into the bar, after the bar's split and before its open's fills: a long is paid, a short pays.
Levels don't move, and the money is in the trade's P&L. ``_cash`` is derived from ``actions=`` as ``_split`` is, in a
backtest, a warmup and live.
"""

import functools
import json
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_broker_splits as bs  # noqa: E402
import test_entry_orders as eo  # noqa: E402
import test_margin as mg  # noqa: E402
import weir  # noqa: E402
from test_broker_splits import ENGINES, frame, pf_panel, pf_split, run, same  # noqa: E402
from test_split_trades import every_way, quiet, swept, with_splits  # noqa: E402
from weir import Bool, Orders, Price, Ratio, Volume, WeirWarning, actions, engine_py  # noqa: E402
from weir.compiler import DIVIDENDS_IR_VERSION  # noqa: E402
from weir.orders import MissingActionsError, Strategy  # noqa: E402

nan = math.nan


def rules(open: Price, high: Price, low: Price, close: Price, go: Ratio, out: Bool, sl: Price) -> Orders:
    return Orders(entry=go, exit=out, stop=sl, frozen=True)


def strategy(size=100, **kw):
    """Entries ``go``, exits ``out`` and frozen stops ``sl`` from the data."""
    return Strategy(rules, "paid", size=weir.units(size), **{"dividends": "cash", **kw})


def bars(px, go, out=None, sl=None, split=None, cash=None):
    n = len(px)
    return frame(px, go=go, out=[0] * n if out is None else out, sl=[nan] * n if sl is None else sl,
                 _split=[1] * n if split is None else split, _cash=[0] * n if cash is None else cash)


def caught(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", WeirWarning)
        out = fn(*a, **k)
    return out, [str(x.message) for x in w]


class Compatibility(unittest.TestCase):
    def test_programs_without_the_bit_are_unchanged(self):
        """Every digest recorded on main before phase 4 (``dividends_compat.py``): programs that rescale across splits,
        their versions, texts, fingerprints, both engines' outputs, trades, live logs and snapshots."""
        import dividends_compat
        with open(os.path.join(HERE, "fixtures", "dividends_compat.json")) as f:
            before = json.load(f)
        now = json.loads(json.dumps(dividends_compat.digests()))
        self.assertEqual(sorted(now), sorted(before))
        for k, d in before.items():
            d = {f: v for f, v in d.items() if weir.engine() == "rust" or not f.endswith("_rust")}
            self.assertEqual(now[k], d, bs.moved(k, d, now[k]))


class HandCases(unittest.TestCase):
    """Each on both engines (``run`` compares them bit for bit)."""

    def test_a_dividend_offsets_the_ex_date_fall(self):
        # long 100 at $10; the stock goes ex a $0.50 dividend and opens $0.50 lower: nothing gained or lost
        r = run(strategy(), bars([10, 10, 10, 9.5, 9.5], [1, 0, 0, 0, 0], cash=[0, 0, 0, 0.5, 0]))
        self.assertEqual(r.bars["cash"].tolist(), [10_000.0] * 3 + [10_050.0] * 2)
        self.assertEqual(r.bars["equity"].tolist(), [10_000.0] * 5)

    def test_without_it_the_dividend_is_a_fake_loss(self):
        # the default, as on TradingView: the same data and a broker that ignores the dividend
        s = Strategy(rules, "ignored", size=weir.units(100))
        r = s.backtest(bars([10, 10, 10, 9.5, 9.5], [1, 0, 0, 0, 0]).drop(columns=["_split", "_cash"]))
        self.assertEqual(r.bars["equity"].iloc[-1], 9_950.0)

    def test_a_short_pays_it(self):
        r = run(strategy(), bars([10, 10, 10, 9.5], [-1, 0, 0, 0], cash=[0, 0, 0, 0.5]))
        self.assertEqual(r.bars["cash"].tolist(), [10_000.0] * 3 + [9_950.0])
        self.assertEqual(r.open_trade["dividends"], -50.0)
        self.assertEqual(r.bars["equity"].iloc[-1], 10_000.0)

    def test_shares_bought_at_the_ex_date_open_are_paid_nothing(self):
        r = run(strategy(), bars([10, 10, 9.5, 9.5], [0, 1, 0, 0], cash=[0, 0, 0.5, 0]))
        self.assertEqual(r.bars["position"].tolist(), [0, 0, 100, 100])
        self.assertEqual(r.bars["cash"].iloc[-1], 10_000.0)

    def test_shares_sold_at_the_ex_date_open_are_paid(self):
        # held into the day, sold at its open: the seller keeps the dividend, and it is in the trade's P&L
        r = run(strategy(), bars([10, 10, 10, 9.75], [1, 0, 0, 0], out=[0, 0, 1, 0], cash=[0, 0, 0, 0.5]))
        t = r.trades.iloc[0]
        self.assertEqual((t["entry_price"], t["exit_price"], t["pnl"], t["dividends"]),
                         (10.0, 9.75, 100 * -0.25 + 100 * 0.5, 50.0))
        self.assertIsNone(r.open_trade)
        self.assertEqual(r.bars["cash"].iloc[-1], 10_025.0)

    def test_a_reversal_on_the_ex_date(self):
        # long into the day and reversed at its open: the long is paid, the new short pays nothing
        def flip(open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go, when_in_position="reverse")
        s = Strategy(flip, "flip", size=weir.units(100), dividends="cash")
        r = run(s, frame([10, 10, 10, 10, 10], go=[1, 0, -1, 0, 0], _split=[1] * 5, _cash=[0, 0, 0, 0.5, 0]))
        self.assertEqual(r.bars["position"].tolist(), [0, 100, 100, -100, -100])
        self.assertEqual(r.trades[["pnl", "dividends"]].to_numpy().tolist(), [[50.0, 50.0]])
        self.assertEqual((r.open_trade["side"], r.open_trade["dividends"]), (-1, 0.0))
        self.assertEqual(r.bars["cash"].iloc[-1], 10_050.0)

    def test_levels_are_not_moved(self):
        # the stop at $9.60 stays, so the ex-date's lower open fills it: real, as the shares did trade there
        r = run(strategy(), bars([10, 10, 9.5, 9.5], [1, 0, 0, 0], sl=[9.6, nan, nan, nan], cash=[0, 0, 0.5, 0]))
        t = r.trades.iloc[0]
        self.assertEqual((t["reason"], t["exit_price"], t["pnl"]), ("stop", 9.5, 0.0))
        r = run(strategy(), bars([10, 10, 9.5, 9.5], [1, 0, 0, 0], sl=[9.25, nan, nan, nan], cash=[0, 0, 0.5, 0]))
        self.assertEqual(r.bars["stop"].tolist()[1:], [9.25] * 3)

    def test_a_split_and_a_dividend_on_one_bar(self):
        # D is per share trading on the bar (§11's share basis): 100 shares become 200, each paid $0.25
        r = run(strategy(), bars([10, 10, 4.75, 4.75], [1, 0, 0, 0], split=[1, 1, 2, 1], cash=[0, 0, 0.25, 0]))
        self.assertEqual((r.bars["position"].iloc[2], r.bars["cash"].iloc[2]), (200.0, 10_050.0))
        self.assertEqual((r.open_trade["dividends"], r.open_trade["split_ratio"]), (50.0, 2.0))
        self.assertEqual(r.bars["equity"].iloc[2], 10_000.0)

    def test_a_bar_without_prices_is_paid(self):
        r = run(strategy(), bars([10, 10, nan, 9.5], [1, 0, 0, 0], cash=[0, 0, 0.5, 0]))
        self.assertEqual(r.bars["cash"].tolist(), [10_000.0, 10_000.0, 10_050.0, 10_050.0])

    def test_the_point_value_counts(self):
        # a price move of $1 is worth `point_value` a unit, and so is a dividend of $1
        s = Strategy(rules, "pv", size=weir.contracts(3, point_value=100), dividends="cash")
        r = run(s, bars([10, 10, 9.5], [1, 0, 0], cash=[0, 0, 0.5]))
        self.assertEqual((r.bars["cash"].iloc[2], r.bars["equity"].iloc[2]), (10_150.0, 10_000.0))
        self.assertEqual(r.open_trade["dividends"], 150.0)

    def test_the_next_size_counts_the_cash(self):
        # sized at half the equity after a dividend: the money is there to trade with from the open it was paid at
        s = Strategy(rules, "half", size=weir.percent_of_equity(50), dividends="cash")
        r = run(s, bars([10, 10, 10, 10, 10], [1, 0, 1, 0, 0], out=[0, 1, 0, 0, 0], cash=[0, 0, 2.0, 0, 0]))
        self.assertEqual(r.bars["position"].tolist(), [0, 500, 0, 550, 550])  # 500 x $2 more to size on

    def test_account_rules_count_it_in_its_day(self):
        # A new UTC day opens $3 lower on a $3 dividend: its first bar's equity hasn't moved, so a $150 daily loss limit
        # on closed trades isn't reached by selling there (100 x $3 down, 100 x $3 paid)
        from weir.account_rules import AccountRules, DailyLoss
        s = strategy(bar="1h", capital=50_000.0,
                     account_rules=AccountRules(calendar="24/7", daily_loss=DailyLoss(150, basis="realized")))
        df = bars([10, 10, 10, 7, 7], [1, 0, 0, 0, 0], out=[0, 0, 1, 0, 0], cash=[0, 0, 0, 3.0, 0])
        df.index = pd.date_range("2024-01-02 21:00", periods=5, freq="1h", tz="UTC")
        r = run(s, df)
        self.assertEqual(r.trades["pnl"].tolist(), [0.0])
        self.assertEqual(r.bars["day_pnl"].tolist()[3:], [0.0, 0.0])
        self.assertEqual(set(r.bars["eval_state"].tolist()), {engine_py.S_ACTIVE})
        # and the same with the day's first bar without prices, where the dividend is paid
        df.iloc[3, :4] = nan
        r = run(s, pd.concat([df, df.iloc[-1:].set_axis(df.index[-1:] + pd.Timedelta("1h"))]))
        self.assertEqual(set(r.bars["eval_state"].dropna().tolist()), {engine_py.S_ACTIVE})
        self.assertEqual(r.trades["pnl"].tolist(), [0.0])

    def realized(self, limit, px, go, out, cash, calendar="24/7", bar="12h", **kw):
        """Bars of ``bar`` from Tuesday, 2 January, under a daily loss limit on closed trades."""
        from weir.account_rules import AccountRules, DailyLoss
        s = strategy(bar=bar, capital=50_000.0, account_rules=AccountRules(
            calendar=calendar, daily_loss=DailyLoss(limit, basis="realized", **kw.pop("rule", {})), **kw))
        df = bars(px, go, out=out, cash=cash)
        df.index = pd.date_range("2024-01-02", periods=len(px), freq=bar, tz="UTC")
        self.assertEqual(len(set(self.snapshots(s, df))), 1)
        return run(s, df)

    def test_a_dividend_is_not_a_closed_trade(self):
        # design 0037, D3: long 100 over a $5 dividend, sold two days later at the ex-date's price: the trade made
        # nothing, so a $400 limit doesn't pause that day, and the next entry fills
        px, cash = [20, 20, 15, 15, 15, 15, 15, 15, 15], [0, 0, 5.0, 0, 0, 0, 0, 0, 0]
        for exit_at in (3, 5):  # sold the day after the ex-date's first bar, and two days later
            out = [int(i == exit_at) for i in range(9)]
            r = self.realized(400, px, [1, 0, 0, 0, 0, 0, 1, 0, 0], out, cash)
            self.assertEqual(r.trades["pnl"].tolist(), [0.0])
            self.assertEqual(r.bars["eval_event"].max(), 0.0)
            self.assertEqual(r.bars["position"].iloc[-1], 100.0)
        # the floor is on the cash, so the open trade's dividend moves both, and its close takes it back
        self.assertEqual(r.bars["daily_floor"].tolist(), [49_600.0] * 2 + [50_100.0] * 4 + [49_600.0] * 3)

    def test_a_short_that_paid_one_has_lost_it(self):
        # short 100 over a $5 dividend the price didn't fall for: a real $500 loss, on the day the trade closes
        px, cash = [20] * 9, [0, 0, 5.0, 0, 0, 0, 0, 0, 0]
        out = [0, 0, 0, 0, 0, 1, 0, 0, 0]
        for limit, hit in ((400, True), (500, True), (501, False)):
            r = self.realized(limit, px, [-1, 0, 0, 0, 0, 0, -1, 0, 0], out, cash)
            self.assertEqual(r.trades["pnl"].tolist(), [-500.0])
            self.assertEqual(np.flatnonzero(r.bars["eval_event"]).tolist(), [6] if hit else [], limit)
            self.assertEqual(r.bars["position"].iloc[-1], 0.0 if hit else -100.0)  # refused on the paused day
        r = self.realized(400, px, [-1, 0, 0, 0, 0, 0, -1, 0, 0], out, cash, rule={"fails": True})
        self.assertEqual(r.evaluation.verdict, "failed")

    def test_the_other_rules_count_it_as_the_equity_does(self):
        # drawdown and the equity basis see the dividend and the ex-date's fall together; the target sees the closed
        # trade: $200 up and a $5 dividend that the price fell for is $200
        from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown
        px, cash = [20, 20, 15, 15, 17, 17, 17, 17], [0, 0, 5.0, 0, 0, 0, 0, 0]
        for trail in ("eod", "intraday", "none"):
            for target, verdict in ((200, "passed"), (201, "open")):
                s = strategy(bar="12h", capital=50_000.0, account_rules=AccountRules(
                    calendar="24/7", daily_loss=DailyLoss(100), max_drawdown=MaxDrawdown(150, trail=trail),
                    target=target))
                df = bars(px, [1] + [0] * 7, out=[0, 0, 0, 0, 1, 0, 0, 0], cash=cash)
                df.index = pd.date_range("2024-01-02", periods=8, freq="12h", tz="UTC")
                r = run(s, df)
                self.assertEqual(r.trades["pnl"].tolist(), [200.0])
                self.assertEqual(r.evaluation.verdict, verdict, (trail, target))
                self.assertEqual(int((r.bars["eval_event"] == engine_py.EV_DAILY).sum()), 0)

    def test_account_rules_count_it_in_one_day_only(self):
        # held over three days with a $3 dividend on the first: the third day's $200 loss, realized, breaks a $150
        # limit; the first day's $300 counted again as that day's would hide it or double it
        from weir.account_rules import AccountRules, DailyLoss
        s = strategy(bar="12h", capital=50_000.0,
                     account_rules=AccountRules(calendar="24/7", daily_loss=DailyLoss(150, basis="realized")))
        df = bars([10, 10, 7, 7, 7, 7, 5, 5], [1, 0, 0, 0, 0, 0, 0, 0], out=[0, 0, 0, 0, 0, 1, 0, 0],
                  cash=[0, 0, 3.0, 0, 0, 0, 0, 0])
        df.index = pd.date_range("2024-01-02", periods=8, freq="12h", tz="UTC")
        r = run(s, df)
        self.assertEqual(r.bars["day_pnl"].tolist(), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -200.0, -200.0])
        self.assertEqual(r.bars["eval_state"].tolist()[5], engine_py.S_ACTIVE)
        self.assertNotEqual(r.bars["eval_state"].tolist()[6], engine_py.S_ACTIVE)
        self.assertEqual(len(set(self.snapshots(s, df))), 1)

    def snapshots(self, s, df):
        """The snapshot after each row, joined, from each engine."""
        out = []
        for engine in ENGINES:
            live, raw = s.live(engine=engine), b""
            for t, row in df.iterrows():
                values = {n: (t if n == "_t" else row[n]) for n, _ in s.inputs}
                quiet(live.update, **values)
                raw += live.state_bytes()
            out.append(raw)
        return out

    def test_all_zero_changes_nothing(self):
        # with `_cash` all 0 the bit changes no bit of the run
        for seed in range(12):
            s, df, rng = bs.random_case(seed)
            df = bs.planted(df, 20, 2.0)
            paid = Strategy(s.fn, s.name, size=s.size, costs=s.costs, dividends="cash")
            a, b = run(s, df), run(paid, df.assign(_cash=0.0))
            self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()), seed)
            self.assertEqual(set(b.trades["dividends"]), {0.0} if len(b.trades) else set())
            pd.testing.assert_frame_equal(a.trades, b.trades.drop(columns="dividends"), check_exact=True)


# --- planted bugs ------------------------------------------------------------------------------------------------
class PlantedBugs(unittest.TestCase):
    """Each wrong broker, planted in the Python engine, breaks a hand case (``engine/src/dividend_tests.rs`` plants them
    in Rust, against its hand cases and the golden)."""

    CASES = ("test_a_dividend_offsets_the_ex_date_fall", "test_a_short_pays_it", "test_levels_are_not_moved",
             "test_shares_bought_at_the_ex_date_open_are_paid_nothing",
             "test_shares_sold_at_the_ex_date_open_are_paid", "test_a_split_and_a_dividend_on_one_bar",
             "test_account_rules_count_it_in_its_day", "test_a_dividend_is_not_a_closed_trade",
             "test_a_short_that_paid_one_has_lost_it")

    def failing(self, **patches) -> set:
        """The hand cases that fail on the Python engine alone with the broker patched."""
        with mock.patch.multiple(engine_py.Broker, **patches), mock.patch.object(bs, "ENGINES", ["python"]):
            out = set()
            for name in self.CASES:
                result = unittest.TestResult()
                HandCases(name).run(result)
                if result.failures or result.errors:  # an error: e.g. no trade where the case reads one
                    out.add(name)
            return out

    def test_the_hand_cases_catch_them(self):
        pay, step = engine_py.Broker._pay_dividend, engine_py.Broker.step
        self.assertEqual(self.failing(_pay_dividend=pay), set())

        def to_shorts(self, d):  # a short credited as a long
            qty, self.qty = self.qty, abs(self.qty)
            pay(self, d)
            self.qty = qty
        self.assertIn("test_a_short_pays_it", self.failing(_pay_dividend=to_shorts))

        def moves_levels(self, d):
            pay(self, d)
            self.stop = self.stop - d
        self.assertIn("test_levels_are_not_moved", self.failing(_pay_dividend=moves_levels))

        def not_in_the_trade(self, d):
            pay(self, d)
            self.div = 0.0
        self.assertIn("test_shares_sold_at_the_ex_date_open_are_paid", self.failing(_pay_dividend=not_in_the_trade))

        def after_the_open(self, args):  # paid on what is held once the bar's open has filled
            args = list(args)
            d, args[self.d_arg] = args[self.d_arg], 0.0
            out = step(self, args)
            pay(self, engine_py.dividend_cash(d))
            out[2], out[3] = self.cash, out[3] + self.qty * engine_py.dividend_cash(d)
            return out
        got = self.failing(step=after_the_open)
        self.assertIn("test_shares_bought_at_the_ex_date_open_are_paid_nothing", got)
        self.assertIn("test_shares_sold_at_the_ex_date_open_are_paid", got)

        def before_the_split(self, args):
            args = list(args)
            pay(self, engine_py.dividend_cash(args[self.d_arg]))
            args[self.d_arg] = 0.0
            return step(self, args)
        self.assertIn("test_a_split_and_a_dividend_on_one_bar", self.failing(step=before_the_split))

        def realized_at_once(self):  # counted on the day it is paid
            return self.cash - self.roll_cash
        self.assertEqual(self.failing(_settled=realized_at_once), {
            "test_account_rules_count_it_in_its_day", "test_a_dividend_is_not_a_closed_trade",
            "test_a_short_that_paid_one_has_lost_it"})


# --- random strategies -------------------------------------------------------------------------------------------
def paying(module, sp):
    """``module``'s random strategy (stop and limit entries, trails, margin, financing, capacity) paid dividends."""
    with mock.patch.object(module, "Strategy", functools.partial(Strategy, dividends="cash")):
        return module.build(sp)


def with_dividends(df, rng, share=0.15):
    """``df`` with ``_cash`` on ``share`` of its rows: up to a twentieth of the row's price, in 64ths."""
    px = df["close"].ffill().bfill().to_numpy()
    d = np.floor(px * rng.integers(1, 52, len(df)) / 1024.0 * 64.0) / 64.0
    return df.assign(_cash=np.where(rng.random(len(df)) < share, d, 0.0))


def corpus():
    """(label, strategy, data with splits and dividends, generator) from both random corpora, single and panel."""
    for module, single, panels in ((eo, range(24), range(500, 505)), (mg, range(40), range(100, 106))):
        for seed in [*single, *panels]:
            sp = module.draw(seed)
            df = (module.single_data if seed < 100 else module.panel_data)(sp)
            if df.index.nlevels == 2:
                n = df.index.get_level_values(1).nunique()
                sp = {**sp, "sleeves": n, "capital": 10_000.0 * n}
            rng = np.random.default_rng(seed)
            df, _ = with_splits(df, rng, [2.0, 3.0, 0.5, 1.0 / 3.0], sp["tick"])
            yield (module.__name__, seed), paying(module, sp), with_dividends(df, rng), rng


class RandomStrategies(unittest.TestCase):
    def test_rust_equals_python_and_every_table_follows_the_broker(self):
        # the engines bit for bit; costs() and excursions() rebuild every fill (sizes, impacts, liquidation levels) from
        # the bars and raise if one isn't the broker's; a sweep's trades are the result's
        n = paid = liquidated = 0
        for label, s, df, _ in corpus():
            out = [quiet(s.backtest, df, engine=e) for e in ENGINES]
            for r in out[1:]:
                self.assertTrue(same(r.bars.to_numpy(dtype=float), out[0].bars.to_numpy(dtype=float)), label)
            r = out[-1]
            r.costs()
            self.assertEqual(len(r.excursions(df)), len(r.trades), label)
            self.assertEqual(int(swept(s, df)["trades"]), int(quiet(r.stats)["trades"]), label)
            n += len(r.trades)
            liquidated += int((r.trades["reason"] == "liquidation").sum())
            prev = (r.bars["position"].groupby(level=1).shift(fill_value=0.0) if df.index.nlevels == 2
                    else r.bars["position"].shift(fill_value=0.0))
            paid += int(((prev.to_numpy() != 0.0) & (df["_cash"].to_numpy() != 0.0)).sum())
        self.assertGreater(min(n, paid), 200, (n, paid))
        self.assertGreater(liquidated, 10)

    def test_the_trades_add_up_to_the_account(self):
        # with everything closed on the last bar, the P&L of the trades is the change in equity
        checked = 0
        for seed in range(40):
            s, df, rng = bs.random_case(6_000 + seed)
            s = Strategy(s.fn, s.name, size=s.size, costs=s.costs, dividends="cash")
            df = with_dividends(bs.planted(df, 15, [2.0, 3.0, 0.25][seed % 3]), rng)
            r = run(s, df)
            if r.open_trade is None:
                checked += 1
                self.assertAlmostEqual(r.trades["pnl"].sum(), r.bars["equity"].iloc[-1] - 10_000.0, places=6)
        self.assertGreater(checked, 5)

    def test_the_cash_is_the_dividends_on_what_was_held(self):
        # an oracle with no broker code: fixed sizes and data-driven levels, so the run without dividends trades the
        # same; its cash plus, at each ex-date, D times what it held at the bar before (in the bar's shares)
        total = 0
        for seed in range(40):
            s, df, rng = bs.random_case(6_100 + seed)
            df = with_dividends(bs.planted(df, 12, [2.0, 0.5, 4.0][seed % 3]), rng)
            fixed = dict(size=weir.units(7), costs=s.costs)
            base = run(Strategy(s.fn, "base", splits=True, **fixed), df.drop(columns="_cash"))
            got = run(Strategy(s.fn, "paid", dividends="cash", **fixed), df)
            held = base.bars["position"].shift(fill_value=0.0) * df["_split"]
            paid = (held * df["_cash"]).cumsum()
            self.assertTrue(same(got.bars["position"], base.bars["position"]), seed)
            np.testing.assert_allclose(got.bars["cash"], base.bars["cash"] + paid, rtol=1e-12, err_msg=str(seed))
            np.testing.assert_allclose(got.bars["equity"], base.bars["equity"] + paid, rtol=1e-12)
            total += int((held * df["_cash"] != 0.0).sum())
            # the trades' `dividends` are that money, trade by trade, and what they add to each one's P&L
            self.assertEqual(got.trades.columns.tolist(), [*base.trades.columns, "dividends"])
            np.testing.assert_allclose(got.trades["pnl"] - base.trades["pnl"], got.trades["dividends"], atol=1e-8)
            opened = got.open_trade["dividends"] if got.open_trade is not None else 0.0
            np.testing.assert_allclose(got.trades["dividends"].sum() + opened, paid.iloc[-1], atol=1e-8)
        self.assertGreater(total, 100)

    def test_batch_equals_live_and_snapshots_move_between_engines(self):
        for label, s, df, rng in corpus():
            if df.index.nlevels == 2 or label[1] % 2:
                continue
            names = [n for n, _ in s.inputs]
            cols = quiet(s._columns, df, {})[0]
            want = quiet(s.backtest, df).bars[list(s.output_names)].to_numpy()
            rows = [{n: (df[n].iloc[i] if n in df else c[i]) for n, c in zip(names, cols)} for i in range(len(df))]
            k, raws = int(rng.integers(1, len(df) - 1)), {}
            for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
                live = s.live(engine=a)
                got = [list(quiet(live.update, **r).values.values()) for r in rows[:k]]
                raw = live.state_bytes()
                self.assertEqual(raw, raws.setdefault("raw", raw), (label, a))  # the engines write the same bytes
                live = weir.load_state(s, raw, engine=b)
                self.assertEqual(live.state_bytes(), raw, label)
                got += [list(quiet(live.update, **r).values.values()) for r in rows[k:]]
                got = np.asarray(got)[:, [s.bar_columns.index(n) for n in s.output_names]]
                self.assertTrue(same(got, want), (label, a, b, k))


class RealizedLoss(unittest.TestCase):
    """``DailyLoss(basis="realized")`` on random strategies held over dividends and splits, against a count made from the
    trade table alone: a trade's P&L, its dividends with it, on the day it closes, and nothing before."""

    @staticmethod
    def case(seed):
        from weir.account_rules import AccountRules, DailyLoss
        rng = np.random.default_rng(7_700 + seed)
        n = 160
        px = np.maximum(20.0 + np.cumsum(rng.integers(-3, 4, n)) / 8.0, 4.0)
        cash = np.where(rng.random(n) < 0.12, rng.integers(1, 40, n) / 16.0, 0.0)
        df = bars(px.tolist(), rng.choice([0, 1, -1], n, p=[0.6, 0.2, 0.2]).tolist(),
                  out=(rng.random(n) < 0.15).astype(int).tolist(), cash=cash.tolist())
        df.index = pd.date_range("2024-01-02", periods=n, freq="6h", tz="UTC")
        limit = float(rng.choice([60, 150, 300]))
        return strategy(bar="6h", capital=50_000.0, account_rules=AccountRules(
            calendar="24/7", daily_loss=DailyLoss(limit, basis="realized"))), df, limit

    def test_the_rule_counts_closed_trades(self):
        hits = across = 0
        for seed in range(60):
            s, df, limit = self.case(seed)
            r = run(s, df)
            day = r.bars["eval_day"].to_numpy()
            total, today, want, paused = 0.0, [], [], False
            closed = {int(x): p for x, p in zip(r.trades["exit_bar"], r.trades["pnl"])}
            for i in range(len(df)):
                if i and day[i] != day[i - 1]:
                    total, paused = 0.0, False
                if i in closed:
                    total += closed[i]
                    if not paused and total <= -limit + 1e-6:
                        paused = True
                        want.append(i)
                today.append(total)
            self.assertEqual(np.flatnonzero(r.bars["eval_event"] == engine_py.EV_DAILY).tolist(), want, seed)
            np.testing.assert_allclose(r.bars["cash"] - (r.bars["daily_floor"] + limit), today, atol=1e-7)
            hits += len(want)
            across += int((r.trades["dividends"] != 0.0).sum())
        self.assertGreater(hits, 30)
        self.assertGreater(across, 200)


class Causality(unittest.TestCase):
    """No dividend is seen or paid before its ex-date's bar."""

    def table_case(self, seed):
        s, df, rng = bs.random_case(6_200 + seed)
        s = Strategy(s.fn, s.name, size=s.size, costs=s.costs, dividends="cash")
        df.index = pd.date_range("2026-01-05", periods=len(df), freq="1D", tz="UTC")
        return s, df, rng

    def test_a_later_dividend_changes_nothing_before_it(self):
        # added, moved later or announced long before: every output up to the row is the same bits
        changed = 0
        for seed in range(30):
            s, df, rng = self.table_case(seed)
            k = int(rng.integers(3, len(df) - 3))
            acts = pd.DataFrame({"effective": df.index[[k // 2, k + 1]], "kind": "dividend", "value": [0.5, 1.0],
                                 "announced": [df.index[0]] * 2})
            base = run_table(s, df, acts.iloc[:1])
            got = run_table(s, df, acts)
            self.assertTrue(same(got[:k + 1], base[:k + 1]), seed)
            changed += not same(got, base)
        self.assertGreater(changed, 10)

    def test_the_announcement_changes_nothing(self):
        # the account is paid on the ex-date whatever the strategy knew (D7): only `effective` counts
        for seed in range(8):
            s, df, rng = self.table_case(seed)
            k = int(rng.integers(3, len(df) - 3))
            acts = pd.DataFrame({"effective": [df.index[k]], "kind": ["dividend"], "value": [0.5]})
            base = run_table(s, df, acts)
            for announced in (df.index[0], df.index[-1]):
                self.assertTrue(same(run_table(s, df, acts.assign(announced=announced)), base))

    def test_a_planted_early_payment_is_caught(self):
        # paid when announced rather than on its ex-date: the check above fails
        s, df, _ = self.table_case(4)
        held = run_table(s, df, None)[:, 0]
        k = next(i for i in range(5, len(df) - 2) if held[i - 2] and held[i])
        acts = pd.DataFrame({"effective": [df.index[k + 1]], "kind": ["dividend"], "value": [1.0],
                             "announced": [df.index[k - 1]]})
        base = run_table(s, df, None)
        early = pd.DataFrame({"effective": acts["announced"], "kind": acts["kind"], "value": acts["value"]})
        self.assertTrue(same(run_table(s, df, acts)[:k + 1], base[:k + 1]))
        self.assertFalse(same(run_table(s, df, early)[:k + 1], base[:k + 1]))


def run_table(s, df, acts):
    """The strategy's outputs with ``acts`` (None: no actions), both engines checked equal."""
    acts = pd.DataFrame({"effective": [], "kind": [], "value": []}) if acts is None else acts
    out = [caught(s.backtest, df, actions=acts, engine=e)[0].bars[list(s.output_names)].to_numpy() for e in ENGINES]
    for o in out[1:]:
        assert same(o, out[0]), "Rust != Python"
    return out[0]


# --- `_cash` from the actions table --------------------------------------------------------------------------------
class Column(unittest.TestCase):
    def test_a_dividend_on_a_missing_bar(self):
        idx = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-09", "2026-01-12"], tz="UTC")
        b = pd.DataFrame({"close": [10.0] * 4}, index=idx)
        acts = pd.DataFrame({"effective": pd.DatetimeIndex(["2026-01-05", "2026-01-07", "2026-01-08", "2026-01-12",
                                                            "2026-01-13"], tz="UTC"),
                             "kind": "dividend", "value": [1.0, 0.1, 0.2, 0.3, 9.0]})
        got = actions.cash_column(b, acts)
        # the first row absorbs its own, the two in the gap are paid together on the next bar, the last never
        self.assertEqual(got.tolist(), [0.0, 0.0, 0.1 + 0.2, 0.3])
        self.assertEqual(got.name, "_cash")

    def test_a_dividend_and_then_a_split_on_missing_bars(self):
        # 100 shares, $1 each on the 8th: $100, whether or not the 8th has a bar before the 9th's 2-for-1
        @weir.strategy(size=weir.units(100), dividends="cash")
        def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            return Orders(entry=go)
        idx = pd.date_range("2026-01-05", periods=8, freq="1D", tz="UTC")
        px = np.array([10.0, 10, 10, 9, 4.5, 4.5, 4.5, 4.5])
        whole = pd.DataFrame({"t": idx, "open": px, "high": px, "low": px, "close": px, "go": [1.0] + [0.0] * 7},
                             index=idx)

        def acts(*rows_):
            return pd.DataFrame({"effective": [idx[i] for i, _, _ in rows_], "kind": [k for _, k, _ in rows_],
                                 "value": [v for _, _, v in rows_], "announced": idx[0] - pd.Timedelta("1D")})
        both = ((3, "dividend", 1.0), (4, "split", 2.0))
        for rows_, gone, column, paid in (
                (both, [], 1.0, 100.0), (both, [3], 0.5, 100.0), (both[::-1], [3], 0.5, 100.0),
                (both, [3, 4], 0.5, 100.0),
                (((3, "dividend", 1.0), (4, "split", 0.1)), [3], 10.0, 100.0),  # a reverse split
                ((*both, (5, "split", 4.0), (5, "dividend", 0.125)), [3, 4], 0.25, 200.0),  # 100 x 1 + 800 x 0.125
                (((3, "split", 2.0), (4, "dividend", 0.25)), [3], 0.25, 50.0),  # the split came first
                (((4, "split", 2.0), (4, "dividend", 0.25)), [3], 0.25, 50.0)):  # with it: per new share (§11)
            with self.subTest(rows=rows_, gone=gone):
                df, table = whole.drop(whole.index[gone]), acts(*rows_)
                got = actions.cash_column(df, table)
                self.assertEqual(got[got != 0.0].tolist(), [column])
                want = s.backtest(df, actions=table)
                for e in ENGINES:
                    self.assertTrue(same(s.backtest(df, actions=table, engine=e).bars, want.bars))
                self.assertEqual(want.bars["cash"].iloc[-1], 10_000.0 + paid)
                self.assertEqual(want.open_trade["dividends"], paid)
                for e in ENGINES:
                    self.assertEqual(s.live(engine=e).warmup(df, actions=table).bars["cash"].tolist(),
                                     want.bars["cash"].tolist())
                    for order in (rows_, rows_[::-1]):  # pushed live in any order, across a snapshot
                        live, cash = s.live(engine=e), []
                        for n, (t, r) in enumerate(df.iterrows()):
                            if n == 1:
                                for i, k, v in order:
                                    live.event("actions", known_at=idx[1], effective=idx[i],
                                               **{"cash" if k == "dividend" else k: v})
                                live = weir.load_state(s, live.state_bytes(), engine=ENGINES[0])
                            cash.append(live.update(**r.to_dict()).values["cash"])
                        self.assertEqual(cash, want.bars["cash"].tolist())

    def test_it_is_the_signals_dividend(self):
        # `adjusted(close, dividends=True)` divides by the D the adjust kernel sums on the row: with every action
        # announced in time, the broker is paid the same number, bit for bit
        n = 0
        for seed in range(30):
            rng = np.random.default_rng(seed)
            T = 40
            idx = pd.date_range("2026-01-05", periods=T, freq="1D", tz="UTC")
            b = pd.DataFrame({"t": idx, "close": 100.0 + rng.integers(-64, 65, T) / 64.0}, index=idx)
            b = b[np.r_[True, rng.random(T - 1) > 0.2]]
            m = 12
            acts = pd.DataFrame({"effective": idx[0] + pd.to_timedelta(rng.integers(-5, T + 3, m), "D"),
                                 "kind": rng.choice(["dividend", "split"], m, p=[0.7, 0.3]),
                                 "value": rng.integers(1, 200, m) / 100.0})
            acts["announced"] = acts["effective"] - pd.to_timedelta(rng.integers(0, 9, m), "D")

            @weir.signal
            def d(t: weir.Time, close: Price) -> Ratio:
                return weir.adjusted(close, dividends=True) / weir.lag(weir.adjusted(close, dividends=True), 1)
            layout = quiet(d._prepare_single, b, {"actions": acts})
            eff = actions.effective_us(actions.events(acts))
            kernel = d._adjust_lanes(layout)[4][0][2]  # the lane's D on each row
            ev = actions.events(acts)
            got = actions.cash_rows(actions._times_us(b.index), eff, ev["cash"], ev["split"])
            self.assertTrue(same(got, kernel), seed)
            n += int((got != 0.0).sum())
        self.assertGreater(n, 60)


    def test_clear_errors(self):
        s = strategy()
        df = bars([10, 10, 10], [1, 0, 0])
        with self.assertRaisesRegex(MissingActionsError, "`_split`"):
            s.backtest(df.drop(columns=["_split", "_cash"]))
        with self.assertRaisesRegex(MissingActionsError, "paid cash dividends .*`_cash` column"):
            s.backtest(df.drop(columns="_cash"))
        for v in (-0.5, nan, math.inf):
            with self.assertRaisesRegex(ValueError, "`_cash` at row 1 is .*at least 0"):
                s.backtest(df.assign(_cash=[0.0, v, 0.0]))
            for engine in ENGINES:
                live = s.live(engine=engine)
                with self.assertRaisesRegex(ValueError, "`_cash` at row 0"):
                    live.update(**{**df.iloc[0].to_dict(), "_cash": v})
        with self.assertRaisesRegex(MissingActionsError, "`_cash=`"):
            s.live().update(**df.drop(columns=["_split", "_cash"]).iloc[0].to_dict())
        for bad in ("shares", True, 1):
            with self.assertRaisesRegex(ValueError, 'dividends must be "cash"'):
                strategy(dividends=bad)
        with self.assertRaisesRegex(ValueError, 'dividends must be "cash"'):
            weir.portfolio(dividends="stock")(lambda open, close: None)
        with self.assertRaisesRegex(ValueError, "a futures strategy has no dividends"):
            from weir.futures import MNQ, Futures
            strategy(futures=Futures(MNQ, bar="1h"))

    def test_a_column_wins_over_the_table(self):
        idx = pd.date_range("2026-01-05", periods=4, freq="1D", tz="UTC")
        df = bars([10, 10, 10, 10], [1, 0, 0, 0], cash=[0, 0, 0.25, 0]).set_index(idx).drop(columns="_split")
        acts = pd.DataFrame({"effective": [idx[2], idx[3]], "kind": ["dividend", "split"], "value": [9.0, 2.0]})
        r = quiet(strategy().backtest, df, actions=acts)
        self.assertEqual(r.bars["cash"].iloc[-1], 10_025.0)
        self.assertEqual(r.bars["position"].iloc[-1], 200.0)  # the split still comes from the table

    def test_it_turns_splits_on(self):
        # the same table has the splits, so a broker paid its dividends rescales across them (D10)
        s = strategy()
        self.assertTrue(s.splits)
        self.assertEqual([n for n, _ in s.inputs][-2:], ["_split", "_cash"])
        self.assertFalse(Strategy(rules, "x").splits)
        self.assertIsNone(Strategy(rules, "x").dividends)

    def test_the_variants_of_a_strategy_keep_it(self):
        s = strategy()
        self.assertEqual(s.with_entries().dividends, "cash")
        self.assertEqual(s._stressed(2).dividends, "cash")


# --- live ----------------------------------------------------------------------------------------------------------
def live_case(sleeves=None, **kw):
    """Long 100 from bar 1; a $0.50 dividend on bar 6 and a 2-for-1 on bar 8."""
    @weir.strategy(size=weir.units(100), dividends="cash", sleeves=sleeves, name="live_case", **kw)
    def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
        return Orders(entry=go)
    idx = pd.date_range("2026-01-05", periods=12, freq="1D", tz="UTC")
    c = np.array([10.0] * 6 + [9.5] * 2 + [4.75] * 4)
    df = pd.DataFrame({"t": idx, "open": c, "high": c, "low": c, "close": c, "go": [1.0] + [0.0] * 11}, index=idx)
    acts = pd.DataFrame({"effective": [idx[6], idx[8]], "kind": ["dividend", "split"], "value": [0.5, 2.0]})
    return s, df, idx, acts


def feed(live, df, idx, rows, pushes=()):
    """Update ``live`` over ``rows`` of ``df``, pushing ``(row, effective row, fields)`` just before; the cash."""
    out = []
    for i in rows:
        for at, eff, f in pushes:
            if at == i:
                live.event("actions", known_at=idx[at], effective=idx[eff], **f)
        r = df.iloc[i]
        out.append(live.update(t=idx[i], open=r.open, high=r.high, low=r.low, close=r.close, go=r.go).values["cash"])
    return out


DIV, SPLIT = {"cash": 0.5}, {"split": 2.0}


class Live(unittest.TestCase):
    WANT = [10_000.0] * 6 + [10_050.0] * 6

    def test_pushed_before_its_bar(self):
        s, df, idx, acts = live_case()
        want = s.backtest(df, actions=acts).bars
        self.assertEqual(want["cash"].tolist(), self.WANT)
        for engine in ENGINES:
            live = s.live(engine=engine)
            self.assertEqual(feed(live, df, idx, range(12), [(2, 6, DIV), (3, 8, SPLIT)]), self.WANT, engine)
            self.assertEqual(live.log["_cash"].tolist(), [0.0] * 6 + [0.5] + [0.0] * 5)
            self.assertTrue(same(s.backtest(live.log).bars.to_numpy(dtype=float), want.to_numpy(dtype=float)))

    def test_pushed_late_is_paid_on_the_next_row(self):
        # after its bar: a row late, on what is held then, with W0917; and the log replays live
        s, df, idx, _ = live_case()
        for engine in ENGINES:
            live = s.live(engine=engine)
            got, w = caught(feed, live, df, idx, range(12), [(7, 6, DIV), (8, 8, SPLIT)])
            self.assertEqual(got, [10_000.0] * 7 + [10_050.0] * 5)
            self.assertEqual(sum("W0917" in m and "a dividend of" in m for m in w), 1, w)
            self.assertEqual(s.backtest(live.log).bars["cash"].tolist(), got)

    def test_pushed_after_a_later_split_was_applied(self):
        # $0.50 on 100 shares, pushed once they are 200: $50 on the next row, not $100; also across a snapshot
        s, df, idx, _ = live_case()
        for first in ENGINES:
            for second in ENGINES:
                live = s.live(engine=first)
                got, _ = caught(feed, live, df, idx, range(10), [(8, 8, SPLIT)])
                live = weir.load_state(s, live.state_bytes(), engine=second)
                more, w = caught(feed, live, df, idx, range(10, 12), [(10, 6, DIV)])
                self.assertEqual(got + more, [10_000.0] * 10 + [10_050.0] * 2)
                self.assertEqual(sum("W0917" in m and "a dividend of" in m for m in w), 1, w)
                self.assertEqual(live.log["_cash"].tolist(), [0.25, 0.0])
        # one that took effect with the split, or after it, is per new share
        for eff in (8, 9):
            got, _ = caught(feed, s.live(), df, idx, range(12), [(8, 8, SPLIT), (10, eff, {"cash": 0.25})])
            self.assertEqual(got[-1], 10_050.0)

    def test_passed_on_its_update(self):
        s, df, idx, _ = live_case()
        for engine in ENGINES:
            live = s.live(engine=engine)
            got = [live.update(**{**df.iloc[i].to_dict(), "t": idx[i], "_split": 2.0 if i == 8 else 1.0,
                                  "_cash": 0.5 if i == 6 else 0.0}).values["cash"] for i in range(12)]
            self.assertEqual(got, self.WANT)

    def test_warmups_and_restores(self):
        # chunks fed the same table; live after a warmup whose table had later actions; a snapshot with the dividend
        # pending, restored in either engine
        s, df, idx, acts = live_case()
        for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
            for cut in (3, 6, 7, 9):
                live = s.live(engine=a)
                got = live.warmup(df.iloc[:cut], actions=acts).bars["cash"].tolist()
                live = weir.load_state(s, live.state_bytes(), engine=b)
                got += live.warmup(df.iloc[cut:], actions=acts).bars["cash"].tolist()
                self.assertEqual(got, self.WANT, (a, b, cut))
                live = s.live(engine=a)
                got = live.warmup(df.iloc[:cut], actions=acts).bars["cash"].tolist()
                live = weir.load_state(s, live.state_bytes(), engine=b)
                self.assertEqual(got + feed(live, df, idx, range(cut, 12)), self.WANT, (a, b, cut))

    def test_a_dividend_pushed_again_is_ignored(self):
        # pending or paid, also after a restore: W0219, and paid once
        s, df, idx, acts = live_case()
        for engine in ENGINES:
            live = s.live(engine=engine)
            got = live.warmup(df.iloc[:5], actions=acts).bars["cash"].tolist()
            live = weir.load_state(s, live.state_bytes(), engine=engine)
            more, w = caught(feed, live, df, idx, range(5, 12), [(5, 6, DIV), (9, 6, DIV)])
            self.assertEqual(got + more, self.WANT)
            self.assertEqual([("is pending" in m, "was paid" in m) for m in w if "W0219" in m],
                             [(True, False), (False, True)])
            # another dividend, on another date or of another amount, isn't a repeat
            _, w = caught(live.event, "actions", known_at=idx[11], effective=idx[11] + pd.Timedelta("1D"), cash=0.5)
            self.assertEqual(w, [])
        # and a program without dividends keeps its rule: only splits are remembered
        plain = weir.strategy(size=weir.units(100), splits=True)(s.fn).live()
        for _ in range(2):
            _, w = caught(plain.event, "actions", known_at=idx[0], effective=idx[6], cash=0.5)
            self.assertEqual(w, [])

    def test_two_equal_dividends_in_a_table_are_both_paid(self):
        # as `adjusted(..., dividends=True)` applies both (§11)
        s, df, idx, acts = live_case()
        twice = pd.concat([acts, acts.iloc[:1]], ignore_index=True)
        want = [10_000.0] * 6 + [10_100.0] * 6
        self.assertEqual(s.backtest(df, actions=twice).bars["cash"].tolist(), want)
        live = s.live()
        got = live.warmup(df.iloc[:4], actions=twice).bars["cash"].tolist()
        self.assertEqual(got + live.warmup(df.iloc[4:], actions=twice).bars["cash"].tolist(), want)

    def test_two_equal_dividends_in_a_table_are_one_of_their_sum_pushed_live(self):
        # live ignores the second of two equal pushes (W0219), so they are pushed as one: the backtest's bits
        s, df, idx, acts = live_case()
        twice = pd.concat([acts, acts.iloc[:1]], ignore_index=True)
        for engine in ENGINES:
            want = s.backtest(df, actions=twice, engine=engine)
            live = s.live(engine=engine)
            got, w = caught(feed, live, df, idx, range(12), [(4, 6, {"cash": 1.0}), (4, 8, SPLIT)])
            self.assertEqual([m for m in w if "W0219" in m], [])
            self.assertEqual(got, want.bars["cash"].tolist())
            self.assertTrue(same(s.backtest(live.log).bars[list(s.output_names)], want.bars[list(s.output_names)]))
            self.assertEqual(s.backtest(live.log).open_trade, want.open_trade)
            live = s.live(engine=engine)
            got, w = caught(feed, live, df, idx, range(12), [(4, 6, DIV), (4, 6, DIV), (4, 8, SPLIT)])
            self.assertEqual(got, self.WANT)
            self.assertEqual(len([m for m in w if "W0219" in m and "of their sum" in m]), 1)

    def test_a_warmup_that_is_refused_changes_nothing(self):
        s, df, idx, acts = live_case()
        live = s.live()
        live.warmup(df.iloc[:5], actions=acts)
        before = live.state_bytes()
        bad = df.iloc[5:].copy()
        bad.iloc[3, bad.columns.get_loc("t")] = idx[0]
        with self.assertRaises(ValueError):
            live.warmup(bad.reset_index(drop=True), actions=acts)
        self.assertEqual(live.state_bytes(), before)
        self.assertEqual(feed(live, df, idx, range(5, 12)), self.WANT[5:])

    def test_a_malformed_memo_is_a_corrupt_snapshot(self):
        from weir.live import LiveSplits
        from weir.snapshot import CorruptSnapshotError

        class Holder:
            split_memo = b'{"n":0,"pending":[],"applied":[],"prev":[]}'
        LiveSplits(Holder())
        with self.assertRaises(CorruptSnapshotError):
            LiveSplits(Holder(), True)

    def test_an_adjusting_strategy(self):
        # `adjusted(close, dividends=True)` in the rules and dividends in the broker, from the one table
        @weir.strategy(size=weir.units(100), dividends="cash")
        def s(t: weir.Time, open: Price, high: Price, low: Price, close: Price, go: Ratio) -> Orders:
            a = weir.adjusted(close, dividends=True)
            return Orders(entry=go, stop=weir.as_traded(weir.lag(a, 1)) * 0.5)
        _, df, idx, acts = live_case()
        want = s.backtest(df, actions=acts).bars
        self.assertEqual(want["cash"].tolist(), self.WANT)
        for engine in ENGINES:
            live = s.live(engine=engine)
            self.assertEqual(feed(live, df, idx, range(12), [(0, 6, DIV), (0, 8, SPLIT)]), self.WANT)
            self.assertTrue(same(s.backtest(live.log, **live.event_log).bars.to_numpy(dtype=float),
                                 want.to_numpy(dtype=float)))


class Panels(unittest.TestCase):
    def test_a_panel_live_against_its_backtest(self):
        s, df, idx, acts = live_case(sleeves=2, capital=20_000.0)
        long = pd.concat([df.assign(instrument=n) for n in ("A", "B")]).set_index("instrument", append=True).sort_index()
        acts = acts.assign(instrument="B")
        want = s.backtest(long, actions=acts).bars
        self.assertEqual(want.xs("B", level=1)["cash"].tolist(), Live.WANT)
        self.assertEqual(want.xs("A", level=1)["cash"].tolist(), [10_000.0] * 12)
        for a, b in [(x, y) for x in ENGINES for y in ENGINES]:
            live = s.live(universe=["A", "B"], engine=a)
            for i in range(12):
                if i == 5:
                    live = weir.load_state(s, live.state_bytes(), universe=["A", "B"], instruments=live.instruments,
                                           t=idx[4], engine=b)
                    self.assertEqual(live.log.empty, True)
                if i == 2:
                    live.event("actions", "B", known_at=idx[i], effective=idx[6], cash=0.5)
                    live.event("actions", "B", known_at=idx[i], effective=idx[8], split=2.0)
                r = {**df.iloc[i].to_dict(), "t": idx[i]}
                step = live.update(idx[i], {"A": r, "B": r})
                self.assertEqual(step["B"].values["cash"], Live.WANT[i], (a, b, i))
        for engine in ENGINES:
            live = s.live(universe=["A", "B"], engine=engine)
            t = long.index.get_level_values(0)
            got = [live.warmup(x, actions=acts).bars["cash"] for x in (long[t < idx[4]], long[t >= idx[4]])]
            self.assertTrue(same(pd.concat(got), want["cash"]))
            with self.assertRaisesRegex(ValueError, "`_cash` of `A`"):
                live.update(idx[11] + pd.Timedelta("1D"), {"A": {**r, "_split": 1.0, "_cash": -1.0}})


def paying_pf(seed, **kw):
    """``test_broker_splits.random_pf`` with dividends."""
    base = bs.random_pf(seed, **kw)
    return weir.portfolio(name=base.name, capital=base.capital, cash_buffer=0.0, long_only=base.long_only,
                          max_gross=base.max_gross, costs=base.costs, dividends="cash")(base.fn)


class Portfolios(unittest.TestCase):
    def hold(self, **kw):
        @weir.portfolio(capital=10_000.0, cash_buffer=0.0, long_only=False, dividends="cash", **kw)
        def pf(open: Price, close: Price, w: Ratio, r: Bool) -> weir.Weights:
            return weir.Weights(w, rebalance=r)
        return pf

    def test_a_long_is_paid_and_a_short_pays(self):
        idx = pd.date_range("2026-01-05", periods=5, freq="1D", tz="UTC")
        parts = []
        for name, w in (("L", 0.5), ("S", -0.25)):
            px = [10.0, 10, 10, 9.5, 9.5]
            parts.append(pd.DataFrame({"open": px, "close": px, "w": [w, 0, 0, 0, 0], "r": [1.0, 0, 1, 0, 0],
                                       "_split": 1.0, "_cash": [0.0, 0, 0, 0.5, 0]},
                                      index=pd.MultiIndex.from_product([idx, [name]])))
        df = pd.concat(parts).sort_index()
        for engine in ENGINES:
            r = self.hold().backtest(df, engine=engine)
            # 500 long and 250 short held into the ex-date, both sold at its open: +$250, -$125
            self.assertEqual(r.cash.tolist(), [10_000.0, 7_500.0, 7_500.0, 10_000.0, 10_000.0])
            self.assertEqual(r.equity.tolist(), [10_000.0] * 5)
            self.assertEqual(r.trades["pnl"].tolist(), [0.0, 0.0])
            self.assertEqual(r.trades["dividends"].tolist(), [250.0, -125.0])

    def test_random_portfolios(self):
        # both engines, a live warmup in chunks on either, a sweep; and the episodes' P&L add up to the account
        n = 0
        for seed in range(24):
            ticked = seed % 4 == 1
            df, rng = pf_panel(6_500 + seed, ticked)
            df = pf_split(df, rng, n=3, qs=(2.0, 3.0, 0.25, 1.0 / 3.0))
            if ticked:
                df = weir.round_to_tick(df, {"open": 0.01, "close": 0.01})
            df = with_dividends(df, rng)
            pf = paying_pf(seed, lots=seed % 3 != 2, tick=0.01 if ticked else None)
            res = every_way(self, pf, df)
            made = res.trades["pnl"].sum() + sum(
                e["pnl"] + e["units"] * res.instrument(k)["mark"].iloc[-1] for k, e in res.open_trades.items())
            self.assertAlmostEqual(made, res.equity.iloc[-1] - pf.capital, delta=1e-6 * pf.capital, msg=str(seed))
            before = res.bars["units"].groupby(level=1).shift(fill_value=0.0)
            if not pf._lots:  # with lots, a split's bar pays the units its rounding left
                self.assertAlmostEqual(
                    res.trades["dividends"].sum() + sum(e["dividends"] for e in res.open_trades.values()),
                    (before * df["_split"] * df["_cash"]).sum(), delta=1e-6 * pf.capital, msg=str(seed))
            universe = sorted(set(df.index.get_level_values(1)))
            for e in ENGINES:
                self.assertTrue(same(quiet(pf.backtest, df, engine=e).bars, res.bars), seed)
                live = pf.live(universe=universe, engine=e)
                t = df.index.get_level_values(0)
                cut = t.unique()[len(t.unique()) // 2]
                feed_ = df.assign(_delist=0.0)
                a = quiet(live.warmup, feed_[t < cut]).bars
                other = weir.load_state(pf, live.state_bytes(), universe=universe, instruments=live.instruments,
                                        t=t[t < cut].max(), engine=ENGINES[-1])
                b = quiet(other.warmup, feed_[t >= cut]).bars
                self.assertTrue(same(pd.concat([a, b]), res.bars), (seed, e))
            held = res.bars["units"].groupby(level=1).shift(fill_value=0.0)
            n += int(((held.to_numpy() != 0.0) & (df["_cash"].to_numpy() != 0.0)).sum())
        self.assertGreater(n, 100)

    def test_from_a_table_backtest_and_live(self):
        pf = self.hold()
        idx = pd.date_range("2026-01-05", periods=8, freq="1D", tz="UTC")
        px = np.array([10.0] * 4 + [9.5] * 4)
        df = pd.concat([pd.DataFrame({"open": px, "close": px, "w": 0.5, "r": [1.0] + [0.0] * 7},
                                     index=pd.MultiIndex.from_product([idx, [n]])) for n in ("A", "B")]).sort_index()
        acts = pd.DataFrame({"instrument": ["B"], "effective": [idx[4]], "kind": ["dividend"], "value": [0.5]})
        want = pf.backtest(df, actions=acts)
        self.assertEqual(want.cash.tolist(), [10_000.0] + [0.0] * 3 + [250.0] * 4)
        for engine in ENGINES:
            live = pf.live(universe=["A", "B"], engine=engine)
            live.event("actions", "B", known_at=idx[1], effective=idx[4], cash=0.5)
            cash = [live.update(t, {n: {k: float(df[k][t, n]) for k in ("open", "close", "w", "r")} for n in "AB"})
                    .account["cash"] for t in idx]
            self.assertEqual(cash, want.cash.tolist())
            self.assertTrue(same(pf.backtest(live.log).bars, want.bars))


# --- saved programs, the goldens and the fields ------------------------------------------------------------------
class SavedPrograms(unittest.TestCase):
    def test_the_version(self):
        s = strategy()
        self.assertTrue(s.saved_ir().startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))
        self.assertTrue(s.ir.to_text().startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))
        line = next(x for x in s.saved_ir().splitlines() if x.startswith("broker"))
        self.assertTrue(line.endswith(" 0 0 18"), line)  # no tick grid, then the flag word: bits 1 and 4
        self.assertIn("\ninput 8 _cash Price\n", s.saved_ir())
        self.assertTrue(Strategy(rules, "x", splits=True).saved_ir().startswith("weir-ir 18\n"))

    @unittest.skipUnless(bs.RUST, "the Rust engine is not built")
    def test_an_older_file_with_the_bit_is_refused(self):
        from weir import engine_rust
        for prog in (strategy(), paying_pf(0)):
            text = prog.saved_ir()
            for v in (18, 27):
                with self.assertRaisesRegex(RuntimeError, f"bit 4, cash dividends .design 0020., needs IR {DIVIDENDS_IR_VERSION}"):
                    engine_rust.RustProgram(prog.ir, text.replace(f"weir-ir {DIVIDENDS_IR_VERSION}", f"weir-ir {v}", 1))

    def test_the_python_engine_refuses_other_bits_on_a_portfolio(self):
        for word in (1, 4, 32, 2 | 4):
            with self.assertRaisesRegex(ValueError, "only bits 1 .splits. and 4"):
                engine_py.Portfolio((1e5, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, word))


class Goldens(bs.Goldens):
    """``tests/golden/v33_dividends*`` and ``v33_portfolio_dividends*``, as ``test_broker_splits.Goldens`` checks
    phase 3's: written once by the Python engine from ``dividends_golden_program``."""

    def test_the_goldens(self):
        import dividends_golden_program as d
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s, cols = d.columns()
            self.check_one("v33_dividends", s, cols)
            res = s.backtest(d.frame(), engine="python")
            held = res.bars["position"].shift(fill_value=0.0).to_numpy()
            cash = d.frame()["_cash"].to_numpy()
            self.assertGreaterEqual(min(int(((held > 0) & (cash > 0)).sum()), int(((held < 0) & (cash > 0)).sum())), 5)
            p = d.panel_strategy()
            _, grids, presence = d.g.panel_columns(p, d.panel_frame())
            self.check_panel("v33_dividends_panel", p, grids, presence)
            _, cols = d.portfolio_one()
            self.check_one("v33_portfolio_dividends", d.pf, cols)
            _, grids, presence = d.g.panel_columns(d.pf, d.portfolio_frame())
            self.check_panel("v33_portfolio_dividends", d.pf, grids, presence)


class PaperRuns(unittest.TestCase):
    """A paper run reads ``_cash`` from its bars, and its files are the backtest's (``weir.run``)."""

    def test_a_portfolio_and_a_strategy(self):
        import test_paper_run_review as tr
        case = tr.OddValues("test_splits_categories_and_delistings")
        case.setUp()
        self.addCleanup(case.doCleanups)
        trades = 0
        for seed in range(6):
            df, rng = pf_panel(6_700 + seed)
            df = with_dividends(pf_split(df, rng, n=2), rng).assign(_delist=0.0)
            pf = paying_pf(seed, lots=seed % 2 == 0)
            run_ = case.run_it(pf, tr.utc(df))  # checks trades.csv against the backtest's own table
            trades += len(tr.cells(os.path.join(run_.run_dir, "trades.csv")))
            tr.replay(run_.run_dir, pf, engine="python")
        self.assertGreater(trades, 10)
        s = weir.strategy(size=weir.units(1), dividends="cash", name="paid")(tr.cross.fn)
        paid = tr.bars(20).assign(_split=1.0, _cash=np.r_[np.zeros(12), 0.25, np.zeros(7)])
        run_ = case.run_it(s, paid)
        tr.replay(run_.run_dir, s)
        for v in (nan, -1.0, math.inf):
            case.refused(s, paid.assign(_cash=np.r_[np.zeros(12), v, np.zeros(7)]), "`_cash`")
        with self.assertRaisesRegex(tr.DataError, "a `_cash` column"):
            case.run_it(s, paid.drop(columns="_cash"))


if __name__ == "__main__":
    unittest.main()
