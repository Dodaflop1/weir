"""IR 27's two corrections, and the programs saved before them.

- LUC-176: at a rebalance when a held instrument has no row, a portfolio with ``absent="hold"`` sizes the others on
  the whole account. They share ``max_gross`` less the size of what is held aside, and a target of 0 always closes.
- LUC-178: a stop or target that fills only in part at the open leaves the rest paying (or receiving) that bar's
  funding, as a market exit does (design 0022, D10).

Hand cases with exact numbers; random programs on both engines, live, and restored on the other engine, against rules
written here apart from the kernels; and the same programs as saved before IR 27, which keep their results."""

import math
import os
import re
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from lost_ids import restarted  # noqa: E402
from before_ir27 import before_ir27  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_margin import live_rows  # noqa: E402
from test_portfolio import invariants, quiet, random_portfolio  # noqa: E402
from test_portfolio_live import feed, first_universe, sections, step_mismatch  # noqa: E402
from test_portfolio_lots import lot_portfolio  # noqa: E402
from test_zero_prices import odd_panel  # noqa: E402
from weir import (Bool, Breakeven, Capacity, Costs, Orders, Price, Ratio, Volume, Weights, from_entry,  # noqa: E402
                  portfolio, units)
from weir.orders import Strategy  # noqa: E402

RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if RUST else ["python"]
SEEDS = range(40)
DAYS = pd.date_range("2024-01-01", periods=5, freq="D")


def book(**kw):
    kw = {"capital": 1000.0, "long_only": False, "max_gross": 4.0, "cash_buffer": 0.0, **kw}

    @portfolio(name="book", **kw)
    def pf(open: Price, close: Price, w: Ratio, go: Ratio) -> Weights:
        return Weights(w, rebalance=go > 0.0)
    return pf


def missing(prices=None, **weights):
    """Four days, every price 10 unless ``prices`` gives an instrument's: a rebalance on days 1 and 3, and A has no
    row on day 3."""
    out = {}
    for name, w in weights.items():
        p = (prices or {}).get(name, [10.0] * 4)
        out[name] = pd.DataFrame({"open": p, "close": p, "w": w, "go": [1.0, 0.0, 1.0, 0.0]}, index=DAYS[:4],
                                 dtype=float)
    df = pd.concat(out, names=["instrument", "time"]).swaplevel().sort_index()
    return df.drop((DAYS[2], "A"))


def bars_same(a, b) -> bool:
    return all(same(a[c].to_numpy(), b[c].to_numpy()) for c in a.columns)


class PortfolioHand(unittest.TestCase):
    def run_all(self, pf, df):
        out = [quiet(pf.backtest, df, engine=e).bars for e in ENGINES]
        self.assertTrue(bars_same(out[0], out[-1]))
        secs = sections(df)
        for engine in ENGINES:
            lv = pf.live(universe=first_universe(secs), engine=engine)
            self.assertIsNone(step_mismatch(quiet(feed, lv, secs), quiet(pf.backtest, df, engine=engine)))
        return out[0]

    def units(self, pf, df):
        return self.run_all(pf, df)["units"].unstack().iloc[-1].to_dict()

    def test_a_target_of_zero_closes(self):
        """A is 3 times the account and missing: B, whose target is 0, is closed."""
        self.assertEqual(self.units(book(), missing(A=[3] * 4, B=[.5, .5, 0, 0])), {"A": 300.0, "B": 0.0})

    def test_an_absent_short_adds_nothing(self):
        """A is short the whole account: B stays at 100% of the account, not 200%."""
        self.assertEqual(self.units(book(), missing(A=[-1] * 4, B=[1] * 4)), {"A": -100.0, "B": 100.0})

    def test_fixed_weights_keep_their_size(self):
        pf = book(long_only=True, max_gross=1.0)
        b = self.run_all(pf, missing(A=[.5] * 4, B=[.5] * 4))
        self.assertEqual(b["units"].unstack().iloc[-1].to_dict(), {"A": 50.0, "B": 50.0})
        self.assertEqual(b.loc[(DAYS[2], "B"), ["target", "order"]].tolist(), [0.5, 0.0])

    def test_the_others_share_what_max_gross_leaves(self):
        """B and C ask for 0.75 and 0.25 of the account; A holds half of it, so they get half: 0.375 and 0.125."""
        pf = book(long_only=True, max_gross=1.0)
        b = self.run_all(pf, missing(A=[.5] * 4, B=[.25, .25, .75, .75], C=[.25] * 4))
        self.assertEqual(b["units"].unstack().iloc[-1].to_dict(), {"A": 50.0, "B": 37.5, "C": 12.5})
        self.assertEqual(b.loc[DAYS[2], "target"].to_dict(), {"B": 0.375, "C": 0.125})
        self.assertEqual(b["scaled"].iloc[-1], 0.0)  # the weights themselves are within max_gross: no W0904

    def test_a_short_uses_its_size_of_max_gross(self):
        """A is short half the account, so B can hold the other half of ``max_gross=1``."""
        self.assertEqual(self.units(book(max_gross=1.0), missing(A=[-.5] * 4, B=[.5, .5, 1, 1])),
                         {"A": -50.0, "B": 50.0})

    def test_a_holding_that_uses_all_of_max_gross(self):
        """A doubled to 100% of what `max_gross` allows (2,000 of an account of 2,000): nothing is left for B."""
        pf = book(long_only=True, max_gross=1.0)
        df = missing({"A": [10, 20, 20, 20]}, A=[1] * 4, B=[0, 0, .5, .5])
        df.loc[(DAYS[1], "A"), "open"] = 10.0
        b = self.run_all(pf, df)
        self.assertEqual(b.loc[(DAYS[2], "B"), "equity"], 2000.0)
        self.assertEqual(b["units"].unstack().iloc[-1].to_dict(), {"A": 100.0, "B": 0.0})

    def test_when_the_sizes_are_as_before(self):
        """Long-only, `max_gross=1` and present weights that add up to 1: with A's 1/4 kept, B and C share the other
        3/4 as before. Each condition is needed."""
        def sizes(a, b1, b, **kw):
            df = missing(A=[a] * 4, B=[b1, b1, b, b], C=[b1, b1, b, b])
            with before_ir27():
                was = book(**kw)
            return [quiet(pf.backtest, df).bars["units"].unstack().iloc[-1].to_dict() for pf in (was, book(**kw))]
        cash = {"long_only": True, "max_gross": 1.0}
        for want, args, kw in (((37.5, 37.5), (0.25, 0.375, 0.5), cash),
                               ((37.5, 50.0), (0.25, 0.375, 0.5), {**cash, "max_gross": 2.0}),
                               ((22.5, 20.0), (0.1, 0.2, 0.5), {**cash, "max_gross": 0.5}),
                               ((22.5, 30.0), (0.25, 0.3, 0.3), cash),
                               ((62.5, 37.5), (-0.25, 0.375, 0.5), {"max_gross": 1.0})):
            with self.subTest(args=args, kw=kw):
                for units_, got in zip(want, sizes(*args, **kw)):
                    self.assertAlmostEqual(got["B"], units_, 9)
                    self.assertAlmostEqual(got["C"], units_, 9)

    def test_min_notional_still_skips_a_close(self):
        """B is worth 150 at day 3's close, below 200: its order to close is skipped (D8), before and after."""
        df = missing(A=[0.5] * 4, B=[0.25, 0.25, 0.0, 0.0], prices={"B": [10.0, 10.0, 6.0, 6.0]})
        self.assertEqual(self.units(book(min_notional=200.0), df), {"A": 50.0, "B": 25.0})
        self.assertEqual(self.units(book(min_notional=100.0), df), {"A": 50.0, "B": 0.0})

    def test_a_price_below_zero_keeps_the_old_sizing(self):
        """C, not held, closes at -1: B is cut to a quarter, as before LUC-176."""
        df = missing(A=[0.5] * 4, B=[0.5] * 4, C=[0.0] * 4, prices={"C": [-1.0] * 4})
        self.assertEqual(self.units(book(), df), {"A": 50.0, "B": 25.0, "C": 0.0})

    def test_the_limit_holds_after_costs(self):
        """The room is what `max_gross` leaves of the equity after this rebalance's costs, so that a cash account can
        pay for its buys: A 500 of 1,000, and B's buy costs 1%, B + 1% of B = 500."""
        for basis in ("solve", "pre_trade"):
            pf = book(long_only=True, max_gross=1.0, costs=Costs(commission_pct=1.0), cost_basis=basis)
            df = missing(A=[.5] * 4, B=[0, 0, 1, 1])
            b = self.run_all(pf, df)
            cash = b.loc[(DAYS[2], "B"), "cash"]
            self.assertAlmostEqual(b.loc[(DAYS[2], "B"), "order"] * 10.0, cash / 1.01 if basis == "solve"
                                   else cash - 0.01 * cash, delta=1e-9)
            self.assertGreaterEqual(b["cash"].iloc[-1], -1e-9)
            self.assertEqual(b["shortfalls"].iloc[-1], 0.0)

    def test_costs_above_the_account_still_close(self):
        """Nothing is left to size with after an order fee of more than the account: C's target is 0, so it closes."""
        pf = book(costs=Costs(commission_per_order=300.0), capital=1000.0)
        b = self.run_all(pf, missing(A=[.1] * 4, B=[0, 0, 1, 1], C=[.1, .1, 0, 0]))
        self.assertEqual(b.loc[(DAYS[2], "C"), "order"], -b.loc[(DAYS[2], "C"), "units"])
        self.assertEqual(b.loc[(DAYS[2], "B"), "order"], 0.0)


class PortfolioRandom(unittest.TestCase):
    def cases(self, **kw):
        for seed in SEEDS:
            for make, odd in ((random_portfolio, (1.0, 40.0)), (lot_portfolio, (1.0, 40.0))):
                yield seed, make(seed, absent="hold", **kw), odd_panel(seed, odd)

    def test_engines_and_the_limit(self):
        """Rust == Python; and at each rebalance the positions aimed at, with what is held aside, stay within
        ``max_gross`` of the account."""
        rows = bound = 0
        for seed, pf, df in self.cases():
            with self.subTest(pf.name):
                out = [quiet(pf.backtest, df, engine=e).bars for e in ENGINES]
                self.assertTrue(bars_same(out[0], out[-1]))
                if pf.fills == "close":
                    continue
                b = out[0]
                held, mark = {}, {}
                for t, g in b.groupby(level=0):
                    here = g.droplevel(0)
                    aside = [n for n, u in held.items() if u != 0.0 and n not in here.index]
                    held.update(here["units"].to_dict())
                    mark.update(here["mark"].to_dict())
                    eq = here["equity"].iloc[0]
                    aside += [n for n in here.index if math.isnan(here["target"][n]) and held[n] != 0.0]
                    if here["rebalanced"].iloc[0] != 1.0 or not aside or eq <= 0.0 or here["target"].isna().all():
                        continue
                    size = sum(abs(held[n] * mark[n]) for n in aside)
                    targets = here["target"].abs().sum() * eq
                    if not here["target"].abs().sum() > 0.0:
                        continue
                    rows += 1
                    self.assertLessEqual(targets + size, max(pf.max_gross * eq, size) * (1 + 1e-9), t)
                    bound += targets + size > (pf.max_gross - 0.06) * eq
        self.assertGreater(rows, 80)
        self.assertGreater(bound, 20)

    def test_live_and_restores(self):
        for seed, pf, df in self.cases(fills="tradingview"):
            secs = sections(df)
            for engine in ENGINES:
                with self.subTest(pf.name, engine=engine):
                    lv = pf.live(universe=first_universe(secs), engine=engine)
                    half = len(secs) // 2
                    steps = quiet(feed, lv, secs[:half])
                    back = weir.load_state(pf, lv.state_bytes(), universe=lv.universe, instruments=lv.instruments,
                                           engine=ENGINES[ENGINES.index(engine) - 1])
                    more = quiet(feed, lv, secs[half:])
                    self.assertEqual(restarted(quiet(feed, back, secs[half:]), more), repr(more))
                    self.assertEqual(back.state_bytes(), lv.state_bytes())
                    self.assertIsNone(step_mismatch(steps + more, quiet(pf.backtest, df, engine=engine)))

    def test_the_account_is_its_fills(self):
        for seed in SEEDS:
            # without a fee per order: with one, a trade too small for the estimate can leave a cash account a little
            # below 0, before and after LUC-176
            costs = Costs(commission_pct=1.0, commission_per_unit=0.01, slippage=0.05)
            pf, df = random_portfolio(seed, absent="hold", costs=costs), odd_panel(seed, (1.0, 40.0))
            with self.subTest(seed=seed):
                self.assertIsNone(invariants(pf, df, quiet(pf.backtest, df, engine="python")))

    def test_without_a_missing_row_nothing_changes(self):
        """On panels with every row, and at every rebalance with nothing held aside, the results are bit for bit what
        a program saved before gives."""
        moved = 0
        for seed in SEEDS:
            pf, gaps = random_portfolio(seed, absent="hold"), odd_panel(seed, (1.0, 40.0))
            with before_ir27():
                was = random_portfolio(seed, absent="hold")
            names = gaps.index.unique(1)
            full = gaps.unstack().ffill().bfill().stack()[gaps.columns]
            self.assertEqual(len(full), len(names) * gaps.index.unique(0).size)
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    self.assertTrue(bars_same(quiet(pf.backtest, full, engine=engine).bars,
                                              quiet(was.backtest, full, engine=engine).bars))
            moved += not bars_same(quiet(pf.backtest, gaps).bars, quiet(was.backtest, gaps).bars)
        self.assertGreater(moved, 8)


# --- LUC-178 ---------------------------------------------------------------------------------------------------------
def rest_strategy(tick=None, on_fill=False, **kw):
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, stp: P, tgt: P, fund: Price) -> Orders:
        return Orders(entry=sig, stop=stp, target=tgt, funding=fund, exits_on_fill_bar=on_fill)
    kw = {"size": units(1000), "capital": 1_000_000.0, "bar": "1D", "capacity": Capacity(0.1), **kw}
    return Strategy(rules, "rest", **kw)


def rest_frame(rows):
    """``rows``: (open, high, low, close, volume, sig, stop, target, funding)."""
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume", "sig", "stp", "tgt", "fund"],
                        index=pd.date_range("2024-01-01", periods=len(rows)), dtype=float)


NAN = math.nan
BIG = 1e9
LOW, HIGH = 1.0, 1000.0  # levels no price reaches (a NaN one would leave both as they were, design 0014)


class FundingHand(unittest.TestCase):
    def run_all(self, s, df):
        ref = None
        for engine in ENGINES:
            b = quiet(s.backtest, df, engine=engine).bars
            ref = b if ref is None else ref
            self.assertTrue(bars_same(b, ref), engine)
            lv = s.live(engine=engine)
            steps = [quiet(lv.update, **r).values for r in live_rows(s, df)]
            got = np.array([[v[c] for c in s.bar_columns] for v in steps])
            self.assertTrue(same(got, ref[list(s.bar_columns)].to_numpy()), (engine, "live"))
        return ref

    def test_a_stop_part_filled_at_the_open(self):
        """1,000 held at $1 a unit; the open is through the stop and 400 fill: the 600 left pay 600."""
        rows = [(100, 100, 100, 100, BIG, 1, 90, HIGH, 0), (100, 100, 100, 100, 4000, 0, 90, HIGH, 1),
                (88, 95, 85, 86, BIG, 0, 90, HIGH, 1), (86, 86, 86, 86, BIG, 0, 90, HIGH, 1)]
        for tick in (None, 0.25):
            b = self.run_all(rest_strategy(tick), rest_frame(rows))
            self.assertEqual(b["position"].tolist(), [0.0, 1000.0, 600.0, 0.0])
            self.assertEqual(b["funding"].tolist(), [0.0, 1000.0, 1600.0, 1600.0])
            self.assertEqual(b["cash"].iloc[-1], 1_000_000.0 - 400 * 12 - 600 * 14 - 1600)

    def test_a_target_and_a_short(self):
        """A short's target at 90 is gapped through; the 600 left receive 600."""
        rows = [(100, 100, 100, 100, BIG, -1, HIGH, 90, 0), (100, 100, 100, 100, 4000, 0, HIGH, 90, 1),
                (88, 95, 85, 86, BIG, 0, HIGH, 90, 1), (86, 86, 86, 86, BIG, 0, HIGH, 90, 1)]
        b = self.run_all(rest_strategy(), rest_frame(rows))
        self.assertEqual(b["exit_reason"].iloc[2], 2.0)
        self.assertEqual(b["funding"].tolist(), [0.0, -1000.0, -1600.0, -1600.0])

    def test_a_breakeven_alone(self):
        """No stop or target: the low of 94 goes past the trigger at 95, so the target is pinned at the entry, 100. The
        next open is past it and 400 fill: the 600 left pay 600."""
        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, fund: Price) -> Orders:
            return Orders(entry=sig, breakeven=from_entry(-0.05), funding=fund)
        s = Strategy(rules, "be", size=units(1000), capital=1_000_000.0, bar="1D", capacity=Capacity(0.1))
        rows = [(100, 100, 100, 100, BIG, 1, 0, 0, 0), (100, 100, 94, 98, 4000, 0, 0, 0, 1),
                (110, 110, 110, 110, BIG, 0, 0, 0, 1), (110, 110, 110, 110, BIG, 0, 0, 0, 1)]
        b = self.run_all(s, rest_frame(rows).drop(columns=["stp", "tgt"]))
        self.assertEqual(b["position"].tolist(), [0.0, 1000.0, 600.0, 0.0])
        self.assertEqual(b["exit_reason"].iloc[2], 2.0)
        self.assertEqual(b["funding"].tolist(), [0.0, 1000.0, 1600.0, 1600.0])

    def test_nothing_fills(self):
        """No volume: the whole position stays, and pays."""
        rows = [(100, 100, 100, 100, BIG, 1, 90, HIGH, 0), (100, 100, 100, 100, 0, 0, 90, HIGH, 1),
                (88, 95, 85, 86, BIG, 0, 90, HIGH, 1), (86, 86, 86, 86, BIG, 0, 90, HIGH, 1)]
        b = self.run_all(rest_strategy(), rest_frame(rows))
        self.assertEqual((b["position"].iloc[2], b["funding"].iloc[2]), (1000.0, 2000.0))

    def test_a_whole_fill_pays_nothing(self):
        rows = [(100, 100, 100, 100, BIG, 1, 90, HIGH, 0), (100, 100, 100, 100, BIG, 0, 90, HIGH, 1),
                (88, 95, 85, 86, BIG, 0, 90, HIGH, 1), (86, 86, 86, 86, BIG, 0, 90, HIGH, 1)]
        b = self.run_all(rest_strategy(), rest_frame(rows))
        self.assertEqual(b["funding"].tolist(), [0.0, 1000.0, 1000.0, 1000.0])

    def test_the_entrys_own_bar(self):
        """`exits_on_fill_bar=True` and a stop above the open: 1,000 fill at the open and use its whole budget of
        1,000, so the stop there fills nothing, and the position pays."""
        rows = [(100, 100, 100, 100, 10_000, 1, 105, HIGH, 0), (100, 101, 99, 100, BIG, 0, 105, HIGH, 1),
                (100, 100, 100, 100, BIG, 0, 105, HIGH, 1)]
        b = self.run_all(rest_strategy(on_fill=True), rest_frame(rows))
        self.assertEqual((b["position"].iloc[1], b["funding"].iloc[1]), (1000.0, 1000.0))

    def test_the_constant_rate(self):
        rows = [(100, 100, 100, 100, BIG, 1, 90, HIGH, NAN), (100, 100, 100, 100, 4000, 0, 90, HIGH, NAN),
                (88, 95, 85, 86, BIG, 0, 90, HIGH, NAN)]

        def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio, stp: Price) -> Orders:
            return Orders(entry=sig, stop=stp)
        s = Strategy(rules, "rate", size=units(1000), capital=1e6, bar="1D", capacity=Capacity(0.1), funding_pct=1.0,
                     funding_every="1D")
        b = self.run_all(s, rest_frame(rows))
        np.testing.assert_allclose(b["funding"], [0.0, 1000.0, 1000.0 + 600 * 0.86], rtol=1e-14)


class FundingRandom(unittest.TestCase):
    def data(self, seed):
        rng = np.random.default_rng(178_000 + seed)
        n = 160
        c = 200 + np.cumsum(rng.integers(-6, 7, n))
        o = c + rng.integers(-6, 7, n)
        c, o = np.maximum(c, 40) * 0.25, np.maximum(o, 40) * 0.25
        return pd.DataFrame({
            "open": o, "high": np.maximum(o, c) + rng.integers(0, 3, n) * 0.25,
            "low": np.minimum(o, c) - rng.integers(0, 3, n) * 0.25, "close": c,
            "volume": rng.choice([0.0, 2000.0, 6000.0, 1e6, NAN], n), "sig": rng.integers(-1, 2, n).astype(float),
            "ex": (rng.random(n) < 0.1).astype(float), "fund": rng.integers(-4, 9, n) / 64.0},
            index=pd.date_range("2024-01-01", periods=n, freq="1h"))

    def strategy(self, seed):
        tick = [None, 0.25][seed % 2]
        P = Price if tick is None else Price(tick=tick)
        reverse, on_fill, be = seed % 3 == 0, seed % 3 == 1, seed % 5 == 0

        def rules(open: P, high: P, low: P, close: P, volume: Volume, sig: Ratio, ex: Bool, fund: Price) -> Orders:
            kw = {"breakeven": Breakeven(from_entry(0.0078125), moves="stop")} if be else {}
            return Orders(entry=sig, exit=ex, stop=from_entry(-0.015625), target=from_entry(0.03125), funding=fund,
                          when_in_position="reverse" if reverse else "ignore", exits_on_fill_bar=on_fill, **kw)
        margin = weir.Margin(0.5, 0.25, liquidation_fee_pct=0.0) if seed % 4 == 3 else None
        return Strategy(rules, f"rest{seed}", size=units(1000), bar="1h", capacity=Capacity(0.1), margin=margin,
                        capital=60_000.0 if margin else 1_000_000.0)

    def test_every_bar_charges_what_was_held_after_the_open(self):
        """Without costs a fill at the open has the open's price, so the position after the open's fills can be read
        from the fills alone; each bar's funding is that position times the bar's rate."""
        parts = changed = 0
        for seed in SEEDS:
            s, df = self.strategy(seed), self.data(seed)
            with before_ir27():
                was = self.strategy(seed)
            out = [quiet(s.backtest, df, engine=e).bars for e in ENGINES]
            with self.subTest(seed=seed):
                self.assertTrue(bars_same(out[0], out[-1]))
                b = out[0]
                charged = np.diff(np.r_[0.0, b["funding"]])
                pos = np.r_[0.0, b["position"].to_numpy()[:-1]]
                for i in range(len(b)):
                    o, held, row = df["open"].iloc[i], pos[i], b.iloc[i]
                    fills = [(row["exit_price"], row["exit_qty"], row["exit_reason"]),
                             (row["entry_price"], row["entry_qty"], 0.0)]
                    after = held + sum(q for p, q, why in fills if p == o)
                    part = row["exit_price"] == o and row["exit_reason"] in (1.0, 2.0) and after != 0.0
                    if row["exit_reason"] in (1.0, 2.0) and math.isnan(row["exit_price"]):
                        continue  # an exit due that filled nothing has no price to place it by (the hand cases do)
                    self.assertAlmostEqual(charged[i], after * df["fund"].iloc[i], delta=1e-6, msg=str(i))
                    parts += part
                old = [quiet(was.backtest, df, engine=e).bars for e in ENGINES]
                self.assertTrue(bars_same(old[0], old[-1]))
                changed += not same(old[0]["funding"].to_numpy(), b["funding"].to_numpy())
                self.assertTrue(same(old[0]["volume"].to_numpy(), b["volume"].to_numpy()))
        self.assertGreater(parts, 60)
        self.assertGreater(changed, 25)

    def test_live_and_restores(self):
        for seed in SEEDS:
            s, df = self.strategy(seed), self.data(seed)
            rows = live_rows(s, df)
            ref = quiet(s.backtest, df, engine="python").bars[list(s.bar_columns)].to_numpy()
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    lv = s.live(engine=engine)
                    got = []
                    for i, r in enumerate(rows):
                        if i and i % 37 == 0:
                            lv = weir.load_state(s, lv.state_bytes(), engine=ENGINES[(i // 37) % len(ENGINES)])
                        values = quiet(lv.update, **r).values
                        got.append([values[c] for c in s.bar_columns])
                    self.assertTrue(same(np.array(got), ref))


# --- the mark --------------------------------------------------------------------------------------------------------
class Marks(unittest.TestCase):
    def version(self, prog):
        first = prog.ir.to_text().split("\n", 1)[0]
        self.assertEqual(prog.saved_ir().split("\n", 1)[0], first)
        return int(first.split()[1])

    def test_only_affected_programs_are_marked(self):
        def rules(**fields):
            def f(open: Price, high: Price, low: Price, close: Price, volume: Volume, fund: Price) -> Orders:
                kw = {k: fund if v == "fund" else v for k, v in fields.items()}
                return Orders(entry=1.0, **kw)
            return f
        cap = {"capacity": Capacity(0.1), "bar": "1D"}
        stop = {"stop": from_entry(-0.1)}
        for want, fields, kw in ((27, {**stop, "funding": "fund"}, cap),
                                 (27, {"target": from_entry(0.1), "funding": "fund"}, cap),
                                 (27, {"breakeven": from_entry(0.1), "funding": "fund"}, cap),
                                 (27, stop, {**cap, "funding_pct": 0.01, "funding_every": "8h"}),
                                 (16, {"funding": "fund"}, cap),                          # nothing fills in part
                                 (16, stop, {**cap, "borrow_pct": 5.0}),                  # no funding
                                 (16, {**stop, "funding": "fund"}, {"bar": "1D"}),        # no capacity
                                 (15, stop, {"capacity": Capacity(0.1)})):
            with self.subTest(fields=sorted(fields), kw=sorted(kw)):
                s = Strategy(rules(**fields), "s", size=units(1), **kw)
                self.assertEqual(self.version(s), want)
                with before_ir27():
                    was = Strategy(rules(**fields), "s", size=units(1), **kw)
                same_print = s._program(None).fingerprint == was._program(None).fingerprint
                self.assertEqual(same_print, want != 27)
        self.assertEqual(self.version(book()), 27)
        self.assertEqual(self.version(book(absent="last_close")), 9)

    @unittest.skipUnless(RUST, "the Rust engine is not built")
    def test_older_versions_refuse_the_marks(self):
        from weir import engine_rust
        for prog, says in ((book(), "absent rule 2 (LUC-176) needs IR 27"),
                           (rest_strategy(), "needs IR 27 or later (this file is IR 26)")):
            text = prog.saved_ir().replace("weir-ir 27\n", "weir-ir 26\n", 1)
            with self.assertRaisesRegex(Exception, re.escape(says)):
                engine_rust.RustProgram(prog.ir, text)
        text = book().saved_ir()
        line = next(ln for ln in text.splitlines() if ln.startswith("portfolio "))
        self.assertEqual(line.split()[-1], "2.0")
        with self.assertRaisesRegex(Exception, "invalid absent rule 3"):
            engine_rust.RustProgram(book().ir, text.replace(line, line[:-3] + "3.0"))

    def test_a_snapshot_from_before_is_refused(self):
        """The recompiled source has another fingerprint, so a live run can't carry on with other numbers (D9)."""
        with before_ir27():
            was, old = book(), rest_strategy()
        lv = was.live(universe=["A"])
        with self.assertRaises(weir.WrongProgramError):
            weir.load_state(book(), lv.state_bytes(), universe=["A"], instruments=lv.instruments)
        with self.assertRaises(weir.WrongProgramError):
            weir.load_state(rest_strategy(), old.live().state_bytes())

    def test_a_saved_program_keeps_its_results(self):
        with before_ir27():
            pf, s = book(), rest_strategy()
        for engine in ENGINES:
            b = quiet(pf.backtest, missing(A=[-1] * 4, B=[1] * 4), engine=engine).bars
            self.assertEqual(b["units"].unstack().iloc[-1].to_dict(), {"A": -100.0, "B": 200.0})
            rows = [(100, 100, 100, 100, BIG, 1, 90, HIGH, 0), (100, 100, 100, 100, 4000, 0, 90, HIGH, 1),
                    (88, 95, 85, 86, BIG, 0, 90, HIGH, 1)]
            b = quiet(s.backtest, rest_frame(rows), engine=engine).bars
            self.assertEqual(b["funding"].tolist(), [0.0, 1000.0, 1000.0])


class Goldens(unittest.TestCase):
    """``tests/golden/v27_*`` were written once from ``corrections_golden_program``: its programs and data still match
    them. (``cargo test`` checks that Rust reproduces them.)"""

    def lines(self, name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    def strip(self, text):
        return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]

    def check(self, line, ins, outs):
        a, b = line.split("->")
        for text, got in ((a, ins), (b, outs)):
            want = np.array([int(v, 16) for v in text.split()], dtype=np.uint64).view(np.float64)
            self.assertTrue(same(want, np.array(got)))

    def test_they_still_match(self):
        import corrections_golden_program as g
        for prog, cols in (g.columns(), g.portfolio_one()):
            with open(os.path.join(HERE, "golden", prog.name + ".weir-ir"), encoding="utf-8") as f:
                self.assertEqual(self.strip(f.read()), self.strip(prog.saved_ir()))
            out = np.asarray(quiet(prog._program(None).batch, cols))
            golden = self.lines(prog.name + ".golden")
            self.assertEqual(len(golden), len(cols[0]))
            for i, line in enumerate(golden):
                self.check(line, [c[i] for c in cols], out[:, i])
        prog, grids, presence = g.panel_columns()
        cube = np.asarray(quiet(prog._program(None).batch_panel, grids, presence))
        golden = self.lines(prog.name + ".panel-golden")
        self.assertEqual(len(golden) - 1, int(presence.sum()))
        for line in golden[1:]:
            at, rest = line.split(":")
            r, lane = map(int, at.split())
            self.check(rest, [c[r, lane] for c in grids], cube[:, r, lane])

    def test_they_hold_the_cases(self):
        import corrections_golden_program as g
        with before_ir27():
            was = g.strategy()
        now, then = (quiet(s.backtest, g.frame()).bars["funding"].to_numpy() for s in (g.strategy(), was))
        self.assertGreater(int((np.diff(now) != np.diff(then)).sum()), 5)


if __name__ == "__main__":
    unittest.main()
