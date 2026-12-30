"""With ``margin=`` and ``capacity=``, what is left of a stop, target or breakeven that the volume cap cut keeps its
liquidation level for the rest of the bar (design 0022, §3.6 and §13).

Hand cases, each worked out here from 0022 §3.2's formulas, on both engines and live: long and short, a cut inside the
bar, at a gapped open (before the level and past it), a target cut before the drop, one that fills nothing, brackets on
the fill bar, sleeves. Then a random corpus: no position a cut stop leaves is still open on a bar that went through its
level; Rust == Python; batch == live, snapshots included."""

import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Breakeven, Capacity, Costs, Margin, Orders, Price, Ratio, Volume, engine_py, from_entry,  # noqa: E402
                  load_state, percent_of_equity, strategy, trail, units)

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
STOP, TARGET, REST, LIQ = engine_py.STOP, engine_py.TARGET, engine_py.REST, engine_py.LIQUIDATION
CAPITAL, M, FEE = 1000.0, 0.05, 0.01
OPEN = [(100, 100, 100, 100, 1e6), (100, 101, 99.5, 100, 1e6)]  # the signal, then 100 units bought or sold at 100
# the decision's volume, 1e6, caps nothing at the open; `THIN` is the bar before a gap, whose volume caps the open
THIN = [(100, 100, 100, 100, 1e6), (100, 101, 99.5, 100, 100)]
AFTER = [(99, 103, 98, 102, 1e6), (102, 103, 101, 102, 1e6)]


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def frame(rows, side=1.0):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], dtype=float,
                      index=pd.date_range("2024-01-01", periods=len(rows), freq="D", tz="UTC"))
    if side < 0:  # the mirror image around 100
        df = df.assign(open=200 - df.open, high=200 - df.low, low=200 - df.high, close=200 - df.close)
    return df.assign(e=[side] + [0.0] * (len(df) - 1))


def hand(*, stop=-0.02, target=None, fill_bar=False, breakeven=None, sleeves=None, costs=None, deficit="owe", **kw):
    def capped(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio) -> Orders:
        level = {} if stop is None else {"stop": from_entry(stop)}
        if target is not None:
            level["target"] = from_entry(target)
        if breakeven is not None:
            level["breakeven"] = breakeven
        return Orders(entry=e, exits_on_fill_bar=fill_bar, **level)
    return strategy(capped, size=units(100), capital=CAPITAL * (sleeves or 1), sleeves=sleeves, costs=costs,
                    margin=Margin(initial=0.1, maintenance=M, liquidation_fee_pct=100 * FEE, deficit=deficit),
                    capacity=Capacity(max_participation=0.1), **kw)


def level(side, u, avg, cash):
    """0022 §3.2: where the equity of ``u`` units is their maintenance requirement."""
    return (u * avg - cash) / (u * (1 - M)) if side > 0 else (cash + u * avg) / (u * (1 + M))


class Hand(unittest.TestCase):
    def check(self, s, df, bar, side, first, reason, filled=10.0, at=None, entry=100.0, open_fill=False):
        """On bar ``bar``, ``filled`` units leave at ``first`` for ``reason`` and the other units are liquidated: at
        their own level, or at ``at``. Returns the Rust result."""
        left = 100.0 - filled
        cash = CAPITAL + side * filled * (first - entry) if filled else CAPITAL
        px = level(side, left, entry, cash) if at is None else at
        end = cash + side * left * (px - entry) - FEE * left * px
        for engine in ENGINES:
            with self.subTest(engine=engine):
                res = quiet(s.backtest, df, engine=engine)
                b = res.bars.iloc[bar]
                self.assertEqual((b["exit_reason"], b["exit2_reason"]), (reason, LIQ))
                if filled:
                    self.assertAlmostEqual(b["exit_price"], first, places=9)
                self.assertAlmostEqual(b["exit_qty"], -side * filled, places=9)
                self.assertAlmostEqual(b["exit2_qty"], -side * left, places=9)
                self.assertAlmostEqual(b["exit2_price"], px, places=9)
                self.assertEqual((b["position"], b["next_exit"]), (0.0, 0.0))
                self.assertAlmostEqual(b["cash"], end, places=8)
                self.assertTrue((res.bars["position"].iloc[bar:] == 0.0).all())
                self.assertEqual(len(res.trades), 1)
                self.assertAlmostEqual(res.trades["pnl"].iat[0], end - CAPITAL, places=8)
                self.assertEqual(res.margin["liquidations"], 1)
                live = s.live(engine=engine)
                rows = [quiet(live.update, **r) for r in df.to_dict("records")]
                for c in res.bars:
                    np.testing.assert_array_equal([r.values[c] for r in rows], res.bars[c].to_numpy(dtype=float), c)
        return res

    def test_a_stop_cut_inside_the_bar(self):
        """10 of 100 units leave at the stop, 98; the bar goes on to 80, past the other 90's level, 93.80. Before, they
        stayed open with an equity of -640 and the trade ended with a profit."""
        for side in (1.0, -1.0):
            df = frame(OPEN + [(100, 100.5, 80, 82, 100)] + AFTER, side)
            res = self.check(hand(), df, 2, side, 100 - 2 * side, STOP)
            self.assertAlmostEqual(res.costs()["total"].iat[0], 0.0)
            ex = res.excursions(df)
            self.assertAlmostEqual(ex["mae"].iat[0], res.bars["exit2_price"].iat[2], places=9)

    def test_a_gap_past_the_stop_only(self):
        """The bar opens at 96, past the stop and not the level: 10 units leave there, and 90 at their level."""
        for side in (1.0, -1.0):
            df = frame(THIN + [(100 - 4, 97, 80, 82, 1e6)] + AFTER, side)
            res = self.check(hand(), df, 2, side, 100 - 4 * side, STOP)
            res.costs(), res.excursions(df)

    def test_a_gap_past_both(self):
        """The bar opens at 90, past the stop and the level: the stop, nearer, takes what the cap allows at the open,
        and the liquidation the rest, at the same open."""
        for side in (1.0, -1.0):
            df = frame(THIN + [(90, 97, 80, 82, 1e6)] + AFTER, side)
            res = self.check(hand(), df, 2, side, 100 - 10 * side, STOP, at=100 - 10 * side)
            res.costs(), res.excursions(df)

    def test_a_deficit_is_forgiven(self):
        df = frame(THIN + [(60, 61, 59, 60, 1e6)] + AFTER)
        for engine in ENGINES:
            b = quiet(hand(deficit="forgive").backtest, df, engine=engine).bars
            self.assertEqual(b["cash"].iat[2], 0.0)
            self.assertAlmostEqual(b["forgiven"].iat[2], 3000 + 0.01 * 90 * 60, places=8)

    def test_a_target_cut_before_the_drop(self):
        """The high comes first (3 above the open, against 20 below): 10 units leave at the target, 102, then the bar
        falls through the other 90's level."""
        for side in (1.0, -1.0):
            df = frame(OPEN + [(100, 103, 80, 82, 100)] + AFTER, side)
            res = self.check(hand(stop=None, target=0.02), df, 2, side, 100 + 2 * side, TARGET)
            res.costs()
            ex = res.excursions(df)
            self.assertAlmostEqual(ex["mfe"].iat[0], 100 + 3 * side, places=9)

    def test_a_target_cut_after_the_low(self):
        """The rest of the bar, from the target on, never comes near the level: the units left go on, as before."""
        df = frame(OPEN + [(100, 110, 99, 108, 100), (107, 108, 106, 107, 1e6)])
        for engine in ENGINES:
            b = quiet(hand(stop=None, target=0.02).backtest, df, engine=engine).bars
            self.assertEqual((b["exit_reason"].iat[2], b["exit2_reason"].iat[2], b["position"].iat[2]),
                             (TARGET, 0.0, 90.0))
            self.assertEqual((b["exit_reason"].iat[3], b["position"].iat[3]), (REST, 80.0))

    def test_a_stop_cut_short_of_the_level(self):
        """The low, 94, is past the stop and above the level of the 90 left, 93.80: they are carried, as before."""
        df = frame(OPEN + [(100, 100.5, 94, 95, 100), (95, 96, 94.5, 95, 1e6)])
        for engine in ENGINES:
            b = quiet(hand().backtest, df, engine=engine).bars
            self.assertEqual((b["exit_reason"].iat[2], b["exit2_reason"].iat[2], b["position"].iat[2]),
                             (STOP, 0.0, 90.0))

    def test_a_stop_that_fills_nothing(self):
        """No volume on the bar: the stop is due and fills nothing, and the liquidation, never capped, closes all."""
        for side in (1.0, -1.0):
            df = frame(OPEN + [(100, 100.5, 80, 82, 0)] + AFTER, side)
            self.check(hand(), df, 2, side, math.nan, STOP, filled=0.0)

    def test_a_breakeven_stop(self):
        """The stop a breakeven moved to the entry, cut the same way."""
        rows = [(100, 100, 100, 100, 1e6), (100, 103, 99.5, 102, 1e6), (102, 102.5, 80, 82, 100)] + AFTER
        self.check(hand(stop=None, breakeven=Breakeven(from_entry(0.01))), frame(rows), 2, 1.0, 100.0, STOP)

    def test_on_the_fill_bar(self):
        """``exits_on_fill_bar=True``: the entry's own bar, whose stop is cut and whose low is past the level."""
        for side in (1.0, -1.0):
            df = frame([(100, 100, 100, 100, 1e6), (100, 100.5, 80, 82, 100)] + AFTER, side)
            for engine in ENGINES:
                res = quiet(hand(fill_bar=True).backtest, df, engine=engine)
                b = res.bars.iloc[1]  # the entry, at the open, has used the bar's own budget: the stop fills nothing
                self.assertEqual((b["entry_qty"], b["exit_reason"], b["exit_qty"]), (side * 100.0, STOP, 0.0))
                self.assertEqual((b["exit2_reason"], b["exit2_qty"], b["position"]), (LIQ, -side * 100.0, 0.0))
                self.assertAlmostEqual(b["exit2_price"], level(side, 100.0, 100.0, CAPITAL), places=9)
            df = df.assign(volume=[1e6, 1050.0, 1e6, 1e6])  # room for 5 units after the entry's 100
            for engine in ENGINES:
                b = quiet(hand(fill_bar=True).backtest, df, engine=engine).bars.iloc[1]
                self.assertAlmostEqual(b["exit_qty"], -side * 5.0, places=9)
                self.assertAlmostEqual(b["exit2_price"], level(side, 95.0, 100.0, CAPITAL - 10.0), places=9)
                self.assertEqual(b["position"], 0.0)

    def test_the_bars_funding(self):
        """0022 D10: the units still held after the open's fills pay the bar's funding; none do when what the cap left
        is liquidated at that open."""
        financing = dict(funding_pct=1.0, funding_every="1D", bar="1D")
        for o, held in ((96.0, 90.0), (90.0, 0.0)):
            df = frame(THIN + [(o, 97, 80, 82, 1e6)] + AFTER)
            for engine in ENGINES:
                b = quiet(hand(**financing).backtest, df, engine=engine).bars
                self.assertEqual(b["position"].iat[2], 0.0)
                self.assertAlmostEqual(b["funding"].iat[2] - b["funding"].iat[1], 0.01 * held * 82, places=9)

    def test_costs_after_a_cut_bracket(self):
        """``res.costs()`` rebuilds the liquidation's price, impact included, on both the plain and percent paths."""
        for costs in (Costs(commission_pct=0.05, slippage=0.02), Costs(slippage_pct=0.05)):
            s = hand(costs=costs)
            s = strategy(s.fn, size=units(100), capital=CAPITAL, costs=costs, margin=s.margin,
                         capacity=Capacity(max_participation=0.1, impact=0.01))
            for rows in (OPEN + [(100, 100.5, 80, 82, 100)], THIN + [(96, 97, 80, 82, 1e6)],
                         THIN + [(90, 97, 80, 82, 1e6)]):
                for side in (1.0, -1.0):
                    df = frame(rows + AFTER, side)
                    for engine in ENGINES:
                        res = quiet(s.backtest, df, engine=engine)
                        self.assertEqual(res.bars["exit2_reason"].iat[2], LIQ)
                        self.assertGreater(res.costs()["impact"].iat[0], 0.0)
                        self.assertEqual(len(res.excursions(df)), 1)

    def test_an_exit_at_the_opens_price_later_in_the_bar(self):
        """A buy stop fills at 101.5 inside the bar and its stop, 100, on the way down. Where the bar happened to open
        doesn't matter: the rest is liquidated against the bar's own volume, not the open's."""
        def late(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio) -> Orders:
            return Orders(entry=e, entry_type=weir.stop(close * 0.0 + 101.5), stop=close * 0.0 + 100.0,
                          exits_on_fill_bar=True)
        s = strategy(late, size=units(100), capital=370.0, costs=Costs(commission_pct=0.1),
                     margin=Margin(0.02, 0.005, liquidation_fee_pct=1.0), capacity=Capacity(0.1, impact=0.05))
        for engine in ENGINES:
            got = []
            for o in (99.99, 100.0, 100.01):
                df = frame([(100, 100, 100, 100, 1e6), (o, 102, 95, 96, 1100)] + AFTER)
                b = quiet(s.backtest, df, engine=engine).bars.iloc[1]
                self.assertEqual((b["exit_reason"], b["exit2_reason"], b["position"]), (STOP, LIQ, 0.0))
                got.append((b["exit2_price"], b["impact"]))
            self.assertEqual(got[0], got[1])
            self.assertEqual(got[0], got[2])
            self.assertLess(got[1][0], 98.0)

    def test_the_path_before_the_cut_exit(self):
        """The target's costs lift the level above the open, so the bar passed its price on the way up, before the
        exit. The trade was held to the high all the same."""
        def aim(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio) -> Orders:
            return Orders(entry=e, target=from_entry(0.005))
        s = strategy(aim, size=units(100), capital=350.0, costs=Costs(commission_pct=0.1),
                     margin=Margin(0.03, 0.005, liquidation_fee_pct=0.5), capacity=Capacity(0.25, impact=0.09))
        df = frame([(100, 100, 100, 100, 1e9), (100, 100.1, 99.9, 99.8, 1e9), (99.8, 103, 90, 91, 320)] + AFTER)
        for engine in ENGINES:
            res = quiet(s.backtest, df, engine=engine)
            self.assertEqual((res.bars["exit_reason"].iat[2], res.bars["exit2_reason"].iat[2]), (TARGET, LIQ))
            self.assertGreater(res.bars["liq_price"].iat[1], 0.0)
            self.assertAlmostEqual(res.excursions(df)["mfe"].iat[0], 103.0, places=9)
            self.assertGreater(res.costs()["impact"].iat[0], 0.0)

    def dear(self, target=None, stop=None):
        """1,000 of capital and 50 an order: an exit cut to 1 unit moves the level of the 99 left by about 0.4."""
        level = {k: from_entry(v) for k, v in (("stop", stop), ("target", target)) if v is not None}

        def capped(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio) -> Orders:
            return Orders(entry=e, **level)
        return strategy(capped, size=units(100), capital=CAPITAL, costs=Costs(commission_per_order=50.0),
                        margin=Margin(0.09, M, liquidation_fee_pct=100 * FEE), capacity=Capacity(0.1))

    def test_costs_that_lift_the_level_past_the_stop(self):
        """The stop is just nearer than the level. Its commission puts the rest past its own level at once, so it is
        liquidated at the stop's price: ``costs()`` and ``excursions()`` find that price."""
        for side in (1.0, -1.0):
            first = level(side, 100.0, 100.0, CAPITAL - 50.0)
            stop = first + side * 0.1
            df = frame(OPEN + [(100, 100.5, 80, 82, 10)] + AFTER, side)
            s = self.dear(stop=side * (stop - 100.0) / 100.0)
            for engine in ENGINES:
                res = quiet(s.backtest, df, engine=engine)
                b = res.bars.iloc[2]
                self.assertEqual((b["exit_reason"], b["exit2_reason"]), (STOP, LIQ))
                self.assertAlmostEqual(b["exit_price"], stop, places=9)
                self.assertAlmostEqual(b["exit2_price"], stop, places=9)
                self.assertAlmostEqual(res.costs()["commission"].iat[0], 150.0, places=9)
                self.assertAlmostEqual(res.excursions(df)["mae"].iat[0], stop, places=9)

    def test_a_low_between_the_old_level_and_the_new(self):
        """The low comes first, just above the level; the target's commission then lifts the level above that low. Only
        what the bar does after the target counts: a close above the new level keeps the rest, one below liquidates."""
        for side in (1.0, -1.0):
            old = level(side, 100.0, 100.0, CAPITAL - 50.0)
            new = level(side, 99.0, 100.0, CAPITAL - 50.0 + 2.0 - 50.0)
            old, new = (old, new) if side > 0 else (200 - old, 200 - new)  # `frame` mirrors a short's bars
            self.assertGreater(new, old + 0.2)
            low = old + 0.1
            for close, held in ((new + 0.05, 99.0), (new - 0.05, 0.0)):
                df = frame(OPEN + [(100, 107, low, close, 10)] + AFTER, side)
                for engine in ENGINES:
                    res = quiet(self.dear(target=0.02).backtest, df, engine=engine)
                    b = res.bars.iloc[2]
                    self.assertEqual((b["exit_reason"], b["position"]), (TARGET, side * held))
                    self.assertEqual(b["exit2_reason"], 0.0 if held else LIQ)
                    if not held:
                        self.assertAlmostEqual(b["exit2_price"], new if side > 0 else 200 - new, places=9)
                        self.assertEqual(len(res.excursions(df)), 1)
                        res.costs()

    def test_sleeves(self):
        """Each instrument has its own account: the one that falls is liquidated, the other isn't."""
        fall = frame(OPEN + [(100, 100.5, 80, 82, 100)] + AFTER)
        calm = frame(OPEN + [(100, 100.5, 99, 100, 100)] + AFTER)
        long = pd.concat({"A": fall, "B": calm}, names=["instrument", "time"]).swaplevel().sort_index()
        for engine in ENGINES:
            res = quiet(hand(sleeves=2).backtest, long, engine=engine)
            self.assertEqual(res["A"].bars["exit2_reason"].iat[2], LIQ)
            self.assertEqual(res["B"].bars["position"].iat[2], 100.0)
            alone = quiet(hand().backtest, fall, engine=engine)
            for c in ("position", "cash", "equity", "exit2_price"):
                np.testing.assert_array_equal(res["A"].bars[c], alone.bars[c])


def random_case(seed):
    rng = np.random.default_rng(seed)
    n, vol = 200, float(rng.choice([0.02, 0.04]))
    close = 100 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, vol / 2, n) * (rng.random(n) < 0.4))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol, n)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol, n)))
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                       "volume": rng.lognormal(5.0, 2.5, n) * (rng.random(n) > 0.05),
                       "e": np.where(rng.random(n) < 0.4, rng.choice([-1.0, 1.0], n), 0.0)},
                      index=pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"))
    trailing, fill_bar, dist = bool(rng.random() < 0.3), bool(rng.random() < 0.4), float(rng.choice([0.01, 0.02]))
    aims = bool(rng.random() < 0.5)

    def capped(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio) -> Orders:
        return Orders(entry=e, stop=trail(from_entry(dist)) if trailing else from_entry(-dist),
                      exits_on_fill_bar=fill_bar, **({"target": from_entry(2 * dist)} if aims else {}))
    s = strategy(capped, size=percent_of_equity(450), capital=10_000.0, costs=Costs(commission_pct=0.02, slippage=0.01),
                 margin=Margin(initial=0.2, maintenance=0.17, liquidation_fee_pct=0.5),
                 capacity=Capacity(max_participation=0.1, impact=0.02))
    return s, df


class Corpus(unittest.TestCase):
    N = int(os.environ.get("WEIR_CAPPED_EXIT_N", "40"))

    def test_no_rest_outlives_its_level(self):
        found = 0
        for seed in range(self.N):
            s, df = random_case(seed)
            res = quiet(s.backtest, df, engine=ENGINES[-1])
            b = res.bars
            for engine in ENGINES[:-1]:
                other = quiet(s.backtest, df, engine=engine).bars
                for c in b:
                    np.testing.assert_array_equal(b[c], other[c], f"seed {seed}: {c}")
            cut = b["exit_reason"].isin((STOP, TARGET)) & (b["exit2_reason"] == LIQ)
            found += int(cut.sum())
            # the way to the adverse extreme is always left after a stop, so no position a cut one leaves may have its
            # level (which no charge moves here) inside the bar
            left = (b["exit_reason"] == STOP) & (b["exit_qty"] != 0.0) & (b["position"] != 0.0) & b["entry_qty"].isna()
            long = b["position"] > 0.0
            through = np.where(long, df["low"] <= b["liq_price"], df["high"] >= b["liq_price"])
            self.assertFalse((left & through).any(), f"seed {seed}")
            closed = CAPITAL * 10 + res.trades["pnl"].sum()
            if b["position"].iat[-1] == 0.0:
                self.assertAlmostEqual(closed, b["equity"].iat[-1], places=6)
        self.assertGreater(found, 20)

    def test_live_and_snapshots(self):
        for seed in range(6):
            s, df = random_case(seed)
            b = quiet(s.backtest, df).bars
            live, rows = s.live(engine=ENGINES[0]), df.to_dict("records")
            for t, r in enumerate(rows):
                if t == 100:
                    path = os.path.join(self.dir, f"{seed}.state")
                    live.save_state(path)
                    live = load_state(s, path, engine=ENGINES[-1])
                v = quiet(live.update, **r).values
                for c in b:
                    np.testing.assert_equal(v[c], float(b[c].iat[t]), f"seed {seed} bar {t}: {c}")

    def setUp(self):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name


if __name__ == "__main__":
    unittest.main()
