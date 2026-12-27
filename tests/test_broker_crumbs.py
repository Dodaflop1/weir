"""Results corrected in place before 1.0 (design 0042's exceptions), on both engines: float noise that became an order
of a portfolio's lots or a fill of its own with ``capacity=``, a stop-limit whose limit a split put on the wrong side
of its stop, and the account rules a reversal skipped on a roll's incomplete row."""

import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, Weights, contracts, engine_py,  # noqa: E402
                  from_entry, portfolio, stop_limit, strategy, units, where)
from weir.account_rules import AccountRules  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = float("nan")


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def days(n):
    return pd.date_range("2024-01-01", periods=n, tz="UTC")


class Lots(unittest.TestCase):
    """A rebalance to lots already held sends nothing."""

    @staticmethod
    def book(lot=0.1, **kw):
        def pf(open: Price, close: Price, w: Ratio) -> Weights:
            return Weights(w, lot=lot)
        kw = {"capital": 1000.0, "cash_buffer": 0, "costs": Costs(commission_per_order=1.0), **kw}
        return portfolio(pf, **kw)

    def test_a_target_already_held(self):
        """5.3 bought and 5.2 sold leave 0.1 less an ulp or so: the same target sent 3.6e-16 units, and paid 1.0."""
        df = pd.DataFrame({"open": 100.0, "close": 100.0, "w": [0.54] + [0.02] * 5}, index=days(6))
        for engine in ENGINES:
            res = self.book().backtest(df, engine=engine)
            np.testing.assert_allclose(res.fills["qty"], [5.3, -5.2])
            self.assertEqual(res.equity.iloc[-1], 998.0)
            live = self.book().live(universe=["pf"], engine=engine)
            sent = [live.update(t, {"pf": r.to_dict()}).intents for t, r in df.iterrows()]
            self.assertEqual([bool(s) for s in sent], [True, True, False, False, False, False])

    def test_the_noise_leaves_with_the_position(self):
        df = pd.DataFrame({"open": 100.0, "close": 100.0, "w": [0.54, 0.02, 0.02, 0.0, 0.0]}, index=days(5))
        for engine in ENGINES:
            res = self.book().backtest(df, engine=engine)
            self.assertEqual(len(res.fills), 3)
            self.assertEqual(res.bars["units"].iloc[-1], 0.0)
            self.assertEqual((len(res.trades), len(res.open_trades)), (1, 0))

    def test_one_lot_still_trades(self):
        """At every lot and size of position, a target one lot away is an order of one lot."""
        for lot in (1e-8, 0.001, 0.1, 1.0, 100.0):
            for lots in (1, 7, 10_000, 2 ** 31):
                base = lots * lot
                w = [base / (2 * base + 4 * lot), (base + lot) / (2 * base + 4 * lot)]
                capital = (2 * base + 4 * lot) * 100.0
                df = pd.DataFrame({"open": 100.0, "close": 100.0, "w": [w[0], w[0], w[1], w[1]]}, index=days(4))
                df["w"] = df["w"] * (1 + 1e-12)
                for engine in ENGINES:
                    fills = self.book(lot, capital=capital, costs=Costs()).backtest(df, engine=engine).fills
                    with self.subTest(lot=lot, lots=lots, engine=engine):
                        np.testing.assert_allclose(fills["qty"], [base, lot], rtol=1e-6)

    def test_random_books(self):
        """Every rebalance fill is a lot or more, and units held stay on their lots."""
        for seed in range(20):
            rng = np.random.default_rng(seed)
            n, names = 80, list("ABCD")
            lot = float(rng.choice([0.001, 0.01, 0.1]))
            rows = []
            px = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (n, 4)), axis=0))
            w = np.repeat(rng.dirichlet(np.ones(4), n // 5) * (rng.random((n // 5, 4)) < 0.7), 5, axis=0)
            for j, name in enumerate(names):
                rows.append(pd.DataFrame({"open": px[:, j], "close": px[:, j], "w": w[:, j], "instrument": name},
                                         index=days(n)))
            df = pd.concat(rows).set_index("instrument", append=True).sort_index()
            # prices held for 5 days at a time, so that targets repeat exactly
            book = self.book(lot, capital=10_000.0, cost_basis=["solve", "pre_trade"][seed % 2])
            res = [quiet(book.backtest, df, engine=e) for e in ENGINES]
            for r in res:
                self.assertGreaterEqual(r.fills["qty"].abs().min(), lot * 0.999)
                on = r.bars["units"].to_numpy() / lot
                self.assertLess(np.abs(on - np.round(on)).max(), 1e-6)
            pd.testing.assert_frame_equal(res[0].bars, res[-1].bars)


def capped(size, cap, policy="ignore", **kw):
    def s(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio, x: Ratio) -> Orders:
        return Orders(entry=e, exit=x == 1.0, when_in_position=policy, **({"stop": from_entry(-0.02)} if "margin" in kw else {}))
    return strategy(s, size=units(size), capital=10_000.0, capacity=Capacity(cap),
                    costs=Costs(commission_per_order=1.0), **kw)


class Caps(unittest.TestCase):
    """Capped exits that add up to the position end it, and a fill that takes the whole cap leaves no room."""

    @staticmethod
    def frame(volume, n=16):
        df = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close")}, index=days(n))
        df = df.assign(volume=float(volume), e=0.0, x=0.0)
        df.iloc[0, 4:6] = 1e300, 1.0
        df.iloc[2, 6] = 1.0
        return df

    def test_three_fills_of_a_third(self):
        for engine in ENGINES:
            res = capped(0.9, 0.3).backtest(self.frame(1.0), engine=engine)
            self.assertEqual((res.trades["exit_fills"].iat[0], res.trades["exit_bar"].iat[0]), (3, 5))
            self.assertAlmostEqual(res.trades["pnl"].iat[0], -4.0)
            self.assertEqual(res.bars["position"].iat[5], 0.0)
            self.assertEqual(res.capacity["over_cap"], 0)

    def test_round_sizes(self):
        """The number of fills is the caps the position holds, at sizes from 1e-9 to 1e9."""
        for scale in (1e-9, 1.0, 1e9):
            for cap in (0.05, 0.1, 0.3):
                for k in range(2, 9):
                    for v in (1, 7, 13, 333, 4321):
                        size = round(cap * v * k, 6) * scale
                        for engine in ENGINES[-1:]:
                            res = capped(size, cap).backtest(self.frame(v * scale), engine=engine)
                            self.assertEqual(res.trades["exit_fills"].iat[0], k, (scale, cap, k, v))

    def test_a_real_remainder_is_carried(self):
        """A billionth of the position past the caps, at any size, is still a fill of its own."""
        for scale in (1e-9, 1.0, 1e9):
            for engine in ENGINES:
                res = capped(0.6 * scale * (1 + 1e-9), 0.3).backtest(self.frame(scale), engine=engine)
                self.assertEqual(res.trades["exit_fills"].iat[0], 3)
                self.assertAlmostEqual(res.bars["exit_qty"].iat[5] / scale, -0.6e-9, delta=1e-12)

    def reversal(self, size, cap, volume=100.0):
        """Bought with room to spare, reversed on a bar whose cap is ``cap * volume``, then short again; the price falls."""
        px = [100.0] * 6 + [50.0] * 2
        df = pd.DataFrame({k: px for k in ("open", "high", "low", "close")}, index=days(8))
        df = df.assign(volume=[1e300, 1e300, volume] + [1e300] * 5, e=[1.0, 0, -1.0, 0, -1.0, 0, 0, 0], x=0.0)
        s = capped(size, cap, "reverse")
        return s, df

    def test_a_reversal_whose_close_takes_the_whole_cap(self):
        """0.07 * 100 is 7.000000000000001, so closing 7 left room for 8.9e-16 units: a short of that size opened for
        $1, and the real short, two bars later, was ignored. 0.08 * 100 is 8."""
        for size, cap, equity in ((7, 0.07, 10_347.0), (8, 0.08, 10_397.0)):
            s, df = self.reversal(size, cap)
            for engine in ENGINES:
                with self.subTest(size=size, engine=engine):
                    res = s.backtest(df, engine=engine)
                    self.assertEqual(list(res.bars["position"]), [0.0, size, size, 0.0, 0.0, -size, -size, -size])
                    self.assertEqual(res.equity.iloc[-1], equity)
                    live = s.live(engine=engine)
                    steps = [live.update(**{k: r[k] for k in df}) for r in df.to_dict("records")]
                    self.assertEqual([x.values["equity"] for x in steps], list(res.equity))
                    self.assertEqual([f["kind"] for f in steps[3].expected_fills if f["qty"]], ["reverse"])

    def test_reversals_at_every_exact_cap(self):
        """The new position is the cap's exact room, or none. A real room of a billionth of the close is still used."""
        for scale in (1e-9, 1.0, 1e9):
            for pct in (1, 3, 7, 14, 29, 55, 57, 58):
                for volume in (100, 300, 700, 1100, 2300):
                    held = pct * volume / 100
                    s, df = self.reversal(held * scale, pct / 100, volume * scale)
                    pos = s.backtest(df, engine=ENGINES[-1]).bars["position"].to_numpy()
                    self.assertEqual((pos[3], pos[5]), (0.0, -held * scale), (scale, pct, volume))
            s, df = self.reversal(7 * scale, 0.07, 100 * scale * (1 + 1e-9))
            for engine in ENGINES:
                pos = s.backtest(df, engine=engine).bars["position"].iat[3]
                self.assertAlmostEqual(pos / (7e-9 * scale), -1.0, delta=1e-5)

    def test_with_margin_and_sleeves(self):
        df = pd.concat({n: self.frame(1.0) for n in "AB"}, names=["instrument", "t"]).swaplevel().sort_index()
        for engine in ENGINES:
            s = capped(0.9, 0.3, margin=Margin(0.5, 0.25, liquidation_fee_pct=0.0), sleeves=2)
            res = quiet(s.backtest, df, engine=engine)
            self.assertEqual(list(res.trades["exit_fills"]), [3, 3])


class Splits(unittest.TestCase):
    def test_a_stop_limit_at_its_stop(self):
        """10.01 and 10.01 (10 and 10.01's mirror for a sell) across a 2-for-1 split: 5.005 rounds one way for both."""
        P = Price(tick=0.01)
        for side, stop, level in ((1.0, 10.01, 5.01), (-1.0, 9.99, 4.99)):
            def s(open: P, high: P, low: P, close: P, e: Ratio) -> Orders:
                at = close * 0.0 + stop
                return Orders(entry=e, entry_type=stop_limit(at, at))
            s = strategy(s, size=units(100), capital=100_000.0, splits=True)
            for o in (level - side * 0.01, level):  # the stop is reached inside the bar, or at the open
                df = pd.DataFrame([(10, 10, 10, 10, side, 1), (o, max(o, level), min(o, level), level, 0, 2),
                                   (5, 5, 5, 5, 0, 1)], columns=["open", "high", "low", "close", "e", "_split"],
                                  index=days(3), dtype=float)
                for engine in ENGINES:
                    b = s.backtest(df, engine=engine).bars
                    self.assertAlmostEqual(b["entry_price"].iat[1], level, places=9)

    def test_the_limit_never_crosses(self):
        P = Price(tick=0.01)
        for side in (1.0, -1.0):
            def s(open: P, high: P, low: P, close: P, e: Ratio, gap: Price) -> Orders:
                return Orders(entry=e, entry_type=stop_limit(close + side * 1.01, close + side * (1.01 + gap)))
            s = strategy(s, size=units(1), capital=100_000.0, splits=True)
            for gap in (0.0, 0.01, 0.02, 0.03):
                for q in (2.0, 3.0, 1.5, 7.0):
                    px = round(100 / q, 2)
                    df = pd.DataFrame([(100, 100, 100, 100, side, 1, gap), (px, px, px, px, 0, q, gap)],
                                      columns=["open", "high", "low", "close", "e", "_split", "gap"], index=days(2),
                                      dtype=float)
                    for engine in ENGINES:
                        b = s.backtest(df, engine=engine).bars.iloc[1]
                        self.assertGreaterEqual(side * (b["entry_limit"] - b["entry_stop"]), 0.0)
                        self.assertLess(abs(b["entry_limit"] - (100 + side * (1.01 + gap)) / q), 0.01)


class RollRows(unittest.TestCase):
    """A reversal on a roll's row with only an open follows the entry's own account rules."""

    def run_it(self, rules, full, engine, n=3):
        import test_futures as tf
        from test_futures_roll import FILL, flat, hand_case_rows, hand_chain, two
        P = Price(tick=0.25)
        rows = hand_case_rows()
        rows[FILL] = two(flat(21000), flat(21210) if full else (21210.0, NAN, NAN, NAN))

        def rev(open: P, high: P, low: P, close: P) -> Orders:
            return Orders(entry=where(close < 20999.0, 1.0, -1.0), when_in_position="reverse")
        s = strategy(rev, futures=tf.nq(), size=contracts(n), capital=1_000_000, bar="1h",
                     account_rules=AccountRules(calendar=tf.CME, **rules))
        return quiet(s.backtest, hand_chain(rows), engine=engine).bars, FILL

    def test_max_contracts(self):
        for engine in ENGINES:
            for full in (True, False):
                b, t = self.run_it({"max_contracts": 2}, full, engine)
                self.assertEqual((b["exit_reason"].iat[t], b["position"].iat[t]), (engine_py.REVERSE, -2.0))
                self.assertEqual(b["rule_cut"].iat[t], 1.0)

    def test_the_days_trades(self):
        for engine in ENGINES:
            left = [self.run_it({"max_trades_per_day": 3}, full, engine)[0] for full in (True, False)]
            for c in ("trades_left", "entry_blocked", "position"):
                np.testing.assert_array_equal(left[0][c], left[1][c], c)
            self.assertEqual(left[1]["trades_left"].iat[-1], 1.0)

    def test_trading_days_are_not_counted_there(self):
        """``min_days``, with neither limit: the row's day only starts on the next row with prices, so the reversal's fill
        makes no trading day, and never one of the day before. For a roll inside a session (its only fill that day) and
        for one on a session's first row (closed later the same day)."""
        import weir.futures as wf
        import test_futures as tf
        P = Price(tick=0.25)
        for roll, decided, filled, out in (
                (None, "2026-12-10 08:00", "2026-12-10 09:00", "2026-12-11 10:00"),
                (wf.Roll.before_expiry(at="session_end"), "2026-12-10 15:00", "2026-12-10 17:00", "2026-12-10 20:00")):
            def rev(open: P, high: P, low: P, close: P) -> Orders:
                return Orders(entry=where(close == 20000.0, 1.0, where(close == 21000.0, -1.0, 0.0)),
                              exit=close == 20950.0, when_in_position="reverse")
            closes = {tf.us("2026-12-09 10:00"): 20000.0, tf.us(decided): 21000.0, tf.us(out): 20950.0}
            rows = []
            for t in tf.grid("2026-12-09 08:00", "2026-12-14 15:00", 3_600_000_000):
                c = closes.get(int(t), 20900.0)
                o = 20000.0 if t < tf.us(filled) else 21000.0 if t == tf.us(filled) else 20900.0  # a profit of 20,000
                for name in ("NQZ26", "NQH27"):
                    gap = int(t) == tf.us(filled) and name == "NQH27"
                    rows.append((pd.Timestamp(int(t), unit="us", tz="UTC"), name, o, NAN if gap else 21000.0,
                                 NAN if gap else 20000.0, NAN if gap else c, 1000.0))
            chain = wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"]),
                             tf.table())
            for engine in ENGINES:
                for days, passes in ((3, False), (2, True)):
                    s = strategy(rev, futures=tf.nq(roll), size=contracts(1), capital=1_000_000, bar="1h",
                                 account_rules=AccountRules(calendar=tf.CME, target=1000, min_days=days))
                    b = quiet(s.backtest, chain, engine=engine).bars
                    at = b.index.get_loc(pd.Timestamp(tf.us(filled), unit="us", tz="UTC"))
                    self.assertEqual((b["exit_reason"].iat[at], b["position"].iat[at]), (engine_py.REVERSE, -1.0))
                    self.assertTrue(np.isnan(b["equity"].iat[at]))
                    self.assertEqual((b["eval_state"] == engine_py.S_PASSED).any(), passes, (filled, days, engine))


if __name__ == "__main__":
    unittest.main()
