"""Design 0036's validation (§9, phases 1 to 3): the bull flag with the video's buy-stop
(case-studies/order-layer-v2/buy_stop.py), on synthetic candles.

No download is needed. The bull-flag study is read, never changed. The tests check that the flag read one
candle earlier is exactly the study's pattern without its breakout candle (every variant), that the buy-stop
fills on the breakout candle at the price the study computes for the video's order, that the comparison pairs
the two runs' trades and reproduces the study's gap trade by trade, that an untriggered buy-stop expires after
one candle, that fill-bar brackets stop a breakout candle that reverses through the flag's low on that
candle, that sizing by risk in whole shares takes the same trades with the shares the design gives, and that
the two engines agree.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "order-layer-v2"))
sys.path.insert(0, HERE)

import test_bull_flag as TB  # noqa: E402  (loads the bull-flag study as `bull_flag_study`)
import buy_stop as BS  # noqa: E402
from weir import Bool, Price, Volume, fillna, lag, signal  # noqa: E402

st, P = TB.st, TB.P


def ready_vs_setup(variant):
    need_ema, no_doji, _ = st.VARIANTS[variant]

    @signal
    def scan(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> {
            "ready": Bool, "setup": Bool, "breakout": Bool, "low_ready": Price, "low_setup": Price}:
        r = BS.flag_ready(open, high, low, close, volume, need_ema=need_ema, no_doji=no_doji)
        b = P.bull_flag(open, high, low, close, volume, need_ema=need_ema, no_doji=no_doji)
        return {"ready": fillna(r["ready"], False), "setup": fillna(b["setup"], False),
                "breakout": fillna(high > lag(high, 1), False), "low_ready": r["flag_low"],
                "low_setup": b["flag_low"]}

    return scan


def noisy_candles(seed, n=600):
    """A random walk of candles with poles and pullbacks now and then, so flags of every length form."""
    rng = np.random.default_rng(seed)
    drift = np.where(rng.random(n) < 0.2, 0.012, np.where(rng.random(n) < 0.35, -0.006, 0.0))
    c = 10.0 * np.exp(np.cumsum(drift + rng.normal(0, 0.004, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * (1 + rng.random(n) * 0.004)
    lo = np.minimum(o, c) * (1 - rng.random(n) * 0.004)
    v = rng.integers(100, 1000, n).astype(float) * np.where(drift > 0, 3.0, 1.0)
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v})


class FlagOneCandleEarlier(unittest.TestCase):
    def test_ready_is_the_studys_setup_without_its_breakout(self):
        """For every variant: a setup at t is exactly a flag ready at t - 1 and a breakout at t, with the same
        flag low; and the flag is ready often without a breakout (the buy-stop then expires)."""
        frames = [noisy_candles(s) for s in range(6)] + [TB.candles(TB.QUIET + TB.POLE + TB.FLAG + TB.BREAK)]
        total = 0
        for variant in st.VARIANTS:
            scan = ready_vs_setup(variant)
            for df in frames:
                out = scan.backtest(df)
                ready, setup, brk = (out[k].astype(bool).to_numpy() for k in ("ready", "setup", "breakout"))
                want = np.r_[False, ready[:-1]] & brk
                with self.subTest(variant=variant):
                    self.assertTrue(np.array_equal(setup, want))
                    at = np.flatnonzero(setup)
                    self.assertTrue(np.array_equal(out["low_setup"].to_numpy()[at], out["low_ready"].to_numpy()[at - 1]))
                total += int(setup.sum())
        self.assertGreaterEqual(total, 20)


class BuyStop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bars = TB.history(gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10),
                                       ("BBB", 12): dict(gap=0.25, vol=30000.0, flag_at=30),
                                       ("AAA", 13): dict(gap=0.6, vol=30000.0, flag_at=20)})
        cls.long, _ = st.eligible_panel(st.stock_days(cls.bars, 5, st.Sessions(cls.bars)))

    def test_it_fills_on_the_breakout_candle_at_the_videos_price(self):
        study = st.trade_table(st.backtest(self.long, "pattern", "none"), self.long)
        mine = st.trade_table(BS.backtest(self.long, "pattern", "none"), self.long)
        self.assertEqual(len(mine), 3)
        for _, t in mine.iterrows():
            bars = self.long.xs(t["instrument"], level="instrument")
            i = bars.index.get_loc(t["entry_time"])
            self.assertEqual(t["entry_price"], max(bars["open"].iloc[i], bars["high"].iloc[i - 1]))
            self.assertGreater(bars["high"].iloc[i], bars["high"].iloc[i - 1])   # the candle broke out
        cmp = BS.compare(study, mine, self.long)
        self.assertEqual((len(cmp["pairs"]), cmp["same_fill"]), (3, 3))
        self.assertTrue(np.allclose(cmp["pairs"]["gap_run_R"], cmp["pairs"]["gap_study_R"], rtol=0, atol=1e-12))
        # the study's own measure, over its trades (here all of them are paired)
        self.assertAlmostEqual(st.buy_stop_gap(study, self.long)["median_R"], cmp["median_run_R"], places=12)
        self.assertEqual((len(cmp["only_next_open"]), len(cmp["only_buy_stop"])), (0, 0))

    def test_an_untriggered_buy_stop_expires_after_one_candle(self):
        """A flag whose next candle doesn't trade above the last flag candle's high: the order lapses at that
        close, and the next close decides again (with one more flag candle) at the new candle's high."""
        long = self.long.copy()
        name = "AAA 2026-03-18"
        res = BS.backtest(long, "pattern", "none")
        bars = res.bars.xs(name, level="instrument")
        i = int(np.flatnonzero(bars["entry_price"].notna())[0])
        # hold the breakout candle under the stop: it becomes a third flag candle
        rows = np.flatnonzero(long.index.get_level_values("instrument") == name)
        r = rows[i]
        prev_high = long["high"].iloc[rows[i - 1]]
        for col, v in (("open", prev_high * 0.995), ("high", prev_high * 0.999), ("low", prev_high * 0.99),
                       ("close", prev_high * 0.993), ("volume", 1.0)):
            long.iloc[r, long.columns.get_loc(col)] = v
        b = BS.backtest(long, "pattern", "none").bars.xs(name, level="instrument")
        self.assertTrue(np.isnan(b["entry_price"].iat[i]))
        self.assertEqual(b["entry_stop"].iat[i - 1], prev_high)                 # placed at the decision close
        self.assertEqual(b["entry_bars_left"].iat[i - 1], 1.0)
        # the first order lapsed; the flag, now three candles long, places a new one at the new candle's high
        self.assertEqual(b["entry_stop"].iat[i], long["high"].iloc[r])
        self.assertEqual(b["entry_bars_left"].iat[i], 1.0)
        self.assertTrue(np.isnan(b["entry_stop"].iat[i + 1]))                   # it filled, or lapsed in turn

    def test_a_breakout_candle_that_reverses_through_the_flags_low(self):
        """Phase 2 (§9): a breakout candle whose high comes first, then falls through the flag's low. Its stop acts
        from the next candle without fill-bar brackets, so the trade survives it; with them (TradingView's rule)
        the trade is stopped at the flag's low on the breakout candle itself, and only that trade changes."""
        long = self.long.copy()
        name = "AAA 2026-03-18"
        before = BS.backtest(long, "pattern", "none").bars.xs(name, level="instrument")
        i = int(np.flatnonzero(before["entry_price"].notna())[0])
        rows = np.flatnonzero(long.index.get_level_values("instrument") == name)
        prev_high, flag_low = long["high"].iloc[rows[i - 1]], before["stop"].iat[i]
        o = prev_high * 0.999
        for col, v in (("open", o), ("high", prev_high * 1.001), ("low", flag_low * 0.99), ("close", flag_low * 0.995)):
            long.iloc[rows[i], long.columns.get_loc(col)] = v
        off = st.trade_table(BS.backtest(long, "pattern", "none"), long)
        on = st.trade_table(BS.backtest(long, "pattern", "none", fill_bar=True), long)
        fb = BS.fill_bar_changes(off, on)
        self.assertEqual(len(fb["changed"]), 1)
        t = fb["changed"].iloc[0]
        self.assertEqual((t["instrument"], bool(t["on_fill_bar"]), t["reason_fb"]), (name, True, "stop"))
        self.assertEqual(t["exit_price_fb"], flag_low)
        self.assertNotEqual(t["exit_time"], t["entry_time"])  # without them it outlived its breakout candle
        self.assertEqual(fb["same"], len(off) - 1)

    def test_sized_by_risk_in_whole_shares(self):
        """Phase 3: $100 at risk, fixed at the decision from the buy-stop's level and the flag's low, toward zero to
        whole shares; the same trades at the same prices as the fixed sleeve."""
        sleeve = st.trade_table(BS.backtest(self.long, "pattern", "none"), self.long)
        res = BS.backtest(self.long, "pattern", "none", by_risk=True)
        mine = st.trade_table(res, self.long)
        rs = BS.risk_sizing(sleeve, res, mine)
        self.assertEqual((len(mine), rs["same"], rs["zero"]), (len(sleeve), len(sleeve), 0))
        for _, t in mine.iterrows():
            bars = self.long.xs(t["instrument"], level="instrument")
            level = bars["high"].iloc[bars.index.get_loc(t["entry_time"]) - 1]  # the buy-stop's
            self.assertEqual(t["qty"], np.floor(BS.RISK / (level - t["stop"]) + 1e-9))
        for engine in ("python", "rust"):
            other = BS.backtest(self.long, "pattern", "none", engine=engine, by_risk=True)
            self.assertTrue(st.same_bits(res, other), engine)

    def test_python_and_rust_agree(self):
        for variant in st.VARIANTS:
            for fill_bar in (False, True):
                a = BS.backtest(self.long, variant, "0.2%", engine="python", fill_bar=fill_bar)
                b = BS.backtest(self.long, variant, "0.2%", engine="rust", fill_bar=fill_bar)
                self.assertTrue(st.same_bits(a, b), (variant, fill_bar))

    def test_it_reads_the_bull_flag_study_in_place(self):
        """The study is loaded from case-studies/bull-flag/, not copied: its rules are the pre-registered ones."""
        here = os.path.realpath(os.path.join(HERE, "..", "case-studies", "bull-flag", "study.py"))
        self.assertEqual(os.path.realpath(BS.FS.__file__), here)
        self.assertIs(BS.FS, st)


if __name__ == "__main__":
    unittest.main()
