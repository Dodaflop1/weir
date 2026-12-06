"""The bull-flag case study (case-studies/bull-flag) on synthetic candles.

No download is needed. The tests check each rule of the pattern as the video states it (a valid
flag is accepted; a five-candle pullback, a retrace of more than half the pole and a false
breakout above the pole are each rejected), that the stock filter is causal, that an entry fills
only after the pattern is complete, and the study's plumbing: stacking stock-days on one clock
gives the same trades as running each day alone, and the two engines agree.
"""

import datetime as dt
import importlib.util
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.join(HERE, "..", "case-studies", "bull-flag")
# the other case studies also have a study.py, so this one is loaded under its own name
_spec = importlib.util.spec_from_file_location("bull_flag_study", os.path.join(STUDY, "study.py"))
st = importlib.util.module_from_spec(_spec)
sys.modules["bull_flag_study"] = st
_spec.loader.exec_module(st)
P = st.P

from weir import Bool, Price, Ratio, Volume, signal  # noqa: E402


@signal
def flag_scan(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> {"setup": Bool,
                                                                                    "flag_low": Price, "k": Ratio}:
    b = P.bull_flag(open, high, low, close, volume)
    return {"setup": b["setup"], "flag_low": b["flag_low"], "k": b["k"]}


@signal
def flag_scan_filters(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> {"plain": Bool,
                                                                                            "ema": Bool, "doji": Bool}:
    return {"plain": P.bull_flag(open, high, low, close, volume)["setup"],
            "ema": P.bull_flag(open, high, low, close, volume, need_ema=True)["setup"],
            "doji": P.bull_flag(open, high, low, close, volume, no_doji=True)["setup"]}


QUIET = [(10.0, 10.1, 9.9, 10.0, 100.0)] * 25          # sideways candles before the move
POLE = [(10.0, 10.6, 9.95, 10.5, 500.0), (10.5, 11.1, 10.45, 11.0, 600.0), (11.0, 11.6, 10.95, 11.5, 700.0)]
FLAG = [(11.5, 11.55, 11.2, 11.3, 200.0), (11.3, 11.35, 11.0, 11.1, 150.0)]
BREAK = [(11.1, 11.5, 11.05, 11.4, 400.0)]


def candles(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"]).astype(float)


def setups(rows, scan=flag_scan) -> np.ndarray:
    out = scan.backtest(candles(rows))
    return out.fillna(0).astype(bool) if scan is flag_scan_filters else out["setup"].fillna(0).astype(bool)


class Pattern(unittest.TestCase):
    def test_valid_flag_is_accepted_on_the_breakout_candle_only(self):
        rows = QUIET + POLE + FLAG + BREAK
        s = setups(rows)
        self.assertEqual(list(np.flatnonzero(s)), [len(rows) - 1])
        out = flag_scan.backtest(candles(rows)).iloc[-1]
        self.assertEqual(out["flag_low"], 11.0)       # the stop: the pullback's low
        self.assertEqual(out["k"], 2.0)

    def test_three_and_four_candle_pullbacks_are_accepted(self):
        for extra in ([(11.1, 11.15, 10.9, 10.95, 120.0)],
                      [(11.1, 11.15, 10.9, 10.95, 120.0), (10.95, 11.0, 10.85, 10.9, 100.0)]):
            rows = QUIET + POLE + FLAG + extra + [(10.9, 11.3, 10.88, 11.2, 400.0)]
            self.assertEqual(list(np.flatnonzero(setups(rows))), [len(rows) - 1], extra)
            out = flag_scan.backtest(candles(rows)).iloc[-1]
            self.assertEqual(out["k"], 2.0 + len(extra))
            self.assertEqual(out["flag_low"], min(r[2] for r in FLAG + extra))   # the stop is set for every length

    def test_five_candle_pullback_is_rejected(self):
        five = FLAG + [(11.1, 11.15, 10.9, 10.95, 120.0), (10.95, 11.0, 10.85, 10.9, 100.0),
                       (10.9, 10.95, 10.8, 10.85, 90.0)]
        rows = QUIET + POLE + five + [(10.85, 11.3, 10.84, 11.2, 400.0)]
        self.assertFalse(setups(rows).any())

    def test_retrace_of_more_than_half_is_rejected(self):
        # the pole runs from 9.95 (its first low) to 11.6: half is 10.775
        deep = [(11.5, 11.55, 11.2, 11.3, 200.0), (11.3, 11.35, 10.7, 10.8, 150.0)]
        rows = QUIET + POLE + deep + [(10.8, 11.4, 10.78, 11.3, 400.0)]
        self.assertFalse(setups(rows).any())
        ok = [(11.5, 11.55, 11.2, 11.3, 200.0), (11.3, 11.35, 10.8, 10.85, 150.0)]   # 10.8 >= 10.775
        self.assertTrue(setups(QUIET + POLE + ok + [(10.85, 11.4, 10.82, 11.3, 400.0)]).iloc[-1])

    def test_false_breakout_above_the_pole_is_rejected(self):
        fb = [(11.5, 11.7, 11.2, 11.3, 200.0), (11.3, 11.35, 11.0, 11.1, 150.0)]     # 11.7 > the pole's 11.6
        self.assertFalse(setups(QUIET + POLE + fb + BREAK).any())

    def test_fewer_than_two_red_candles_is_rejected(self):
        one_red = [(11.3, 11.55, 11.2, 11.4, 200.0), (11.4, 11.45, 11.0, 11.1, 150.0)]  # a doji-ish green, then red
        self.assertFalse(setups(QUIET + POLE + one_red + BREAK).any())

    def test_heavy_pullback_volume_is_rejected(self):
        heavy = [(11.5, 11.55, 11.2, 11.3, 900.0), (11.3, 11.35, 11.0, 11.1, 800.0)]
        self.assertFalse(setups(QUIET + POLE + heavy + BREAK).any())

    def test_a_new_high_inside_the_flag_is_the_entry_not_a_flag_candle(self):
        # red, then a candle above the red one's high: that candle is the first new high, too early (one red)
        mixed = [(11.5, 11.55, 11.2, 11.3, 200.0), (11.3, 11.58, 11.25, 11.28, 150.0)]
        self.assertFalse(setups(QUIET + POLE + mixed + BREAK).any())

    def test_short_pole_needs_a_huge_candle(self):
        two = POLE[1:]
        self.assertFalse(setups(QUIET + two + FLAG + BREAK).any())
        huge = [(10.0, 11.6, 9.95, 11.5, 900.0)]       # body 1.5 vs an average body of 0
        self.assertTrue(setups(QUIET + huge + FLAG + BREAK).iloc[-1])

    def test_no_breakout_no_setup(self):
        rows = QUIET + POLE + FLAG + [(11.1, 11.3, 11.0, 11.2, 400.0)]     # 11.3 < the previous high 11.35
        self.assertFalse(setups(rows).any())

    def test_target_is_the_high_before_the_breakout_candle(self):
        @signal
        def tgt(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> {"setup": Bool,
                                                                                       "target": Price}:
            return {"setup": P.bull_flag(open, high, low, close, volume)["setup"],
                    "target": P.high_of_day_before(high)}

        # the breakout candle trades to 11.7, above the pole's 11.6 (the high of day so far), and closes at 11.4
        out = tgt.backtest(candles(QUIET + POLE + FLAG + [(11.1, 11.7, 11.05, 11.4, 400.0)])).iloc[-1]
        self.assertTrue(out["setup"])
        self.assertEqual(out["target"], 11.6)

    def test_funnel_ends_in_the_setup(self):
        @signal
        def fun(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> {"last": Bool, "setup": Bool}:
            return {"last": P.funnel(open, high, low, close, volume)[P.FUNNEL[-1]],
                    "setup": P.bull_flag(open, high, low, close, volume)["setup"]}

        for rows in (QUIET + POLE + FLAG + BREAK, QUIET + POLE + FLAG + BREAK + POLE + FLAG + BREAK,
                     QUIET + [(10.0, 11.6, 9.95, 11.5, 900.0)] + FLAG + BREAK):
            out = fun.backtest(candles(rows)).fillna(0).astype(bool)
            self.assertTrue(out["setup"].any())
            self.assertTrue(out["last"].equals(out["setup"]))

    def test_nine_ema_and_doji_filters(self):
        rows = QUIET + POLE + FLAG + BREAK
        f = setups(rows, flag_scan_filters)
        self.assertTrue(f["ema"].iloc[-1])            # the flag closes above the 9 EMA
        self.assertTrue(f["doji"].iloc[-1])
        star = POLE[:2] + [(11.0, 11.9, 10.98, 11.1, 700.0)]   # a long upper wick on the pole's last candle
        f = setups(QUIET + star + [(11.1, 11.15, 11.0, 11.02, 200.0), (11.02, 11.05, 10.95, 10.97, 150.0),
                                   (10.97, 11.1, 10.96, 11.08, 400.0)], flag_scan_filters)
        self.assertTrue(f["plain"].iloc[-1])
        self.assertFalse(f["doji"].any())
        # a flag after a drop from 12: the 9 EMA is still above the flag's closes
        drop = [(12.0, 12.1, 11.9, 12.0, 100.0)] * 25 + [(12.0, 12.05, 10.95, 11.0, 300.0),
                                                       (11.0, 11.05, 10.45, 10.5, 300.0),
                                                       (10.5, 10.55, 9.95, 10.0, 300.0)]
        pole = [(10.0, 10.6, 9.95, 10.5, 500.0)] + POLE[1:]
        f = setups(drop + pole + FLAG + BREAK, flag_scan_filters)
        self.assertTrue(f["plain"].iloc[-1])
        self.assertFalse(f["ema"].any())


# --- stock-days: synthetic Yahoo-like bars ---------------------------------------------------------------------
def day_bars(day: dt.date, minutes=5, base=10.0, gap=0.0, vol=1000.0, flag_at=None, seed=0) -> pd.DataFrame:
    """One stock's bars for one New York day, 04:00 to 16:00, UTC-indexed like Yahoo's. `gap` lifts every price;
    `flag_at` puts QUIET-free POLE + FLAG + BREAK (scaled to the price) at that bar position of the regular session."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(day).tz_localize(st.TZ) + pd.Timedelta(minutes=st.DAY_START)
    n = (st.CLOSE - st.DAY_START) // minutes
    t = pd.date_range(start, periods=n, freq=f"{minutes}min").tz_convert("UTC")
    c = base * (1 + gap) * np.exp(np.cumsum(rng.normal(0, 0.0005, n)))
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.0005, "low": np.minimum(o, c) * 0.9995, "close": c,
                       "volume": vol}, index=pd.DatetimeIndex(t, name="timestamp"))
    mod = (t.tz_convert(st.TZ).hour * 60 + t.tz_convert(st.TZ).minute).to_numpy()
    df.loc[mod < st.OPEN, "volume"] = 0.0                  # Yahoo: no pre-market volume
    if flag_at is not None:
        i0 = int(np.flatnonzero(mod >= st.OPEN)[0]) + flag_at
        lvl = df["close"].iloc[i0 - 1] / 10.0
        for j, (o_, h_, l_, c_, v_) in enumerate(POLE + FLAG + BREAK):
            df.iloc[i0 + j, :5] = [o_ * lvl, h_ * lvl, l_ * lvl, c_ * lvl, v_ * vol]
        after = df["close"].iloc[i0 + 5]
        k = np.arange(i0 + 6, n)
        df.iloc[k, df.columns.get_loc("close")] = after * (1 + 0.0002 * (k - k[0] + 1))
        df.iloc[k, df.columns.get_loc("open")] = np.r_[after, df["close"].to_numpy()[k[:-1]]]
        df.iloc[k, df.columns.get_loc("high")] = np.maximum(df["open"].to_numpy()[k], df["close"].to_numpy()[k]) * 1.0005
        df.iloc[k, df.columns.get_loc("low")] = np.minimum(df["open"].to_numpy()[k], df["close"].to_numpy()[k]) * 0.9995
    return df


def history(days=14, gappers=None, minutes=5, symbols=("AAA", "BBB")) -> pd.DataFrame:
    """Yahoo-like long bars (timestamp UTC, symbol) over `days` weekdays. gappers = {(symbol, day index): kw}."""
    gappers = gappers or {}
    ds = pd.bdate_range("2026-03-02", periods=days).date
    parts = []
    for si, sym in enumerate(symbols):
        for di, d in enumerate(ds):
            kw = gappers.get((sym, di), {})
            df = day_bars(d, minutes, base=5.0 + si, seed=si * 100 + di, **kw)
            parts.append(df.assign(symbol=sym).set_index("symbol", append=True))
    return pd.concat(parts).sort_index()


class StockFilter(unittest.TestCase):
    def setUp(self):
        self.bars = history(gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10)})

    def test_baseline_reads_earlier_sessions_only(self):
        ses = st.Sessions(self.bars)
        d = st.ny(self.bars.index.get_level_values(0))[2]
        days = sorted(set(d))
        before = ses.baseline("AAA", days[12])
        changed = self.bars.copy()
        sel = (changed.index.get_level_values("symbol") == "AAA") & (d >= days[12])
        changed.loc[sel, "volume"] *= 50                         # today's and later volume
        self.assertTrue(np.array_equal(st.Sessions(changed).baseline("AAA", days[12]), before))
        self.assertIsNone(ses.baseline("AAA", days[st.RVOL_DAYS - 1]))   # not enough history
        self.assertEqual(ses.prev_close("AAA", days[12]), ses.close["AAA"][11])

    def test_filter_is_causal_at_each_bar(self):
        ses = st.Sessions(self.bars)
        long = st.stock_days(self.bars, 5, ses)
        self.assertEqual(list(long.index.get_level_values("instrument").unique()), ["AAA 2026-03-18"])
        scan = st.make_scanner().backtest(long[st.INPUTS])
        ok = scan["ok"].fillna(0).astype(bool).to_numpy()
        self.assertTrue(ok.any())
        # cut the day at every 7th bar: the filter up to the cut never changes
        for cut in range(10, len(long), 7):
            part = st.make_scanner().backtest(long[st.INPUTS].iloc[:cut])
            self.assertTrue(np.array_equal(part["ok"].fillna(0).astype(bool).to_numpy(), ok[:cut]), cut)
            self.assertTrue(np.array_equal(part["rvol"].to_numpy(), scan["rvol"].to_numpy()[:cut], equal_nan=True))
        # no entry before 09:30 or at/after 15:30, and the filter needs relative volume
        mod = (long.index.get_level_values(0).tz_convert(st.TZ).hour * 60
               + long.index.get_level_values(0).tz_convert(st.TZ).minute).to_numpy()
        self.assertFalse(ok[(mod < st.ENTRY_FROM) | (mod >= st.ENTRY_UNTIL)].any())
        self.assertTrue((scan["rvol"].to_numpy()[ok] >= st.RVOL_MIN).all())

    def test_low_relative_volume_is_not_eligible(self):
        bars = history(gappers={("AAA", 12): dict(gap=0.3, vol=1000.0)})   # gaps up on normal volume
        long, _ = st.eligible_panel(st.stock_days(bars, 5, st.Sessions(bars)))
        self.assertEqual(len(long), 0)


class SplitPrices(unittest.TestCase):
    @staticmethod
    def data(ratio):
        """AAA gaps on day 12 and does a reverse split at day 13's open. Yahoo-style: prices adjusted, volumes not."""
        bars = history(days=15, gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10)})
        d = st.ny(bars.index.get_level_values(0))[2]
        days = sorted(set(d))
        new, old = (float(v) for v in ratio.split(":"))
        after = (bars.index.get_level_values("symbol") == "AAA") & (d >= days[13])
        bars.loc[after, "volume"] *= new / old             # fewer shares after the split; prices unchanged
        splits = st.Splits(pd.DataFrame({"symbol": ["AAA"], "ratio": [ratio],
                                         "date": [pd.Timestamp(days[13]).tz_localize(st.TZ).tz_convert("UTC")
                                                  + pd.Timedelta(hours=9, minutes=30)]}))
        return bars, days, splits

    def test_prices_are_what_traded_and_volume_baseline_is_in_todays_shares(self):
        bars, days, splits = self.data("1:2")
        self.assertEqual(splits.factor("AAA", days[12]), 0.5)
        self.assertEqual(splits.factor("AAA", days[13]), 1.0)
        ses = st.Sessions(bars, splits)
        long = st.stock_days(bars, 5, ses)
        x = long.xs("AAA 2026-03-18", level="instrument")
        raw = bars.xs("AAA", level="symbol")
        raw = raw[st.ny(raw.index)[2] == days[12]]
        raw = raw[[t.hour * 60 + t.minute >= st.DAY_START for t in raw.index.tz_convert(st.TZ)]]
        self.assertTrue(np.allclose(x["close"].to_numpy(), raw["close"].to_numpy() * 0.5))   # traded prices
        self.assertAlmostEqual(x["prev_close"].iloc[0], ses.close["AAA"][11] * 0.5)
        self.assertTrue((x["split_factor"] == 0.5).all())
        # day 14's baseline: days 4-12 in old shares, converted to day 14's (halved), and day 13 as it is
        conv = ses.baseline("AAA", days[14])
        self.assertTrue(np.allclose(conv, np.vstack([ses.cum["AAA"][4:13] * 0.5, ses.cum["AAA"][13:14]]).mean(axis=0)))
        self.assertTrue(conv[-1] < st.Sessions(bars).baseline("AAA", days[14])[-1])

    def test_split_stamps_map_to_the_day_the_split_takes_effect(self):
        stamps = ["2026-03-18 13:30", "2026-03-18 14:30",   # at the open (Yahoo's stamps), EDT and EST
                  "2026-03-18 00:00", "2026-03-17 21:00"]   # midnight UTC and after the close: the next day
        sp = st.Splits(pd.DataFrame({"symbol": list("ABCD"), "ratio": ["1:10"] * 4,
                                     "date": [pd.Timestamp(x, tz="UTC") for x in stamps]}))
        for sym in "ABCD":
            self.assertEqual(sp.by[sym][0][0], dt.date(2026, 3, 18), sym)
            self.assertEqual(sp.factor(sym, dt.date(2026, 3, 17)), 0.1)
            self.assertEqual(sp.factor(sym, dt.date(2026, 3, 18)), 1.0)

    def test_a_stock_that_traded_under_two_dollars_is_left_out(self):
        bars, days, splits = self.data("1:10")             # $6.50 adjusted was $0.65 that day
        inst = lambda ses: set(st.stock_days(bars, 5, ses).index.get_level_values("instrument"))  # noqa: E731
        self.assertIn("AAA 2026-03-18", inst(st.Sessions(bars)))
        self.assertNotIn("AAA 2026-03-18", inst(st.Sessions(bars, splits)))


class Entries(unittest.TestCase):
    def setUp(self):
        self.bars = history(gappers={("AAA", 12): dict(gap=0.3, vol=20000.0, flag_at=10),
                                     ("BBB", 12): dict(gap=0.25, vol=30000.0, flag_at=30),
                                     ("AAA", 13): dict(gap=0.6, vol=30000.0, flag_at=20)})
        self.long, _ = st.eligible_panel(st.stock_days(self.bars, 5, st.Sessions(self.bars)))

    def test_entry_fills_at_the_open_after_the_breakout_candle(self):
        res = st.backtest(self.long, "pattern", "none")
        tr = res.trades
        self.assertEqual(sorted(tr["instrument"]), ["AAA 2026-03-18", "AAA 2026-03-19", "BBB 2026-03-18"])
        scan = st.make_scanner().backtest(self.long[st.INPUTS])
        for _, t in tr.iterrows():
            rows = scan.xs(t["instrument"], level="instrument")
            sig = rows.index[rows["setup"].fillna(0).astype(bool)]
            self.assertEqual(len(sig), 1)
            bars = self.long.xs(t["instrument"], level="instrument")
            i = bars.index.get_loc(sig[0])
            self.assertEqual(t["entry_time"], bars.index[i + 1])          # the next candle
            self.assertEqual(t["entry_price"], bars["open"].iloc[i + 1])  # at its open
            # the setup is known at the breakout candle's close: data cut there gives the same flag
            cut = self.long[self.long.index.get_level_values(0) <= sig[0]]
            part = st.make_scanner().backtest(cut[st.INPUTS]).xs(t["instrument"], level="instrument")
            self.assertTrue(part["setup"].fillna(0).astype(bool).iloc[-1])
            self.assertFalse(part["setup"].fillna(0).astype(bool).iloc[:-1].any())
            # the stop is the flag's low, the target the high of the day before the breakout candle
            self.assertEqual(res.bars.loc[(t["entry_time"], t["instrument"]), "stop"], rows.loc[sig[0], "stop"])
            self.assertEqual(rows.loc[sig[0], "stop"], bars["low"].iloc[i - 2:i].min())
            self.assertEqual(res.bars.loc[(t["entry_time"], t["instrument"]), "target"], bars["high"].iloc[:i].max())

    def test_positions_close_at_the_stock_days_last_bar(self):
        res = st.backtest(self.long, "pattern", "none")
        self.assertEqual(len(res.open_trades), 0)
        last = res.bars.groupby(level="instrument")["position"].last()
        self.assertTrue((last == 0).all())

    def test_stacked_panel_equals_each_day_alone(self):
        res = st.backtest(self.long, "pattern", "1c/share")
        days = st.day_of(self.long.index.get_level_values("instrument").unique())
        for d in sorted(set(days)):
            names = days.index[days == d]
            sub = self.long[self.long.index.get_level_values("instrument").isin(names)]
            one = st.backtest(sub, "pattern", "1c/share")
            for name in names:
                a = res.bars.xs(name, level="instrument").drop(columns=["account_equity", "account_cash"])
                b = one.bars.xs(name, level="instrument").drop(columns=["account_equity", "account_cash"])
                self.assertTrue(np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True), name)

    def test_python_and_rust_agree(self):
        for variant in st.VARIANTS:
            a = st.backtest(self.long, variant, "0.2%", engine="python")
            b = st.backtest(self.long, variant, "0.2%", engine="rust")
            self.assertTrue(st.same_bits(a, b), variant)

    def test_account_adds_pnl_to_the_real_date(self):
        res = st.backtest(self.long, "pattern", "none")
        days = pd.DatetimeIndex(sorted({pd.Timestamp(x) for x in st.ny(self.bars.index.get_level_values(0))[2]}))
        acct = st.account(res, self.long, days)
        self.assertEqual(acct["K"], st.SLEEVE * 2)                     # two stock-days on 2026-03-18
        self.assertAlmostEqual(acct["equity"].iloc[-1] - acct["K"], res.trades["pnl"].sum(), places=6)
        self.assertEqual(acct["per_day"][pd.Timestamp("2026-03-17")], 0.0)

    def test_one_winning_day_has_a_positive_sharpe_and_return(self):
        class Res:   # a stock-day that made $500, and one that made nothing, on two dates
            bars = pd.DataFrame({"equity": [st.SLEEVE, st.SLEEVE + 500.0, st.SLEEVE]},
                                index=pd.MultiIndex.from_tuples([(0, "AAA 2026-03-18"), (1, "AAA 2026-03-18"),
                                                                 (0, "BBB 2026-03-19")], names=["t", "instrument"]))
        days = pd.DatetimeIndex(["2026-03-18", "2026-03-19"])
        acct = st.account(Res(), None, days)
        self.assertEqual(acct["equity"].iloc[0], acct["K"])            # the day before the first trading day
        s = st.stats(acct["equity"], [500.0], acct["K"], periods=st.PERIODS, freq=None)
        self.assertGreater(s["return_pct"], 0)
        self.assertGreater(s["sharpe"], 0)

    def test_control_stops_are_drawn_from_the_real_trades(self):
        res = st.backtest(self.long, "pattern", "none")
        tr = st.trade_table(res, self.long)
        d = st.stop_distances(tr, self.long)
        self.assertTrue((d > 0).all())
        el = st.make_scanner().backtest(self.long[st.INPUTS])["eligible"].fillna(0).to_numpy().astype(bool)
        plan = st.control_plan(res, el)
        entry, ctl = st.control_entries(plan, d, len(self.long), np.random.default_rng(1))
        probe = st.backtest(self.long, "pattern", "none", entries=entry, ctl_stop=ctl)
        ptr = st.trade_table(probe, self.long)
        self.assertGreater(len(ptr), 0)
        got = st.stop_distances(ptr, self.long.assign(ctl_stop=ctl))
        self.assertTrue(all(np.isclose(g, d).any() for g in got))     # each random stop is a real trade's distance

    def test_regular_hours_target_ignores_pre_market_highs(self):
        long = self.long.copy()
        pre = np.flatnonzero([t.tz_convert(st.TZ).hour < 9 for t in long.index.get_level_values(0)])
        long.iloc[pre[5], long.columns.get_loc("high")] = 100.0        # a pre-market spike
        a = st.make_scanner("pattern").backtest(long[st.INPUTS])
        b = st.make_scanner("regular-hours target").backtest(long[st.INPUTS])
        inst = long.index.get_level_values("instrument")[pre[5]]
        self.assertEqual(a.xs(inst, level="instrument")["target"].max(), 100.0)
        self.assertLess(b.xs(inst, level="instrument")["target"].max(), 100.0)

    def test_random_entries_stay_on_eligible_bars_of_traded_stock_days(self):
        res = st.backtest(self.long, "pattern", "none")
        el = st.make_scanner().backtest(self.long[st.INPUTS])["eligible"].fillna(0).to_numpy().astype(bool)
        plan = st.control_plan(res, el)
        self.assertEqual(len(plan), 3)
        inst = self.long.index.get_level_values("instrument")
        for room, m in plan:
            self.assertEqual(m, 1)
            self.assertTrue(el[room].all())
            self.assertEqual(len(set(inst[room])), 1)


if __name__ == "__main__":
    unittest.main()
