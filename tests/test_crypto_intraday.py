"""The crypto-intraday case study (case-studies/crypto-intraday) on synthetic data.

No real data is needed. The tests check the study's plumbing: membership is
chosen from the previous month only, entries happen only while a coin is a
member, no position is carried across a gap in a coin's data, the BTC sleeve
equals the strategy run alone, the engines agree, one panel run is the same
backtest as the panel run in groups of coins (the study's workaround before
LUC-57, kept here as a regression check), and the random-entry control's
entries fall in member months. The sweeps (sweeps.py, design 0017 phase 5):
the factories give the study's programs at the published settings, and
ATR Trend's columns per setting are the study's.
"""

import importlib.util
import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, "..", "case-studies", "crypto-intraday", "study.py")
# the other case studies also have a study.py, so this one is loaded under its own name
_spec = importlib.util.spec_from_file_location("crypto_intraday_study", PATH)
st = importlib.util.module_from_spec(_spec)
sys.modules["crypto_intraday_study"] = st
_spec.loader.exec_module(st)
fd = st.intraday


def daily_panel(N=30, months=6, seed=0):
    """A daily (date, instrument, quote_volume) frame, every instrument trading every day."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-01", periods=months * 31, freq="D", tz="UTC")
    dates = dates[dates < pd.Timestamp("2021-01-01", tz="UTC") + pd.DateOffset(months=months)]
    return pd.DataFrame([{"date": d, "instrument": f"C{j:02d}USDT", "quote_volume": float(rng.lognormal(15, 1))}
                         for d in dates for j in range(N)])


def bars_15m(N=5, days=150, seed=0, member=None, gap=None):
    """A long (date, instrument) 15-minute panel. Instrument 0 is BTCUSDT. `member(j, month)` -> bool decides
    membership (default: every other month, offset by coin). `gap` = (start_day, end_day) removes coin 1's bars
    in that range and marks the bar two before it with seg_exit, as fetch_data.instrument_bars does."""
    rng = np.random.default_rng(seed)
    T = days * 96
    t = pd.date_range("2021-01-01", periods=T, freq="15min", tz="UTC")
    month = t.tz_localize(None).to_period("M")
    member = member or (lambda j, m: (m.month + j) % 2 == 0)
    frames = []
    for j in range(N):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, T)))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.0005, T))
        h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.002, T)))
        lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.002, T)))
        df = pd.DataFrame({"date": t, "instrument": st.BTC if j == 0 else f"C{j:02d}USDT", "open": o, "high": h,
                           "low": lo, "close": c, "volume": 1.0, "quote_volume": 1e6,
                           "member": np.array([float(member(j, m)) for m in month]), "seg_exit": 0.0})
        if gap and j == 1:
            keep = (t < t[gap[0] * 96]) | (t >= t[gap[1] * 96])
            df.loc[gap[0] * 96 - 2, "seg_exit"] = 1.0
            df = df[keep]
        frames.append(df)
    return st.cu.add_atr_levels(pd.concat(frames).set_index(["date", "instrument"]).sort_index())


def n_of(long):
    return len(st.cu.instruments(long))


class Membership(unittest.TestCase):
    def test_top_n_of_the_previous_month(self):
        panel = daily_panel()
        mem = fd.membership(panel, top_n=5, first="2021-02")
        month = panel["date"].dt.tz_localize(None).dt.to_period("M").astype(str)
        for m, g in mem.groupby("month"):
            prev = str(pd.Period(m, "M") - 1)
            want = panel[month == prev].groupby("instrument")["quote_volume"].sum().nlargest(5)
            self.assertEqual(list(g.sort_values("rank")["instrument"]), list(want.index), m)
        self.assertEqual(mem["month"].min(), "2021-02")
        self.assertEqual(mem.groupby("month").size().max(), 5)

    def test_membership_is_causal(self):
        # changing a month's volumes, or any later month's, never changes that month's members
        panel = daily_panel(seed=1)
        base = fd.membership(panel, top_n=5, first="2021-02")
        month = panel["date"].dt.tz_localize(None).dt.to_period("M")
        for cut in ("2021-03", "2021-05"):
            moved = panel.copy()
            later = month >= pd.Period(cut, "M")
            moved.loc[later, "quote_volume"] = np.random.default_rng(9).permutation(moved.loc[later, "quote_volume"])
            got = fd.membership(moved, top_n=5, first="2021-02")
            upto = lambda m: m[m["month"] <= cut].reset_index(drop=True)  # noqa: E731
            pd.testing.assert_frame_equal(upto(base), upto(got))
            # ... but the next month's members do change: they were chosen from the changed month
            nxt = str(pd.Period(cut, "M") + 1)
            self.assertNotEqual(set(base[base["month"] == nxt]["instrument"]), set(got[got["month"] == nxt]["instrument"]))

    def test_segments_warmup_tail_and_merging(self):
        utc = lambda s: pd.Timestamp(s, tz="UTC")  # noqa: E731
        first, last = utc("2020-01-01"), utc("2023-12-31")
        spans = fd.segments(["2021-03", "2021-04", "2021-05", "2021-07", "2022-06"], first, last)
        # Mar-May and Jul overlap once warm-up and tail are added; June 2022 is its own span
        self.assertEqual(spans, [(utc("2021-03-01") - pd.Timedelta(days=60), utc("2021-08-01") + pd.DateOffset(months=1)),
                                 (utc("2022-06-01") - pd.Timedelta(days=60), utc("2022-08-01"))])
        # cut to the instrument's life: listed mid-February, delisted mid-month
        spans = fd.segments(["2021-03"], utc("2021-02-15"), utc("2021-03-20"))
        self.assertEqual(spans, [(utc("2021-02-15"), utc("2021-03-21"))])

    def test_instrument_bars_flags(self):
        t = pd.date_range("2021-01-01", "2021-12-31 23:45", freq="15min", tz="UTC")
        df = pd.DataFrame({"date": t, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0,
                           "quote_volume": 1.0})
        spans = fd.segments(["2021-03", "2021-09"], t[0], t[-1])
        out = fd.instrument_bars([df], spans, {"2021-03", "2021-09"})
        m = out["date"].dt.tz_localize(None).dt.to_period("M").astype(str)
        self.assertTrue((out.loc[out["member"] == 1.0, "date"].dt.month.isin([3, 9])).all())
        self.assertEqual(set(m[out["member"] == 1.0]), {"2021-03", "2021-09"})
        # one seg_exit, two bars before the first span ends (2021-05-01): a market exit fills on its last bar
        self.assertEqual(out["seg_exit"].sum(), 1.0)
        self.assertEqual(out.loc[out["seg_exit"] == 1.0, "date"].iloc[0], pd.Timestamp("2021-04-30 23:30", tz="UTC"))
        self.assertEqual(out["date"].min(), spans[0][0])


class Strategies(unittest.TestCase):
    def test_entries_only_while_a_member(self):
        long = bars_15m()
        for key, spec in st.STRATEGIES.items():
            res = spec["build"](n_of(long), spec["costs"][0]).backtest(long)
            self.assertGreater(len(res.trades), 0, key)
            for name in st.cu.instruments(long):
                b = res[name].bars
                fills = np.flatnonzero(b["entry_price"].notna().to_numpy())
                member = long.xs(name, level="instrument")["member"].to_numpy()
                # an entry fills at the open after its signal bar, which must be in a member month
                self.assertTrue((member[fills - 1] == 1.0).all(), (key, name))

    def test_never_a_member_never_trades(self):
        long = bars_15m(member=lambda j, m: j != 2)
        for key, spec in st.STRATEGIES.items():
            res = spec["build"](n_of(long), spec["costs"][0]).backtest(long)
            self.assertEqual(int(res["C02USDT"].bars["entry_price"].notna().sum()), 0, key)
            self.assertTrue((res["C02USDT"].bars["equity"] == st.SLEEVE).all(), key)

    def test_no_position_across_a_gap(self):
        long = bars_15m(member=lambda j, m: True, gap=(60, 90))
        res = st.ut_bot_panel(n_of(long)).backtest(long)
        b = res["C01USDT"].bars
        before = b.index < pd.Timestamp("2021-03-02", tz="UTC")
        self.assertEqual(b["position"][before].iloc[-1], 0.0)     # flat on the last bar before the gap
        self.assertGreater(int(b["entry_price"].notna().sum()), 0)
        orig = st.ut_bot_original().backtest(long.xs("C01USDT", level="instrument"))
        self.assertEqual(orig.bars["position"][before].iloc[-1], 0.0)

    def test_btc_sleeve_equals_btc_alone(self):
        long = bars_15m(seed=2)
        for key, spec in st.STRATEGIES.items():
            for comm in spec["costs"]:
                res = spec["build"](n_of(long), comm).backtest(long)
                self.assertTrue(st.cu.btc_sleeve_matches(spec["build"], comm, long, res), (key, comm))

    def test_python_engine_matches_rust(self):
        long = bars_15m(N=3, days=60, seed=3, member=lambda j, m: True)
        for key, spec in st.STRATEGIES.items():
            strat = spec["build"](n_of(long), spec["costs"][1])
            self.assertTrue(st.cu.same_bits(strat.backtest(long, engine="python"), strat.backtest(long)), key)

    def test_trade_counts_per_member_year(self):
        long = bars_15m(N=3, days=90, seed=4)
        res = st.ut_bot_panel(n_of(long)).backtest(long)
        tc = st.trade_counts(res, long)
        yrs = long["member"].groupby(level="instrument").sum() / st.BARS_PER_YEAR
        self.assertEqual(tc["trades"], len(res.trades))
        self.assertAlmostEqual(tc["per_member_year"], len(res.trades) / yrs.sum())


# --- the panel in groups of coins: how the study ran before LUC-57, now the check on one panel run -------------
class Split:
    """The panel cut into `groups` groups of coins (every `groups`-th name), with the whole panel's delisting
    flags (a group's own last bar can come before the panel's)."""

    def __init__(self, long: pd.DataFrame, groups: int):
        self.long = long
        inst = long.index.get_level_values("instrument")
        t = long.index.get_level_values(0)
        last = pd.Series(t, index=inst).groupby(level=0).max().reindex(inst).to_numpy()
        self.delist = ((t.to_numpy() == last) & (last < t.max())).astype(float)
        names = sorted(inst.unique())
        self.groups = [names[k::groups] for k in range(groups)]
        self.pos = [np.flatnonzero(inst.isin(g)) for g in self.groups]

    def frame(self, k: int, delist_input: str) -> pd.DataFrame:
        return self.long.iloc[self.pos[k]].assign(**{delist_input: self.delist[self.pos[k]]})


def grouped_run(strat, split: Split):
    """Every group with every sleeve: (bars of every sleeve in the long frame's order, trades, the account as the
    sum of the groups' accounts less the other groups' idle sleeves, (groups - 1) x capital)."""
    parts = [strat.backtest(split.frame(k, strat.DELIST_INPUT)) for k in range(len(split.groups))]
    bars = pd.concat([p.bars.drop(columns=["account_equity", "account_cash"]) for p in parts]).sort_index()
    trades = pd.concat([p.trades for p in parts if len(p.trades)], ignore_index=True)
    idx = parts[0].equity.index
    for p in parts[1:]:
        idx = idx.union(p.equity.index)
    total = sum(p.equity.reindex(idx).ffill().fillna(strat.capital) for p in parts)
    return bars, trades, (total - (len(parts) - 1) * strat.capital).rename("equity")


class OnePanel(unittest.TestCase):
    def test_one_panel_run_equals_the_groups(self):
        # sleeves never interact: one panel run is the same backtest as the panel run in groups
        long = bars_15m(N=7, days=90, seed=6)
        # one coin ends early (a delisting); in its group no other coin reaches the panel's last bar
        rows = (long.index.get_level_values("instrument") == "C03USDT") & \
               (long.index.get_level_values(0) >= pd.Timestamp("2021-03-01", tz="UTC"))
        long = long[~rows]
        split = Split(long, groups=3)
        for key, spec in st.STRATEGIES.items():
            strat = spec["build"](n_of(long), spec["costs"][1])
            one = st.run(strat, long)
            bars, trades, equity = grouped_run(strat, split)
            self.assertTrue(one.bars.index.equals(bars.index))
            for c in bars.columns:
                np.testing.assert_array_equal(one.bars[c].to_numpy(dtype=float), bars[c].to_numpy(dtype=float),
                                              err_msg=f"{key} {c}")
            np.testing.assert_allclose(one.equity.to_numpy(), equity.to_numpy(), rtol=1e-12)
            self.assertTrue(one.equity.index.equals(equity.index))
            pd.testing.assert_frame_equal(one.trades.sort_values(["instrument", "entry_bar"]).reset_index(drop=True),
                                          trades.sort_values(["instrument", "entry_bar"]).reset_index(drop=True))
            pd.testing.assert_series_equal(st.run(strat, long, equity_only=True), one.equity)
        self.assertGreater((one.trades["reason"] == "close").sum() + len(one.open_trades), 0)


class Control(unittest.TestCase):
    def test_random_entries_only_in_member_months(self):
        long = bars_15m(N=3, days=60, seed=5)
        strat = st.ut_bot_panel(n_of(long))
        res = st.run(strat, long)
        plan = st.control_plan(res, long)
        member = long["member"].to_numpy() > 0.5
        self.assertEqual(sum(len(s) for _, s in plan), int(res.bars["entry_price"].notna().sum()))
        for room, sides in plan:
            self.assertTrue(member[room].all())
            self.assertTrue((sides == 1.0).all())
        # with exactly as many member bars as entries, every run places them on the same bars
        tight = [(room[:len(sides)], sides) for room, sides in plan]
        ctl = st.random_entry_control(strat, long, tight, 0.0, runs=3, seed=0, workers=1)
        self.assertEqual(len(set(np.round(ctl["runs"], 12))), 1)
        # ... and those entries are where the random run trades
        entry = np.zeros(len(long))
        for room, sides in tight:
            entry[room] = sides
        probe = strat.with_entries()
        r = st.run(probe, long, extra={probe.ENTRY_INPUT: entry})
        for name in st.cu.instruments(long):
            fills = np.flatnonzero(r[name].bars["entry_price"].notna().to_numpy())
            own = long.xs(name, level="instrument")["member"].to_numpy()
            self.assertTrue((own[fills - 1] == 1.0).all(), name)   # the signal bar before each fill
        self.assertAlmostEqual(ctl["runs"][0], r.stats(periods=st.PERIODS, freq=st.FREQ)["sharpe"], places=12)
        # two forked workers where the platform can fork; elsewhere workers=2 falls back to the serial loop
        two = st.random_entry_control(strat, long, plan, 0.0, runs=2, seed=1, workers=2)
        one = st.random_entry_control(strat, long, plan, 0.0, runs=2, seed=1, workers=1)
        np.testing.assert_array_equal(one["runs"], two["runs"])


class Sweeps(unittest.TestCase):
    """sweeps.py: the factories at the published settings are the study's strategies, bit for bit."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "crypto_intraday_sweeps", os.path.join(HERE, "..", "case-studies", "crypto-intraday", "sweeps.py"))
        cls.sw = importlib.util.module_from_spec(spec)
        sys.modules["crypto_intraday_sweeps"] = cls.sw
        spec.loader.exec_module(cls.sw)

    def test_imports_without_resource(self):
        # Windows has no `resource` module: sweeps.py must still import, and only leaves out its peak memory
        import subprocess
        code = ("import sys, importlib.util; sys.modules['resource'] = None; "
                "spec = importlib.util.spec_from_file_location('sweeps_no_resource', sys.argv[1]); "
                "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); "
                "assert m.resource is None; m.check_published(3)")
        path = os.path.join(HERE, "..", "case-studies", "crypto-intraday", "sweeps.py")
        r = subprocess.run([sys.executable, "-c", code, path], capture_output=True, text=True, timeout=300)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])

    def test_published_settings_are_the_study_programs(self):
        self.sw.check_published(5)
        self.assertNotEqual(self.sw.UtBot(5)(key=2.0).program_text(), st.ut_bot_panel(5).program_text())

    def test_atr_levels_are_the_study_levels(self):
        long = bars_15m(N=3, days=40)
        prog, cols = self.sw.AtrTrend(3, long.drop(columns=["tp_pct", "sl_pct"]))(**self.sw.ATR_PUBLISHED)
        for c in ("tp_pct", "sl_pct"):
            self.assertTrue(np.array_equal(cols[c], long[c].to_numpy(), equal_nan=True), c)
        other = self.sw.AtrTrend(3, long)(ema_len=50, band=2.0, atr_len=14)[1]
        self.assertFalse(np.array_equal(other["tp_pct"], cols["tp_pct"], equal_nan=True))

    def test_a_small_sweep(self):
        import weir
        long = bars_15m(N=3, days=60)
        n = n_of(long)
        sw = st_quiet(weir.sweep, self.sw.UtBot(n), long, grid={"key": [1.0, 2.0], "atr_period": [10, 14]},
                      reference=self.sw.UT_PUBLISHED, periods=st.PERIODS, freq=st.FREQ, workers=1)
        alone = st_quiet(st.ut_bot_panel(n).backtest, long).stats(st.PERIODS, st.FREQ)
        self.assertEqual(sw.reference, 0)
        for k in ("sharpe", "return_pct", "trades"):
            self.assertEqual(sw.table.at[0, k], alone[k], k)


def st_quiet(fn, *args, **kwargs):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
