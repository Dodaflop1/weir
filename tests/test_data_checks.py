"""Design 0028, phase 1: data checks (W0930-W0934) and ``weir.check_data``.

- The gate, exhaustively (§5): every bar with each price drawn from {NaN,
  +inf, -inf, -1, 0, 1, 2, 3}: the fused gate followed by the exact pass
  reports exactly what the exact masks report alone, with every subset of
  the four prices.
- Planted bad data: clean OHLC (one instrument, and 0004's panels with
  listings, delistings, gaps and NaN bars) with each defect planted at random
  rows; the exact count, the first occurrence and the code, in
  ``check_data`` and in the backtest's warning, and nothing else fires.
- No false positives on clean random data (flat bars, ``close == high``, NaN
  bars, listings and delistings), and legal equal timestamps in a signal.
- Results unchanged: outputs with the checks on, filtered and switched off.
- The tiers: loading a panel and a signal backtest run no check; a strategy
  and a portfolio check once; a sweep checks once per layout and warns once
  per code.
- W0934 and design 0021: refused fills (W0912) are never counted; open fills
  sized by the decision bar and forced closes are, with ``capacity=``'s
  wording; the fill bar's volume is read, not the decision bar's.
- ``check_data``'s report: ``ok``, ``codes``, ``rows()``, printing, ``ignore=``,
  ``strict=``, ``columns=``, W0901 and its facts, every input kind.
"""

import itertools
import multiprocessing as mp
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

from test_capacity import bar, hand_frame, hand_strategy  # noqa: E402
from test_panel_strategies import ohlc_panel  # noqa: E402
import weir  # noqa: E402
from weir import (Orders, Price, Ratio, Time, WeirWarning, Weights, checks, hour, lag, portfolio,  # noqa: E402
                  rolling_mean, signal, strategy, units)
from weir.diagnostics import EXPLANATIONS, explain_error  # noqa: E402

OHLC = checks.OHLC
VALUES = (np.nan, np.inf, -np.inf, -1.0, 0.0, 1.0, 2.0, 3.0)
ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
HAS_FORK = "fork" in mp.get_all_start_methods()


def recorded(fn, *args, **kw):
    """(result, [WeirWarning messages])."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, WeirWarning)]


def codes_of(messages) -> list:
    return sorted(m[:5] for m in messages if m[:5] in checks.CODES)


def single_frame(seed: int, T: int = 300, volume: bool = True) -> pd.DataFrame:
    """Clean daily OHLC (with flat bars, closes at the high and a NaN bar) and positive volume."""
    rng = np.random.default_rng(seed)
    c = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
    o = c * np.exp(rng.normal(0, 0.005, T))
    h = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.005, T)))
    lo = np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.005, T)))
    h[::17] = np.maximum(o, c)[::17]  # closes at the high
    flat = np.arange(5, T, 23)
    o[flat] = h[flat] = lo[flat] = c[flat]
    df = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c},
                      index=pd.date_range("2023-01-02", periods=T, freq="D", tz="UTC"))
    df.iloc[T // 2] = np.nan  # a missing bar
    if volume:
        df["volume"] = rng.lognormal(8, 1, T)
    return df


def panel_frame(seed: int, n=None, T=None) -> pd.DataFrame:
    df = ohlc_panel(seed, n=n, T=T)
    df["volume"] = np.random.default_rng(seed).lognormal(8, 1, len(df))
    return df


@strategy(sleeves=10)
def crosser(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > rolling_mean(close, 3)
    return Orders(entry=up, exit=~up)


@strategy
def crosser_one(open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > rolling_mean(close, 3)
    return Orders(entry=up, exit=~up)


@portfolio
def rebalancer(open: Price, close: Price) -> Weights:
    return Weights(close / close, rebalance=close > lag(close, 1))


@signal
def smooth(close: Price) -> Price:
    return rolling_mean(close, 3)


# --- the gate ----------------------------------------------------------------------------------------------
class Gate(unittest.TestCase):
    def setUp(self):
        grid = np.array(list(itertools.product(VALUES, repeat=4)))
        self.p = {k: grid[:, j].copy() for j, k in enumerate(OHLC)}

    def gate(self, p) -> np.ndarray:
        cand = np.zeros(len(next(iter(p.values()))), dtype=bool)
        cand[checks.candidate_rows(p)] = True
        return cand

    def test_the_gate_misses_nothing_the_exact_masks_report(self):
        """All 4,096 bars, tiled five times so the blocks' edges fall among them, and every subset of the four
        prices: the gate then the exact pass is the exact masks alone. With all four, every false candidate is
        missing a price (the exact pass clears it)."""
        tiled = {k: np.tile(v, 5) for k, v in self.p.items()}
        self.assertGreater(len(tiled["open"]), checks._BLOCK)
        for k in range(1, 5):
            for names in itertools.combinations(OHLC, k):
                p = {n: tiled[n] for n in names}
                alone = checks.exact(p)
                cand = self.gate(p)
                for code, mask in alone.items():
                    self.assertFalse(np.any(mask & ~cand), (names, code))
                rows = {f.code: f.rows.tolist() for f in checks.bars(p, checks.Where())}
                self.assertEqual(rows, {c: np.flatnonzero(m).tolist() for c, m in alone.items() if m.any()}, names)
        reported = np.logical_or.reduce(list(checks.exact(self.p).values()))
        false = self.gate(self.p) & ~reported
        self.assertGreater(int(false.sum()), 0)
        self.assertTrue(np.all(np.isnan(np.vstack([self.p[k][false] for k in OHLC])).any(axis=0)))

    def test_a_gate_that_drops_the_missing_low_candidates_is_caught(self):
        """The first draft's `l <= 0` instead of `~(l > 0)`: a close of 0 under a missing low slips through."""
        def draft(p):
            h, l, o, c = p["high"], p["low"], p["open"], p["close"]
            return (np.fmax(o, c) > h) | (np.fmin(o, c) < l) | (h < l) | (l <= 0) | (h == np.inf)

        alone = np.logical_or.reduce(list(checks.exact(self.p).values()))
        self.assertTrue(np.any(alone & ~draft(self.p)))
        with mock.patch.object(checks, "candidate_rows", lambda p: np.flatnonzero(draft(p))):
            got = {f.code: f.count for f in checks.bars(self.p, checks.Where())}
        want = {c: int(m.sum()) for c, m in checks.exact(self.p).items()}
        self.assertNotEqual(got, want)

    def test_an_error_in_the_checks_is_raised(self):
        """The checks run on the backtest's own thread: an error in them is raised there, as it happens."""
        df = single_frame(17)
        src = {k: df[k] for k in df.columns}
        dc = checks.DataChecks.single(src, list(OHLC), df.index, None, None)
        self.assertEqual(dc.bars, [])
        self.assertEqual(len(dc.dry), 0)
        with mock.patch.object(checks, "bars", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                checks.DataChecks.single(src, list(OHLC), df.index, None, None)
            with self.assertRaisesRegex(RuntimeError, "boom"):
                crosser_one.backtest(df)

    def test_missing_prices_are_never_flagged(self):
        """NaN is a missing bar: an all-NaN bar, and NaN next to good prices, report nothing."""
        nan = np.nan
        p = {"open": np.array([nan, nan, 2.0]), "high": np.array([nan, 3.0, nan]),
             "low": np.array([nan, 1.0, nan]), "close": np.array([nan, nan, 2.5])}
        self.assertEqual(checks.bars(p, checks.Where()), [])

    def test_equality_is_legal(self):
        p = {k: np.array([5.0, 5.0]) for k in OHLC}
        p["high"] = np.array([5.0, 6.0])
        self.assertEqual(checks.bars(p, checks.Where()), [])


# --- planted defects ---------------------------------------------------------------------------------------
# (column(s) and values to write, the code, the column whose value the message names)
DEFECTS = {
    "swapped high and low": ("W0931", lambda b: {"high": b["low"], "low": b["high"]}),
    "close above the high": ("W0932", lambda b: {"close": b["high"] * 1.05}),
    "open below the low": ("W0932", lambda b: {"open": b["low"] * 0.95}),
    "a zero close": ("W0933", lambda b: {"close": 0.0, "low": 0.0}),
    "a negative low": ("W0933", lambda b: {"low": -1.0}),
    "an infinite high": ("W0933", lambda b: {"high": np.inf}),
    "a close of 0 alone": ("W0933", lambda b: {"open": np.nan, "high": np.nan, "low": np.nan, "close": 0.0}),
    "a negative open under a missing low": ("W0933", lambda b: {"low": np.nan, "open": -2.0}),
    "high below low with no open or close": ("W0931", lambda b: {"open": np.nan, "close": np.nan,
                                                                  "high": b["low"] * 0.9}),
}


def plant(df: pd.DataFrame, rows, change) -> pd.DataFrame:
    out = df.copy()
    for r in rows:
        b = out.iloc[r][list(OHLC)].to_dict()
        for k, v in change(b).items():
            out.iloc[r, out.columns.get_loc(k)] = v
    return out


class Planted(unittest.TestCase):
    def clean_rows(self, df, rng, k):
        ok = np.flatnonzero(df[list(OHLC)].notna().all(axis=1).to_numpy())
        return np.sort(rng.choice(ok, size=min(k, len(ok)), replace=False))

    def check(self, df, code, rows, first_label, run):
        rep = weir.check_data(df)
        self.assertEqual(rep.codes, [code], rep)
        self.assertEqual(rep[code].count, len(rows))
        self.assertEqual(sorted(rep[code].rows.tolist()), sorted(rows))
        self.assertIn(f"first at {first_label}", rep[code].summary)
        _, msgs = recorded(run, df)
        got = [m for m in msgs if m[:5] in checks.BAR_CODES]
        self.assertEqual(len(got), 1, msgs)
        self.assertEqual(got[0], rep[code].message)

    def test_each_defect_on_one_instrument(self):
        for seed, (name, (code, change)) in enumerate(DEFECTS.items()):
            with self.subTest(name):
                rng = np.random.default_rng(seed)
                df = single_frame(seed)
                rows = self.clean_rows(df, rng, int(rng.integers(1, 6)))
                bad = plant(df, rows, change)
                self.check(bad, code, rows.tolist(), bad.index[rows[0]], lambda d: crosser_one.backtest(d))

    def test_each_defect_on_a_panel(self):
        """0004's panels (listings, delistings, gaps, NaN bars, rows timestamp- or instrument-major): the first
        occurrence is the earliest (timestamp, lane), whatever the rows' order."""
        for seed, (name, (code, change)) in enumerate(DEFECTS.items()):
            with self.subTest(name):
                rng = np.random.default_rng(100 + seed)
                df = panel_frame(100 + seed, n=int(rng.integers(2, 9)), T=90)
                rows = self.clean_rows(df, rng, int(rng.integers(1, 6)))
                bad = plant(df, rows, change)
                g = weir.panel.grid(weir.panel.from_long(bad, {}))
                first = rows[np.lexsort((g.lane[rows], g.t[rows]))[0]]
                label = f"{bad.index[first][1]!r} at {bad.index[first][0]}"
                self.check(bad, code, rows.tolist(), label, lambda d: crosser.backtest(d))

    def test_a_duplicated_bar(self):
        """W0930: one instrument's bar appended twice. Panels refuse a duplicate pair already (§1.1)."""
        df = single_frame(3)
        bad = pd.concat([df.iloc[:40], df.iloc[39:41], df.iloc[41:]])  # row 39 twice
        rep = weir.check_data(bad)
        self.assertEqual(rep.codes, ["W0930"])
        self.assertEqual(rep["W0930"].rows.tolist(), [40])
        self.assertIn(f"first at {bad.index[40]}", rep["W0930"].summary)
        _, msgs = recorded(crosser_one.backtest, bad)
        self.assertEqual(codes_of(msgs), ["W0930"])
        # a strategy whose clock is a `Time` input of its own (financing accrues on it) checks that column
        @strategy(borrow_pct=1.0)
        def timed(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=hour(t, "UTC") == 0)

        flat = bad.reset_index(names="t")
        flat["t"] = flat["t"].dt.tz_localize(None)  # naive UTC
        _, msgs = recorded(timed.backtest, flat)
        self.assertEqual(codes_of(msgs), ["W0930"])
        m = next(m for m in msgs if m.startswith("W0930"))
        self.assertIn(f"1 bar repeats an earlier bar's timestamp in `t`, first at {flat['t'].iloc[40]}", m)
        _, msgs = recorded(crosser_one.backtest, flat)
        self.assertEqual(codes_of(msgs), [])  # no timestamps at all: nothing to compare

    def test_a_time_input_that_isnt_the_clock(self):
        """A session date, or a listing time, read as a `Time` input repeats on every bar of its day: not W0930.
        Only the clock the strategy resolved (its financing clock, else the index) is checked."""
        idx = pd.date_range("2024-01-02 09:30", periods=48, freq="30min", tz="UTC")
        df = single_frame(12, T=48).set_axis(idx)
        df.iloc[24] = df.iloc[23]  # keep the bars clean: the NaN bar becomes a copy
        df["session"] = idx.floor("D").tz_localize(None)
        df["listed"] = pd.Timestamp("2020-01-01")

        @strategy
        def s(session: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=hour(session, "UTC") == 0)

        @strategy(borrow_pct=1.0)
        def f(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=close > open)

        self.assertEqual(codes_of(recorded(s.backtest, df)[1]), [])
        flat = df.reset_index(names="t")
        flat["t"] = flat["t"].dt.tz_localize(None)
        self.assertEqual(codes_of(recorded(f.backtest, flat)[1]), [])

    def test_the_only_time_input_is_the_clock_without_an_index(self):
        """Polars, Arrow, a dict or a RangeIndex frame with one `t: Time` column: that column is the bars' clock.
        With several `Time` inputs and none resolved, nothing is read."""
        df = single_frame(18)
        bad = pd.concat([df.iloc[:40], df.iloc[39:41], df.iloc[41:]])
        flat = bad.reset_index(names="t")
        flat["t"] = flat["t"].dt.tz_localize(None)

        @strategy
        def one(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=hour(t, "UTC") == 0)

        @strategy
        def two(t: Time, listed: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=hour(t, "UTC") == hour(listed, "UTC"))

        inputs = [flat, {k: flat[k].to_numpy() for k in flat.columns}]
        try:
            import polars as pl
            inputs.append(pl.from_pandas(flat))
        except ImportError:
            pass
        for data in inputs:
            _, msgs = recorded(one.backtest, data)
            self.assertEqual(codes_of(msgs), ["W0930"], type(data))
            self.assertIn("in `t`, first at", next(m for m in msgs if m.startswith("W0930")))
        _, msgs = recorded(two.backtest, flat.assign(listed=pd.Timestamp("2020-01-01")))
        self.assertEqual(codes_of(msgs), [])

    def test_text_in_an_unused_volume_column(self):
        """A `volume` column the program doesn't read may hold anything: the checks skip it, never raise."""
        df = single_frame(13).astype({"volume": object})
        df.iloc[5, df.columns.get_loc("volume")] = "n/a"
        panel_df = panel_frame(13, n=4, T=60).astype({"volume": object})
        panel_df.iloc[3, panel_df.columns.get_loc("volume")] = "n/a"
        for run, data in ((crosser_one.backtest, df), (rebalancer.backtest, df), (crosser.backtest, panel_df),
                          (rebalancer.backtest, panel_df)):
            _, msgs = recorded(run, data)
            self.assertEqual(codes_of(msgs), [])
        rep = weir.check_data(df)
        self.assertTrue(rep.ok)
        self.assertIsNone(rep.facts["zero_volume"])

    def test_w0932_names_the_price_outside_the_range(self):
        """A missing open beside a close above the high: the message names the close. A missing bound is not
        printed: the price is below the low, or above the high."""
        p = {"open": np.array([np.nan]), "high": np.array([11.0]), "low": np.array([9.0]), "close": np.array([12.0])}
        (f,) = checks.bars(p, checks.Where())
        self.assertEqual(f.code, "W0932")
        self.assertIn("(close 12 outside [9, 11])", f.summary)
        p = {"open": np.array([0.5]), "high": np.array([np.nan]), "low": np.array([1.0]), "close": np.array([2.0])}
        f = next(f for f in checks.bars(p, checks.Where()) if f.code == "W0932")
        self.assertIn("(open 0.5 below the low 1)", f.summary)

    def test_collecting_restores_the_outer_list(self):
        f = checks.Finding("W0933", 1, "s", "a", np.zeros(0))
        with checks.collecting() as outer:
            with checks.collecting() as inner:
                checks.warn(f)
            checks.warn(f)
        self.assertEqual((len(inner), len(outer)), (1, 1))
        self.assertIsNone(getattr(checks._SINK, "found", None))

    def test_several_codes_at_once_and_their_order(self):
        df = single_frame(4)
        bad = plant(plant(df, [10, 30], DEFECTS["a negative low"][1]), [20], DEFECTS["swapped high and low"][1])
        rep = weir.check_data(bad)
        self.assertEqual(rep.codes, ["W0931", "W0933"])
        _, msgs = recorded(crosser_one.backtest, bad)
        self.assertEqual(codes_of(msgs), ["W0931", "W0933"])

    def test_the_warning_points_at_the_users_call(self):
        bad = plant(single_frame(5), [10], DEFECTS["a zero close"][1])  # a portfolio reads the open and close
        cases = (lambda: crosser_one.backtest(bad), lambda: rebalancer.backtest(bad),
                 lambda: crosser.backtest(bad.set_index(pd.Index(["A"] * len(bad)), append=True)))
        for run in cases:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                run()
            hit = [x for x in w if str(x.message).startswith("W0933")]
            self.assertEqual(len(hit), 1)
            self.assertEqual(hit[0].filename, __file__)

    def test_a_filter_silences_one_code(self):
        bad = plant(plant(single_frame(6), [10], DEFECTS["a negative low"][1]), [20],
                    DEFECTS["swapped high and low"][1])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", message="W0933")
            crosser_one.backtest(bad)
        self.assertEqual(codes_of(str(x.message) for x in w), ["W0931"])


class NoFalsePositives(unittest.TestCase):
    def test_clean_random_data(self):
        """A few hundred clean datasets: flat bars, closes at the high, NaN bars, listings and delistings."""
        for seed in range(150):
            with self.subTest(seed=seed):
                df = panel_frame(seed)
                if not len(df):
                    continue
                self.assertTrue(weir.check_data(df).ok)
                if df.index.get_level_values(1).nunique() <= 10:
                    _, msgs = recorded(crosser.backtest, df, engine="python")
                    self.assertEqual(codes_of(msgs), [], msgs)
        for seed in range(150):
            df = single_frame(seed, T=60)
            self.assertTrue(weir.check_data(df).ok, seed)

    def test_equal_timestamps_in_a_signal_are_legal(self):
        """Several ticks in one microsecond (0003): a signal checks nothing."""
        t = pd.DatetimeIndex(["2024-01-01 09:30"] * 3 + ["2024-01-01 09:31"] * 2, tz="UTC")
        ticks = pd.DataFrame({"close": [1.0, 1.1, 0.0, 1.2, 1.3]}, index=t)
        _, msgs = recorded(smooth.backtest, ticks)
        self.assertEqual(msgs, [])


# --- results unchanged, and the tiers ----------------------------------------------------------------------
class Tiers(unittest.TestCase):
    def bad_panel(self):
        df = panel_frame(7, n=6, T=120)
        rows = np.flatnonzero(df[list(OHLC)].notna().all(axis=1).to_numpy())[[3, 50, 90]]
        bad = plant(df, rows, DEFECTS["swapped high and low"][1])
        bad.iloc[::5, bad.columns.get_loc("volume")] = 0.0
        return bad

    def test_results_are_unchanged(self):
        """Bit for bit: the checks on, every code filtered, and the checks switched off."""
        bad = self.bad_panel()
        one = bad.xs(bad.index.get_level_values(1)[0], level=1)
        for engine in ENGINES:
            for prog, data in ((crosser, bad), (crosser_one, one), (rebalancer, bad), (rebalancer, one)):
                on, msgs = recorded(prog.backtest, data, engine=engine)
                want = {"W0934"} if prog is rebalancer else {"W0931", "W0934"}  # a portfolio reads no high or low
                self.assertEqual(set(codes_of(msgs)), want, msgs)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", WeirWarning)
                    filtered = prog.backtest(data, engine=engine)
                with mock.patch.object(checks, "bars", return_value=[]), mock.patch.object(checks, "warn"):
                    off, _ = recorded(prog.backtest, data, engine=engine)
                pd.testing.assert_frame_equal(on.bars, filtered.bars)
                pd.testing.assert_frame_equal(on.bars, off.bars)

    def test_loading_and_signals_check_nothing(self):
        bad = self.bad_panel()
        with mock.patch.object(checks, "bars", wraps=checks.bars) as spy:
            weir.panel.grid(weir.panel.from_long(bad, {}))
            recorded(smooth.backtest, bad)
            recorded(smooth.backtest, bad.xs(bad.index.get_level_values(1)[0], level=1))
            self.assertEqual(spy.call_count, 0)
            recorded(crosser.backtest, bad)
            self.assertEqual(spy.call_count, 1)
            recorded(rebalancer.backtest, bad)
            self.assertEqual(spy.call_count, 2)

    def test_a_sweep_checks_once_per_layout(self):
        """50 settings on one layout: the bar checks run once and warn once; W0934 is gathered per code."""
        bad = self.bad_panel()

        def make(n):
            @strategy(sleeves=10, name=f"cross{n}")
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                up = close > rolling_mean(close, n)
                return Orders(entry=up, exit=~up)
            return s

        with mock.patch.object(checks, "bars", wraps=checks.bars) as spy:
            _, msgs = recorded(weir.sweep, make, bad, grid={"n": list(range(2, 52))}, workers=1, freq="D",
                               engine="python")
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(codes_of(msgs), ["W0931", "W0934"])
        w0931 = next(m for m in msgs if m.startswith("W0931"))
        self.assertTrue(w0931.endswith("[setting 0, and 49 more of the sweep's settings]"), w0931)
        self.assertIn("of the sweep's settings]", next(m for m in msgs if m.startswith("W0934")))

    @unittest.skipUnless(HAS_FORK, "needs fork")
    def test_a_process_pool_warns_once_per_code(self):
        """Under fork the parent lays out the first layout for the workers to share: it warns nothing itself, so
        each code comes once, from the settings' gathered warnings."""
        bad = self.bad_panel()
        _, msgs = recorded(weir.sweep, lambda k: crosser, bad, grid={"k": [0, 1, 2]}, workers=2,
                           start_method="fork", freq="D")
        self.assertEqual(codes_of(msgs), ["W0931", "W0934"])

    def test_a_thread_sweep_warns_once_per_code(self):
        bad = self.bad_panel()

        def make(n):
            @strategy(sleeves=10, name=f"cross{n}")
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                up = close > rolling_mean(close, n)
                return Orders(entry=up, exit=~up)
            return s

        sw, msgs = recorded(weir.sweep, make, bad, grid={"n": list(range(2, 20))}, workers="threads:3", freq="D",
                            engine="python")
        self.assertEqual(codes_of(msgs), ["W0931", "W0934"])
        _, msgs = recorded(sw.random_entry_control, runs=3, sample=4, seed=1, workers="threads:3")
        self.assertEqual(codes_of(msgs), [])  # the sweep showed them already

    def test_random_entry_control_runs_are_quiet(self):
        """Its probes (``with_entries()``) rerun the strategy on the same data: only its own backtest warns, and
        a sweep's control, whose sweep has shown them already, warns nothing."""
        bad = self.bad_panel()
        _, msgs = recorded(weir.research.random_entry_control, crosser, bad, runs=20, freq="D")
        self.assertEqual(codes_of(msgs), ["W0931", "W0934"])
        sw = recorded(weir.sweep, lambda n: crosser, bad, grid={"n": [0, 1]}, workers=1, freq="D")[0]
        _, msgs = recorded(sw.random_entry_control, runs=3, sample=2, seed=1, workers=1)
        self.assertEqual(codes_of(msgs), [])

    def test_a_sweep_of_probe_strategies(self):
        """A sweep over `with_entries()` strategies (which check nothing) runs every row."""
        bad = self.bad_panel()
        rng = np.random.default_rng(3)
        sw, msgs = recorded(weir.sweep, lambda seed: crosser.with_entries(), bad, grid={"seed": [0, 1]}, workers=1,
                            freq="D", columns={"_entry": rng.choice([0.0, 1.0], len(bad))})
        self.assertTrue(sw.table["error"].isna().all(), sw.table["error"].tolist())
        self.assertEqual(codes_of(msgs), [])
        one = bad.xs(bad.index.get_level_values(1)[0], level=1)
        probe = crosser_one.with_entries()
        sw, _ = recorded(weir.sweep, lambda seed: probe, one, grid={"seed": [0]}, workers="threads:2", freq="D",
                         columns={"_entry": rng.choice([0.0, 1.0], len(one))})
        self.assertTrue(sw.table["error"].isna().all(), sw.table["error"].tolist())

    def test_a_sweep_warns_what_each_setting_alone_warns(self):
        bad = self.bad_panel()
        for prog in (crosser, rebalancer):
            alone = [m for m in recorded(prog.backtest, bad, engine="python")[1] if m[:5] in checks.CODES]
            _, msgs = recorded(weir.sweep, lambda k, prog=prog: prog, bad, grid={"k": [0]}, workers=1, freq="D",
                               engine="python")
            self.assertEqual(sorted(m.split(" [")[0] for m in msgs if m[:5] in checks.CODES), sorted(alone))


# --- W0934 ---------------------------------------------------------------------------------------------------
class Fills(unittest.TestCase):
    def test_count_share_first_and_kind(self):
        df = single_frame(8)
        res = crosser_one.backtest(df)
        b = res.bars
        fills = [(i, k) for k in ("entry", "exit", "exit2") for i in np.flatnonzero(b[f"{k}_price"].notna())]
        hit = sorted(fills)[5][0]
        df.iloc[hit, df.columns.get_loc("volume")] = np.nan
        dry = [i for i, _ in fills if i == hit]
        res, msgs = recorded(crosser_one.backtest, df)
        m = next(m for m in msgs if m.startswith("W0934"))
        self.assertIn(f"W0934: {len(dry)} of {len(fills)} fills ({100 * len(dry) / len(fills):.1f}%) were on bars "
                      f"with zero or missing volume, first at {df.index[hit]}", m)
        self.assertIn("0 of them were forced", m)
        self.assertIn("Pass `capacity=Capacity(...)`", m)

    def test_no_volume_column_no_check(self):
        _, msgs = recorded(crosser_one.backtest, single_frame(9, volume=False).assign(vol=0.0))
        self.assertEqual(codes_of(msgs), [])

    def test_the_fill_bars_volume_not_the_decision_bars(self):
        """An entry decided on a bar with no volume, filled at the next open on a bar with volume: not counted;
        the other way round: counted."""
        rows = [bar(10.0, v=0.0, sig=1.0), bar(10.0, v=5.0), bar(10.0)]
        df = hand_frame(rows).drop(columns=["ex", "stp", "moc", "lim"])

        @strategy
        def s(open: Price, high: Price, low: Price, close: Price, sig: Ratio) -> Orders:
            return Orders(entry=sig)

        _, msgs = recorded(s.backtest, df)
        self.assertEqual(codes_of(msgs), [])
        df["volume"] = [5.0, 0.0, 5.0]
        _, msgs = recorded(s.backtest, df)
        self.assertEqual(codes_of(msgs), ["W0934"])
        self.assertIn(f"first at {df.index[1]} (entry at 10)", next(m for m in msgs if m.startswith("W0934")))

    def test_with_capacity_refused_fills_are_not_counted(self):
        """An intrabar stop on a bar with no volume is refused (W0912), and W0934 doesn't count it."""
        s = hand_strategy(units(10), cap=None)
        rows = [bar(10.0, sig=1.0), bar(10.0), bar(10.0, 10.0, 8.0, 9.0, v=0.0, stp=9.5), bar(9.0)]
        res, msgs = recorded(s.backtest, hand_frame(rows), engine="python")
        self.assertTrue(any(m.startswith("W0912") for m in msgs), msgs)
        self.assertFalse(any(m.startswith("W0934") for m in msgs), msgs)
        self.assertTrue(np.isnan(res.bars["exit_price"].iloc[2]))

    def test_with_capacity_open_fills_and_forced_closes_are_counted(self):
        """0021's hand case: on a delisting bar with volume 0, a rest at the open sized by the decision bar's
        volume and the forced close both fill; W0934 counts both, one forced, with capacity='s wording, and
        W0913 counts the close. No fill is counted by both W0912 and W0934."""
        s = hand_strategy(units(1000), k=0.02, sleeves=2)
        a = [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=2_000, moc=1.0), bar(10.0, v=2_000),
             bar(10.0, v=0.0)]
        times = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
        fa, fb = hand_frame(a), hand_frame([bar(20.0, v=1e12)] * 6)
        fa.index, fb.index = times[:5], times
        df = pd.concat([fa.assign(inst="A"), fb.assign(inst="B")]).set_index("inst", append=True).sort_index()
        _, msgs = recorded(s.backtest, df, engine="python")
        m = next(m for m in msgs if m.startswith("W0934"))
        self.assertIn("W0934: 2 of", m)
        self.assertIn(f"first at 'A' at {times[4]} (rest at 9.93", m)  # 10 less its impact
        self.assertIn("1 of them was forced", m)
        self.assertIn("which `capacity=` doesn't refuse", m)
        self.assertTrue(any(m.startswith("W0913") for m in msgs))
        self.assertFalse(any(m.startswith("W0912") for m in msgs))

    def test_with_capacity_from_the_fill_bar_only_forced_closes_remain(self):
        """open_from="fill_bar" caps the open by the dry bar itself, so the rest fills nothing there; the forced
        close is all W0934 counts, and its wording says so."""
        s = hand_strategy(units(1000), k=0.02, sleeves=2, open_from="fill_bar")
        a = [bar(10.0, v=1e12, sig=1.0), bar(10.0, v=1e12), bar(10.0, v=2_000, moc=1.0), bar(10.0, v=2_000),
             bar(10.0, v=0.0)]
        times = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
        fa, fb = hand_frame(a), hand_frame([bar(20.0, v=1e12)] * 6)
        fa.index, fb.index = times[:5], times
        df = pd.concat([fa.assign(inst="A"), fb.assign(inst="B")]).set_index("inst", append=True).sort_index()
        _, msgs = recorded(s.backtest, df, engine="python")
        m = next(m for m in msgs if m.startswith("W0934"))
        self.assertIn("W0934: 1 of", m)
        self.assertIn("(close at", m)
        self.assertIn("1 of them was forced", m)
        self.assertIn("These are forced closes, which `capacity=` doesn't refuse", m)
        self.assertNotIn("decision bar", m)

    def test_a_delisting_close_without_capacity_is_forced(self):
        times = pd.date_range("2024-01-01", periods=6, freq="D", tz="UTC")
        a = pd.DataFrame({"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0}, index=times[:4])
        a.iloc[-1, a.columns.get_loc("volume")] = 0.0
        b = pd.DataFrame({"open": 20.0, "high": 21.0, "low": 19.0, "close": 20.5, "volume": 100.0}, index=times)

        @strategy(sleeves=2)
        def hold(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)

        df = pd.concat([a.assign(i="A"), b.assign(i="B")]).set_index("i", append=True).sort_index()
        res, msgs = recorded(hold.backtest, df)
        m = next(m for m in msgs if m.startswith("W0934"))
        self.assertIn(f"W0934: 1 of 3 fills (33.3%) were on bars with zero or missing volume, first at 'A' at "
                      f"{times[3]} (close at 10.5); 1 of them was forced", m)

    def test_a_portfolios_fills(self):
        """Rebalances and delisting closes; the delisting close is forced."""
        times = pd.date_range("2024-01-01", periods=8, freq="D", tz="UTC")
        rng = np.random.default_rng(0)
        a = pd.DataFrame({"open": 10 + rng.random(5), "close": 10 + rng.random(5), "volume": 100.0},
                         index=times[:5])
        b = pd.DataFrame({"open": 20 + rng.random(8), "close": 20 + rng.random(8), "volume": 100.0}, index=times)
        a.iloc[4, a.columns.get_loc("volume")] = np.nan  # the delisting bar
        b.iloc[3, b.columns.get_loc("volume")] = 0.0
        df = pd.concat([a.assign(i="A"), b.assign(i="B")]).set_index("i", append=True).sort_index()
        res, msgs = recorded(rebalancer.backtest, df)
        f = res.fills
        vol = df["volume"].to_numpy()
        pos = {k: j for j, k in enumerate(df.index)}
        dry = [k for k, r in zip(zip(f["time"], f["instrument"]), f.itertuples()) if not vol[pos[k]] > 0]
        forced = sum(f.loc[[i for i, k in enumerate(zip(f["time"], f["instrument"])) if k in dry], "reason"]
                     .isin(["delist", "liquidation"]))
        m = next(m for m in msgs if m.startswith("W0934"))
        self.assertIn(f"W0934: {len(dry)} of {len(f)} fills", m)
        self.assertIn(f"{forced} of them", m)
        self.assertGreaterEqual(forced, 1)
        self.assertIn("Drop the bars", m)


# --- weir.check_data ------------------------------------------------------------------------------------------
class CheckData(unittest.TestCase):
    def bad(self):
        df = single_frame(11)
        return plant(plant(df, [10, 30], DEFECTS["a negative low"][1]), [20], DEFECTS["swapped high and low"][1])

    def test_the_report(self):
        bad = self.bad()
        rep = weir.check_data(bad)
        self.assertFalse(rep.ok)
        self.assertEqual(rep.codes, ["W0931", "W0933"])
        pd.testing.assert_frame_equal(rep.rows("W0933"), bad.iloc[[10, 30]])
        text = repr(rep)
        self.assertTrue(text.startswith(f"weir.check_data: 300 rows, {bad.index[0]} to {bad.index[-1]}"), text)
        self.assertIn("\n  W0931  high below low on 1 bar, first at", text)
        self.assertIn("\n  facts  zero or missing volume on 0.0% of bars", text)
        with self.assertRaises(KeyError):
            rep["W0930"]
        self.assertTrue(weir.check_data(single_frame(11)).ok)

    def test_ignore_and_strict(self):
        bad = self.bad()
        self.assertEqual(weir.check_data(bad, ignore={"W0933"}).codes, ["W0931"])
        self.assertTrue(weir.check_data(bad, ignore=["W0931", "W0933"]).ok)
        with self.assertRaises(ValueError) as e:
            weir.check_data(bad, strict=True)
        self.assertIn("W0931: high below low", str(e.exception))
        self.assertIn("W0933: 2 bars have", str(e.exception))
        weir.check_data(bad, ignore={"W0931", "W0933"}, strict=True)  # nothing left: no error
        with self.assertRaises(ValueError):
            weir.check_data(bad, ignore={"W0391"})

    def test_columns_and_input_kinds(self):
        bad = self.bad()
        renamed = bad.rename(columns={"close": "Adj Close"})
        self.assertEqual(weir.check_data(renamed, columns={"close": "Adj Close"}).codes, ["W0931", "W0933"])
        with self.assertRaises(ValueError):
            weir.check_data(renamed, columns={"adj": "Adj Close"})
        with self.assertRaises(ValueError):
            weir.check_data(bad.rename(columns=str.upper))
        as_dict = {k: bad[k].to_numpy() for k in bad.columns}
        rep = weir.check_data(as_dict)
        self.assertEqual(rep.codes, ["W0931", "W0933"])
        self.assertIn("first at row 10", rep["W0933"].summary)
        self.assertEqual(rep.rows("W0933").index.tolist(), [10, 30])
        # a wide panel: one frame per column, timestamps x instruments
        long = bad.set_index(pd.Index(["A"] * len(bad), name="i"), append=True)
        wide = {k: long[k].unstack() for k in bad.columns}
        rep = weir.check_data(wide)
        self.assertEqual(rep.codes, ["W0931", "W0933"])
        self.assertEqual(rep.rows("W0931").index.tolist(), [(bad.index[20], "A")])
        try:
            import polars as pl
        except ImportError:
            return
        rep = weir.check_data(pl.from_pandas(bad.reset_index(drop=True)))
        self.assertEqual(rep.codes, ["W0931", "W0933"])

    def test_a_panel_survivor_only(self):
        """W0901 as a backtest reports it, and the fact behind it on any panel."""
        times = pd.date_range("2018-01-01", periods=1200, freq="D", tz="UTC")
        bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=times)
        df = pd.concat([bars.assign(i=f"S{j}") for j in range(50)]).set_index("i", append=True)
        rep = weir.check_data(df)
        self.assertEqual(rep.codes, ["W0901"])
        self.assertEqual(rep["W0901"].message, weir.panel.survivor_only(weir.panel.grid(weir.panel.from_long(df, {}))))
        self.assertIn("delisted 0 of 50 instruments", repr(rep))
        small = panel_frame(3, n=5, T=90)
        rep = weir.check_data(small)
        g = weir.panel.grid(weir.panel.from_long(small, {}))
        T = g.shape[0]
        self.assertEqual(rep.facts["delisted"], int(np.sum(g.last < T - 1 - max(1, T // 100))))
        self.assertEqual(rep.facts["instruments"], 5)

    def test_columns_that_dont_exist_are_refused(self):
        with self.assertRaises(ValueError) as e:
            weir.check_data(single_frame(14), columns={"close": "nope"})
        self.assertIn("nope", str(e.exception))
        with self.assertRaises(ValueError):
            weir.check_data(panel_frame(14, n=3, T=40), columns={"volume": "vol"})

    def test_repeated_timestamps_anywhere(self):
        """W0930 in check_data: an unsorted index, a time column, and a long panel's duplicate pairs (which a
        backtest refuses: the report names them and checks the rest)."""
        df = single_frame(15)
        unsorted = pd.concat([df.iloc[:100], df.iloc[[10]], df.iloc[100:]]).iloc[::-1]
        rep = weir.check_data(unsorted)
        self.assertEqual(rep.codes, ["W0930", "W0937"])  # W0937: the rows also step back in time (0028 §11)
        self.assertEqual(rep["W0937"].count, len(unsorted) - 2)  # every row but the first and the one put out of place
        self.assertEqual(rep["W0930"].count, 1)
        self.assertIn(f"first at {df.index[10]}", rep["W0930"].summary)
        flat = pd.concat([df.iloc[:100], df.iloc[[10]], df.iloc[100:]]).reset_index(names="when")
        rep = weir.check_data(flat, columns={"time": "when"})
        self.assertEqual(rep.codes, ["W0930", "W0937"])
        self.assertEqual(rep["W0930"].rows.tolist(), [100])
        self.assertEqual(rep["W0937"].rows.tolist(), [100])
        self.assertIn("in `when`", rep["W0930"].summary)
        self.assertTrue(weir.check_data(flat).ok)  # no clock named, no index: nothing to compare
        p = panel_frame(16, n=4, T=60)
        bad = plant(pd.concat([p, p.iloc[[7, 20]]]), [3], DEFECTS["swapped high and low"][1])
        rep = weir.check_data(bad)
        self.assertEqual(rep.codes, ["W0930", "W0931"])
        self.assertEqual(rep["W0930"].rows.tolist(), [len(p), len(p) + 1])
        self.assertEqual(rep["W0931"].rows.tolist(), [3])
        first = min([7, 20], key=lambda r: (p.index[r][0], p.index[r][1]))
        self.assertIn(f"first at {p.index[first][1]!r} at {p.index[first][0]}", rep["W0930"].summary)
        pd.testing.assert_frame_equal(rep.rows("W0931"), bad.iloc[[3]])

    def test_check_data_details(self):
        """The facts count the input's rows (a long panel's duplicates too); a panel refuses columns={"time"};
        a missing timestamp is counted, not raised, and not compared; a RangeIndex names rows `row i`."""
        p = panel_frame(19, n=3, T=40)
        rep = weir.check_data(pd.concat([p, p.iloc[[5]]]))
        self.assertEqual(rep.facts["rows"], len(p) + 1)
        with self.assertRaises(ValueError):
            weir.check_data(p, columns={"time": "t"})
        df = single_frame(19)
        flat = pd.concat([df.iloc[:50], df.iloc[[10]], df.iloc[50:]]).reset_index(names="when")
        flat.loc[[3, 4], "when"] = pd.NaT
        rep = weir.check_data(flat, columns={"time": "when"})
        self.assertEqual(rep.codes, ["W0930", "W0937"])
        self.assertEqual(rep["W0930"].rows.tolist(), [50])
        self.assertEqual(rep["W0937"].rows.tolist(), [50])
        self.assertEqual(rep.facts["missing_times"], 2)
        self.assertIn("2 rows have no timestamp", repr(rep))
        bad = plant(df.reset_index(drop=True), [7], DEFECTS["a negative low"][1])
        self.assertIn("first at row 7", weir.check_data(bad)["W0933"].summary)
        _, msgs = recorded(crosser_one.backtest, bad)
        self.assertIn("first at row 7", next(m for m in msgs if m.startswith("W0933")))

    def test_explanations(self):
        for code in ("W0930", "W0931", "W0932", "W0933", "W0934"):
            self.assertIn(code, EXPLANATIONS)
            self.assertTrue(explain_error(code).startswith("Runtime warning"), code)


if __name__ == "__main__":
    unittest.main()
