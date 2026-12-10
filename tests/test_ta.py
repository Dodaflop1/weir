"""`weir.ta`, the indicator library (design 0019, phase 3; D8 to D12, §6.2 and §6.3).

Each indicator is checked against its references (D11):

1. **TradingView's own values**, exported from `tests/fixtures/ta/tradingview_reference.pine`
   on the fixed series. The CSV stays out of the repository (§8, answer 2): a
   maintainer exports it to `tests/fixtures/ta/tradingview_reference.csv` (or points
   `WEIR_TV_CSV` at it) and commits its SHA-256 in `tradingview_reference.csv.sha256`.
   Without it those tests skip.
2. **TA-Lib** (`pip install weir-signals[ta-test]`), where its definition is the same,
   exactly or after the warm-up. Without it those tests skip.
3. **Pine's reference manual, transcribed** (`ta_pine_reference.py`), on the fixed
   series and on 40 random ones, and with missing bars for the NaN rules.

The tolerance is 1e-9 relative (§6.3), or the export's last digit if that is coarser.
Then the guarantees: Rust == Python bit for bit, backtest == live, no lookahead, and
the frozen definitions (`tests/golden/ta/`, D10).
"""

import csv
import hashlib
import os
import sys
import unittest
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import ta_columns  # noqa: E402
import ta_fixture  # noqa: E402
import ta_golden_programs as goldens  # noqa: E402
import ta_pine_reference as pine  # noqa: E402
import weir  # noqa: E402
from weir import Bool, Price, Ratio, Time, WeirError, WeirWarning, signal, ta, timeframe  # noqa: E402

try:
    import talib
except ImportError:  # optional: pip install weir-signals[ta-test]
    talib = None

HAS_RUST = weir.engine() == "rust"
ENGINES = ("python", "rust") if HAS_RUST else ("python",)
RTOL = 1e-9

TV_CSV = os.environ.get("WEIR_TV_CSV") or os.path.join(ta_fixture.FIXTURES, "tradingview_reference.csv")
TV_HASH = os.path.join(ta_fixture.FIXTURES, "tradingview_reference.csv.sha256")


def close_enough(got, ref, rtol=RTOL, atol=0.0):
    """Rows where ``got`` and ``ref`` disagree: NaN in one only, or apart by more than
    ``rtol`` relative (or ``atol``, whichever is larger)."""
    got, ref = np.asarray(got, dtype=float), np.asarray(ref, dtype=float)
    nan_got, nan_ref = np.isnan(got), np.isnan(ref)
    both = ~nan_got & ~nan_ref
    diff = np.zeros(len(got))
    diff[both] = np.abs(got[both] - ref[both])
    with np.errstate(invalid="ignore"):
        inf_same = both & np.isinf(ref) & (got == ref)
    bad = (nan_got != nan_ref) | (both & ~inf_same & (diff > np.maximum(rtol * np.abs(ref), atol)))
    return np.flatnonzero(bad)


def same_bits(a, b) -> bool:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    return bool(np.all((np.isnan(a) & np.isnan(b)) | (a.view(np.int64) == b.view(np.int64))))


def random_series(seed, T=300):
    """OHLCV on a 0.01 grid, in three volatility regimes, as `ut_bot.py`'s `synthetic`."""
    rng = np.random.default_rng(seed)
    vol = np.repeat(rng.choice([0.002, 0.006, 0.015], T // 100 + 1), 100)[:T]
    c = np.round(100 * np.exp(np.cumsum(vol * rng.standard_normal(T))), 2)
    o = np.concatenate([[c[0]], c[:-1]])
    h = np.round(np.maximum(o, c) * (1 + np.abs(0.002 * rng.standard_normal(T))), 2)
    l = np.round(np.minimum(o, c) * (1 - np.abs(0.002 * rng.standard_normal(T))), 2)
    v = rng.integers(1_000, 50_000, T).astype(float)
    return {"open": o, "high": h, "low": l, "close": c, "volume": v}


def constant_windows(x, n):
    """Rows whose last ``n`` values are all equal."""
    return np.array([i >= n - 1 and np.all(x[i - n + 1:i + 1] == x[i]) for i in range(len(x))])


# Columns whose window is `n` bars of the close, for the constant-window rule below.
CCI_WINDOWS = {"cci_20": 20, "cci_10": 10}
# An absolute floor under the relative tolerance, for an indicator whose value crosses 0 by
# cancellation: the CCI's `x - sma(x)` is a few ulps of the price where x is at its mean, so
# 1e-9 of a CCI unit (CCI runs to about +-100) there.
ATOL = {"cci_20": 1e-9, "cci_10": 1e-9}


def compare_with_transcription(test, data, label):
    weir_cols = ta_columns.weir_columns(data)
    ref_cols = ta_columns.pine_columns(data)
    for name in ta_columns.NAMES:
        got, ref = weir_cols[name], ref_cols[name].copy()
        if name in CCI_WINDOWS:
            # On a window of equal closes the CCI is 0 / 0. Weir's mean is exact there, so
            # it is NaN; the manual's `sum + x[i] / y` mean is an ulp off, and its CCI is
            # +-66.67 (1 / 0.015). TradingView's export says which the built-in gives.
            flat = constant_windows(data["close"], CCI_WINDOWS[name])
            test.assertTrue(np.all(np.isnan(got[flat])), f"{label} {name}: constant windows")
            ref[flat] = np.nan
        bad = close_enough(got, ref, atol=ATOL.get(name, 0.0))
        with test.subTest(series=label, column=name):
            test.assertEqual(len(bad), 0, f"{label} {name}: rows {bad[:8]}: weir {got[bad[:4]]} pine {ref[bad[:4]]}")


class Fixture(unittest.TestCase):
    """The fixed series and the Pine script that embeds it (§6.3)."""

    def test_pine_script_is_rendered_from_the_series(self):
        with open(ta_fixture.PINE, encoding="utf-8") as f:
            committed = f.read()
        self.assertEqual(committed, ta_fixture.render_pine(),
                         "tradingview_reference.pine differs from what tests/ta_fixture.py renders")

    def test_series_has_what_the_references_need(self):
        d = ta_fixture.load_series()
        c, h, l, o = d["close"], d["high"], d["low"], d["open"]
        self.assertEqual(len(c), ta_fixture.N_BARS)
        self.assertTrue(np.all(c[:ta_fixture.FLAT_START] == c[0]), "flat start (RSI's 100)")
        a, b = ta_fixture.FLAT
        for x in (o, h, l, c):
            self.assertTrue(np.all(x[a:b] == c[a]), "a stretch of equal bars")
        self.assertGreater(o[ta_fixture.GAP_UP], h[ta_fixture.GAP_UP - 1], "gap up")
        self.assertLess(o[ta_fixture.GAP_DOWN], l[ta_fixture.GAP_DOWN - 1], "gap down")
        runs = np.flatnonzero(np.diff(c[b:]) == 0)
        self.assertGreaterEqual(len(runs), 10, "runs of equal closes")
        self.assertTrue(np.all(h >= np.maximum(o, c)) and np.all(l <= np.minimum(o, c)))

    def test_every_plotted_column_is_compared(self):
        special = {"bar", "pli_10_19", "pli_20_25", "median_10", "median_9", *ta_fixture.CHECKS}
        plotted = {title for title, _ in ta_fixture.COLUMNS}
        self.assertLessEqual(plotted - special, set(ta_columns.NAMES))
        self.assertLessEqual(set(ta_columns.GAP), plotted)
        self.assertLessEqual(len(plotted), 64, "Pine allows 64 plots")
        self.assertEqual(len(plotted), len(ta_fixture.COLUMNS), "plot titles are unique")


class PineTranscription(unittest.TestCase):
    """Reference 3: the manual's definitions, line for line (D11)."""

    def test_fixed_series(self):
        compare_with_transcription(self, ta_fixture.load_series(), "fixed")

    def test_random_series(self):
        for seed in range(40):
            compare_with_transcription(self, random_series(seed), f"seed {seed}")

    def test_rsi_flat_start_is_100(self):
        d = ta_fixture.load_series()
        rsi = ta_columns.weir_columns(d)["rsi_14"]
        self.assertTrue(np.all(np.isnan(rsi[:14])))
        self.assertEqual(rsi[14], 100.0)  # nothing fell (nothing rose either): down == 0 -> 100

    def test_warm_ups(self):
        """The first defined bar of each indicator, as its docstring states."""
        w = ta_columns.weir_columns(random_series(7))

        def first(name):
            return int(np.flatnonzero(~np.isnan(w[name]))[0])

        expected = {"sma_14": 13, "ema_14": 0, "rma_14": 13, "tr_true": 0, "tr_false": 1, "atr_14": 13,
                    "rsi_14": 14, "macd_12_26_9_hist": 0, "stdev_20": 19, "bb_20_2_upper": 19, "kc_20_2_tr_mid": 0,
                    "kc_20_2_tr_upper": 1, "stoch_14": 13, "stochkd_14_3_3_k": 15, "stochkd_14_3_3_d": 17,
                    "cci_20": 19, "wma_9": 8, "dmi_14_14_plus": 14, "dmi_14_14_adx": 27, "pnr_10_19": 9}
        for name, row in expected.items():
            self.assertEqual(first(name), row, name)

    def test_missing_bars(self):
        """NaN after the warm-up: Weir's averages give NaN on the bar and carry on (§3.5), which the
        transcription's `weir_na=True` reproduces; the windowed ones are NaN while the bar is in the window."""
        for seed in range(10):
            d = random_series(100 + seed)
            for k in d:
                d[k][[60, 61, 140, 220]] = np.nan
            d["close"][180] = np.nan
            h, l, c = d["high"], d["low"], d["close"]
            w = ta_columns.weir_columns(d)
            refs = {
                "ema_14": pine.ema(c, 14, True), "rma_14": pine.rma(c, 14, True), "rsi_14": pine.rsi(c, 14, True),
                "atr_14": pine.atr(h, l, c, 14, True), "sma_14": pine.sma(c, 14), "wma_9": pine.wma(c, 9),
                "stdev_20": pine.stdev(c, 20), "cci_20": pine.cci(c, 20), "stoch_14": pine.stoch(c, h, l, 14),
                "tr_true": pine.tr(h, l, c, True), "pnr_10_19": pine.percentile_nearest_rank(c, 10, 19),
            }
            for j, part in enumerate(("macd", "signal", "hist")):
                refs[f"macd_12_26_9_{part}"] = pine.macd(c, 12, 26, 9, True)[j]
            for j, part in enumerate(("mid", "upper", "lower")):
                refs[f"kc_20_2_tr_{part}"] = pine.kc(c, h, l, c, 20, 2, True, True)[j]
                refs[f"bb_20_2_{part}"] = pine.bb(c, 20, 2)[j]
            for j, part in enumerate(("plus", "minus", "adx")):
                refs[f"dmi_14_14_{part}"] = pine.dmi(h, l, c, 14, 14, True)[j]
            for name, ref in refs.items():
                bad = close_enough(w[name], ref, atol=ATOL.get(name, 0.0))
                with self.subTest(seed=seed, column=name):
                    self.assertEqual(len(bad), 0, f"{name}: rows {bad[:8]} weir {w[name][bad[:3]]} ref {ref[bad[:3]]}")
            # the manual itself restarts after a gap: Weir doesn't, and says so
            self.assertFalse(np.array_equal(np.isnan(w["rma_14"]), np.isnan(pine.rma(c, 14))))


def _read_tradingview_csv(path):
    """The export as {title: (values, decimals)}, bars 0 .. N - 1 by the `bar` column."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    cols = {title: j for j, title in enumerate(header)}
    missing = [t for t, _ in ta_fixture.COLUMNS if t not in cols]
    if missing:
        raise AssertionError(f"the export has no column {missing[:5]}: is it the weir-ta script's export?")
    by_bar = {}
    for r in body:
        cell = r[cols["bar"]].strip()
        if cell and cell.lower() != "nan":
            by_bar[int(round(float(cell)))] = r
    out = {}
    for title, _ in ta_fixture.COLUMNS:
        j = cols[title]
        vals, decimals = np.full(ta_fixture.N_BARS, np.nan), 0
        for i in range(ta_fixture.N_BARS):
            cell = by_bar[i][j].strip() if i in by_bar else ""
            if cell and cell.lower() not in ("nan", "na"):
                vals[i] = float(cell)
                if "." in cell and "e" not in cell.lower():
                    decimals = max(decimals, len(cell.split(".")[1]))
        out[title] = (vals, decimals)
    return out


@unittest.skipUnless(os.path.exists(TV_CSV), f"TradingView's export is not here ({os.path.relpath(TV_CSV)}): "
                                             "see tests/fixtures/ta/README.md to export it")
class TradingView(unittest.TestCase):
    """Reference 1: TradingView's exported values (§6.3)."""

    @classmethod
    def setUpClass(cls):
        cls.tv = _read_tradingview_csv(TV_CSV)
        cls.data = ta_fixture.load_series()

    def test_hash_is_recorded(self):
        with open(TV_CSV, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        self.assertTrue(os.path.exists(TV_HASH), f"commit the export's hash: echo {sha} > "
                                                 f"tests/fixtures/ta/tradingview_reference.csv.sha256")
        with open(TV_HASH, encoding="utf-8") as f:
            self.assertEqual(f.read().split()[0], sha, "this export is not the one whose hash is committed")

    def test_the_export_holds_our_series(self):
        for title, key in (("in_open", "open"), ("in_high", "high"), ("in_low", "low"), ("in_close", "close")):
            self.assertEqual(len(close_enough(self.tv[title][0], self.data[key], rtol=1e-12)), 0, title)

    def _tolerance(self, title):
        decimals = self.tv[title][1]
        return 0.5 * 10.0 ** -decimals if decimals else 0.0

    def test_every_indicator(self):
        weir_cols = ta_columns.weir_columns(self.data)
        failures = []
        for name in ta_columns.NAMES:
            if name not in self.tv or name in ta_columns.GAP:  # not plotted; the NaN rules are below
                continue
            ref = self.tv[name][0]
            bad = close_enough(weir_cols[name], ref, atol=max(self._tolerance(name), ATOL.get(name, 0.0)))
            if len(bad):
                failures.append(f"{name}: {len(bad)} rows, first {bad[:5]}: weir {weir_cols[name][bad[:3]]} "
                                f"tradingview {ref[bad[:3]]}")
        self.assertFalse(failures, "\n".join(failures))

    def test_nan_rule(self):
        """The gapped close (`gap_*`): which NaN rule TradingView's built-ins follow. Weir's
        (`weir`: NaN on the bar, the average carries on) must be among them, or we decide
        before merge (Pine's manual: `manual`; "na values are ignored": `skip`, `skip_hold`)."""
        rules = ta_columns.nan_rules(self.data)
        found, failures = {}, []
        for name, candidates in rules.items():
            tv = self.tv[name][0]
            found[name] = [rule for rule, vals in candidates.items()
                           if len(close_enough(vals, tv, atol=self._tolerance(name))) == 0]
            if "weir" not in found[name]:
                failures.append(f"{name}: TradingView follows {found[name] or 'none of the rules'}")
        print(f"\nNaN rules reproducing TradingView: {found}")
        self.assertFalse(failures, "\n".join(failures))

    def test_rsi_flat_start(self):
        """`ta.rsi` on the flat start: 100 by the RSI indicator's guard, which `weir.ta` follows;
        na by the manual's `pine_rsi` (0 / 0), in which case the library follows the built-in."""
        self.assertEqual(self.tv["rsi_14"][0][14], 100.0)

    def test_chart_bound_builtins_follow_their_definitions(self):
        """`ta.atr`, `ta.tr`, `ta.kc` and `ta.dmi` read the chart's own bars, so the script
        checks them there against the definitions `weir.ta` follows."""
        for title in ta_fixture.CHECKS:
            vals = self.tv[title][0]
            worst = np.nanmax(vals) if np.any(~np.isnan(vals)) else 0.0
            self.assertLessEqual(worst, max(RTOL, self._tolerance(title)), title)

    def test_percentile_linear_interpolation_mode(self):
        """D3: which existing interpolation reproduces `ta.percentile_linear_interpolation`
        (and `ta.median`). If none does, a new mode is an IR change: stop and ask."""
        from weir import rolling_quantile
        c = self.data["close"]
        cases = {"pli_10_19": (10, 0.19), "pli_20_25": (20, 0.25), "median_10": (10, 0.5), "median_9": (9, 0.5)}
        matches = {}
        for title, (n, q) in cases.items():
            matches[title] = []
            for mode in ("linear", "lower", "higher", "nearest", "midpoint", "nearest_rank"):
                @signal
                def quantile(close: Price) -> Price:
                    return rolling_quantile(close, n, q, interpolation=mode)
                got = quantile.backtest(close=c)
                if len(close_enough(got, self.tv[title][0], atol=self._tolerance(title))) == 0:
                    matches[title].append(mode)
        print(f"\nD3: modes reproducing TradingView: {matches}")
        self.assertTrue(all(matches.values()), f"no existing mode reproduces {matches}: a new mode needs an IR change")


@unittest.skipIf(talib is None, "TA-Lib is not installed (pip install weir-signals[ta-test])")
class TaLib(unittest.TestCase):
    """Reference 2: TA-Lib, where its definition is TradingView's (exactly, or after the warm-up)."""

    def _run(self, d, trange):
        from weir.ta.averages import seeded

        @signal
        def s(high: Price, low: Price, close: Price, talib_tr: Price):
            p, m, a = ta.dmi(high, low, close, 14, 14)
            line, sig, _ = ta.macd(close, 12, 26, 9)
            mid, up, lo = ta.bb(close, 20, 2.0)
            return {"sma": ta.sma(close, 14), "rsi": ta.rsi(close, 14), "wma": ta.wma(close, 9),
                    "stdev": ta.stdev(close, 20), "bb_mid": mid, "bb_up": up, "bb_lo": lo,
                    "cci": ta.cci(close, 20), "stoch": ta.stoch(close, high, low, 14), "tr": ta.tr(high, low, close, True),
                    "rma_of_talib_tr": ta.rma(talib_tr, 14), "sma_seeded_ema": seeded(close, 14, 2.0 / 15.0),
                    "plus": p, "minus": m, "adx": a, "macd": line, "signal": sig}
        return s.backtest(high=d["high"], low=d["low"], close=d["close"], talib_tr=trange)

    def test_against_talib(self):
        for seed in range(10):
            d = random_series(500 + seed, T=1200)
            h, l, c = d["high"], d["low"], d["close"]
            trange = talib.TRANGE(h, l, c)
            w = self._run(d, trange)
            up, mid, lo = talib.BBANDS(c, 20, 2.0, 2.0, 0)
            exact = {"sma": talib.SMA(c, 14), "rsi": talib.RSI(c, 14), "wma": talib.WMA(c, 9),
                     "stdev": talib.STDDEV(c, 20, 1.0), "bb_mid": mid, "bb_up": up, "bb_lo": lo,
                     "cci": talib.CCI(c, c, c, 20), "stoch": talib.STOCHF(h, l, c, 14, 1)[0],
                     # TA-Lib's ATR is the RMA of its own true range, which is NaN on the first bar
                     "rma_of_talib_tr": talib.ATR(h, l, c, 14),
                     # TA-Lib's EMA seeds with an SMA: the building block of `convention="talib"`
                     "sma_seeded_ema": talib.EMA(c, 14)}
            for name, ref in exact.items():
                with self.subTest(seed=seed, indicator=name):
                    bad = close_enough(w[name].to_numpy(), ref, atol=1e-9 if name == "cci" else 0.0)
                    self.assertEqual(len(bad), 0, f"{name}: rows {bad[:5]}")
            with self.subTest(seed=seed, indicator="tr"):  # TA-Lib's first bar is NaN, ta.tr(true)'s high - low
                self.assertEqual(len(close_enough(w["tr"].to_numpy()[1:], trange[1:])), 0)
                self.assertEqual(w["tr"].iloc[0], h[0] - l[0])
            # Seeded differently (TA-Lib starts DMI with Wilder's sums, MACD with SMA-seeded EMAs
            # aligned at `slow - 1`): the same values once the seeds have decayed.
            macd, signal_line, _ = talib.MACD(c, 12, 26, 9)
            late = {"plus": talib.PLUS_DI(h, l, c, 14), "minus": talib.MINUS_DI(h, l, c, 14),
                    "adx": talib.ADX(h, l, c, 14), "macd": macd, "signal": signal_line}
            for name, ref in late.items():
                with self.subTest(seed=seed, indicator=name):
                    bad = close_enough(w[name].to_numpy()[600:], ref[600:], atol=1e-12)
                    self.assertEqual(len(bad), 0, f"{name}: rows {600 + bad[:5]}")

    def test_rsi_flat_start_differs_as_documented(self):
        d = ta_fixture.load_series()
        ours = ta_columns.weir_columns(d)["rsi_14"]
        self.assertEqual(ours[14], 100.0)
        self.assertEqual(talib.RSI(d["close"], 14)[14], 50.0)  # TA-Lib's flat start (§1)


class Guarantees(unittest.TestCase):
    """Rust == Python, backtest == live and no lookahead, for every indicator (D12, §6.2)."""

    def _cases(self):
        yield "fixed", ta_fixture.load_series()
        gaps = goldens.data(True)
        yield "gaps", gaps
        for seed in range(3):
            yield f"seed {seed}", random_series(900 + seed, T=250)

    def test_rust_matches_python(self):
        if not HAS_RUST:
            self.skipTest("Rust engine not built")
        for label, d in self._cases():
            py, rs = ta_columns.weir_columns(d, "python"), ta_columns.weir_columns(d, "rust")
            for name in ta_columns.NAMES:
                with self.subTest(series=label, column=name):
                    self.assertTrue(same_bits(py[name], rs[name]))

    def test_backtest_equals_live(self):
        sig = ta_columns.ALL or ta_columns._build()
        names = list(sig.output_type)
        for label, d in self._cases():
            d = ta_columns._with_gap(d)
            cols = [d[n] for n, _ in sig.inputs]
            for engine in ENGINES:
                hist = sig.backtest(**{n: d[n] for n, _ in sig.inputs}, engine=engine).to_numpy().T
                live = sig.live(engine=engine)
                ticks = np.array([list(live.update(*row).values()) for row in zip(*cols)]).T
                warm = sig.live(engine=engine).warmup(**{n: d[n] for n, _ in sig.inputs}).to_numpy().T
                with self.subTest(series=label, engine=engine):
                    self.assertEqual(len(names), hist.shape[0])
                    self.assertTrue(same_bits(hist, ticks))
                    self.assertTrue(same_bits(hist, warm))

    def test_no_lookahead(self):
        """Future noise: replacing every bar after k changes no output up to k (prefix equality)."""
        sig = ta_columns.ALL or ta_columns._build()
        for seed in range(4):
            d = ta_columns._with_gap(random_series(950 + seed, T=200))
            rng = np.random.default_rng(seed)
            for k in (0, 1, 13, 14, 60, 150):
                noisy = {n: np.concatenate([v[:k + 1], rng.uniform(50, 150, len(v) - k - 1)]) for n, v in d.items()}
                for engine in ENGINES:
                    before = sig.backtest(**d, engine=engine).to_numpy()
                    after = sig.backtest(**noisy, engine=engine).to_numpy()
                    with self.subTest(seed=seed, k=k, engine=engine):
                        self.assertTrue(same_bits(before[:k + 1], after[:k + 1]))

    def test_library_adds_no_ops(self):
        """D13: an indicator expands into ordinary nodes. It saves as IR 7, or IR 14 when it uses an
        operator of design 0019 (`rolling_weighted`, `rolling_meandev`, `rolling_quantile`)."""
        for name, sig in goldens.PROGRAMS.items():
            header = goldens.frozen_ir(sig).splitlines()[0]
            with self.subTest(function=name):
                self.assertIn(header, ("weir-ir 7", "weir-ir 14"))


class Frozen(unittest.TestCase):
    """D10: every definition's saved program and outputs are golden files, never regenerated."""

    def test_every_function_is_frozen(self):
        public = {n for n in ta.__all__ if callable(getattr(ta, n)) and getattr(getattr(ta, n), "__wrapped_indicator__",
                                                                                     False)}
        self.assertEqual(public, set(goldens.PROGRAMS), "each ta function needs a golden program")
        for name in goldens.PROGRAMS:
            for path in goldens.paths(name):
                self.assertTrue(os.path.exists(path), f"missing {path}: run tests/ta_golden_programs.py --write")

    def test_signatures_are_unchanged(self):
        with open(goldens.SIGNATURES, encoding="utf-8") as f:
            self.assertEqual(goldens.signatures(), f.read(), "a ta function's signature or default changed (D10)")

    def test_saved_programs_are_unchanged(self):
        for name, sig in goldens.PROGRAMS.items():
            ir_path, _ = goldens.paths(name)
            with open(ir_path, encoding="utf-8") as f:
                with self.subTest(function=name):
                    self.assertEqual(goldens.frozen_ir(sig), f.read(),
                                     f"the definition of ta.{name} changed: give the new one a new convention (D10)")

    def test_outputs_are_unchanged(self):
        for name, sig in goldens.PROGRAMS.items():
            _, golden_path = goldens.paths(name)
            with open(golden_path, encoding="utf-8") as f:
                expected = f.read()
            for engine in ENGINES:
                with self.subTest(function=name, engine=engine):
                    self.assertEqual(goldens.golden_text(name, sig, engine), expected)


class Api(unittest.TestCase):
    """Conventions, W0920, `on=`, diagnostics at the caller's line, `explain()` (D8 to D10, §3.8)."""

    def test_unknown_convention_is_w0301(self):
        with self.assertRaises(WeirError) as e:
            @signal
            def s(close: Price) -> Ratio:
                return ta.rsi(close, 14, convention="talbi")
        self.assertEqual(e.exception.codes, ["W0301"])
        self.assertIn('"tradingview"', str(e.exception))
        self.assertIn("test_ta.py", str(e.exception))  # at the caller's line, not inside the library

    def test_bad_arguments_point_at_the_call(self):
        cases = [lambda c: ta.sma(c, 0), lambda c: ta.ema(c, "5min"), lambda c: ta.bb(c, 20, "2").mid,
                 lambda c: ta.bb(c, 20, 2, ma="hma").mid, lambda c: ta.tr(c, c, c, handle_na=1),
                 lambda c: ta.percentile_nearest_rank(c, 10, 120), lambda c: ta.stdev(c, 1, False)]
        for k, make in enumerate(cases):
            with self.subTest(case=k), self.assertRaises(WeirError) as e:
                @signal
                def s(close: Price):
                    return make(close)
            self.assertEqual(set(e.exception.codes), {"W0301"}, k)
            self.assertNotIn(os.sep + "ta" + os.sep, str(e.exception).split("\n")[1])

    def test_pines_keyword_names(self):
        """A line-for-line port can use Pine's parameter names (snake_case for its camelCase ones)."""
        d = random_series(4)

        @signal
        def named(high: Price, low: Price, close: Price):
            return {"sma": ta.sma(source=close, length=14), "macd": ta.macd(source=close, fastlen=12, slowlen=26,
                                                                            siglen=9).hist,
                    "bb": ta.bb(series=close, length=20, mult=2.0).upper, "stdev": ta.stdev(source=close, length=20,
                                                                                            biased=True),
                    "kc": ta.kc(high, low, close, length=20, mult=2.0, use_true_range=True, series=close).upper,
                    "tr": ta.tr(high, low, close, handle_na=True), "rsi": ta.rsi(source=close, length=14),
                    "dmi": ta.dmi(high, low, close, di_length=14, adx_smoothing=14).adx,
                    "stoch": ta.stoch(source=close, high=high, low=low, length=14),
                    "pnr": ta.percentile_nearest_rank(source=close, length=10, percentage=19)}

        @signal
        def positional(high: Price, low: Price, close: Price):
            return {"sma": ta.sma(close, 14), "macd": ta.macd(close, 12, 26, 9).hist, "bb": ta.bb(close, 20, 2.0).upper,
                    "stdev": ta.stdev(close, 20, True), "kc": ta.kc(high, low, close, 20, 2.0, True, close).upper,
                    "tr": ta.tr(high, low, close, True), "rsi": ta.rsi(close, 14), "dmi": ta.dmi(high, low, close, 14,
                                                                                                    14).adx,
                    "stoch": ta.stoch(close, high, low, 14), "pnr": ta.percentile_nearest_rank(close, 10, 19)}
        args = {k: d[k] for k in ("high", "low", "close")}
        self.assertTrue(same_bits(named.backtest(**args).to_numpy(), positional.backtest(**args).to_numpy()))

    def test_tr_defaults_to_pines_bare_ta_tr(self):
        d = random_series(5)

        @signal
        def s(high: Price, low: Price, close: Price):
            return {"bare": ta.tr(high, low, close), "false": ta.tr(high, low, close, False)}
        out = s.backtest(**{k: d[k] for k in ("high", "low", "close")})
        self.assertTrue(same_bits(out["bare"], out["false"]))
        self.assertTrue(np.isnan(out["bare"].iloc[0]))

    def test_bool_input_is_w0302(self):
        with self.assertRaises(WeirError) as e:
            @signal
            def s(close: Price, up: Bool) -> Ratio:
                return ta.rsi(up, 14)
        self.assertIn("W0302", e.exception.codes)

    def test_w0920_warns_and_keeps_the_output(self):
        @signal
        def before(close: Price) -> Ratio:
            return ta.rsi(close, 14)

        ta.SUPERSEDED[("rsi", "tradingview")] = ("tradingview-2", "a planted defect, for this test")
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                @signal
                def after(close: Price) -> Ratio:
                    return ta.rsi(close, 14)

                @signal
                def named(close: Price) -> Ratio:
                    return ta.rsi(close, 14, convention="tradingview")

                @signal
                def other(close: Price) -> Ratio:
                    return ta.cci(close, 20)
        finally:
            del ta.SUPERSEDED[("rsi", "tradingview")]
        msgs = [str(w.message) for w in caught if issubclass(w.category, WeirWarning)]
        self.assertEqual(len(msgs), 2, msgs)
        self.assertTrue(all(m.startswith("W0920") and 'convention="tradingview-2"' in m for m in msgs))
        self.assertTrue(all(w.filename == __file__ for w in caught if issubclass(w.category, WeirWarning)))
        c = random_series(1)["close"]
        self.assertTrue(same_bits(before.backtest(close=c), after.backtest(close=c)))
        self.assertIn("W0920", weir.explain_error("W0920"))

    def test_nothing_is_superseded_yet(self):
        self.assertEqual(ta.SUPERSEDED, {})
        self.assertEqual(set(ta.CONVENTIONS), {"tradingview"})

    def test_multi_output_unpacks_in_pines_order(self):
        @signal
        def s(high: Price, low: Price, close: Price):
            mid, upper, lower = ta.bb(close, 20, 2)
            bands = ta.bb(close, 20, 2)
            line, sig, hist = ta.macd(close)
            plus, minus, adx = ta.dmi(high, low, close)
            k, d = ta.stoch_kd(close, high, low)
            return {"upper": upper, "same": bands.upper, "hist": hist, "adx": adx, "d": d}
        r = s.backtest(**{k: v for k, v in random_series(2).items() if k in ("high", "low", "close")})
        self.assertTrue(same_bits(r["upper"], r["same"]))
        self.assertEqual(s.output_type["upper"], Price)
        self.assertEqual(s.output_type["adx"], Ratio)

    def test_units(self):
        @signal
        def s(high: Price, low: Price, close: Price):
            return {"rsi": ta.rsi(close, 14), "atr": ta.atr(high, low, close, 14), "cci": ta.cci(close),
                    "stoch": ta.stoch(close, high, low, 14), "wma": ta.wma(close, 9), "stdev": ta.stdev(close, 9)}
        self.assertEqual(s.output_type, {"rsi": Ratio, "atr": Price, "cci": Ratio, "stoch": Ratio, "wma": Price,
                                         "stdev": Price})

    def test_explain_names_the_library_version(self):
        @signal
        def s(close: Price) -> Ratio:
            return ta.rsi(close, 14) - ta.cci(close, 20)
        self.assertIn(f"weir.ta {ta.__version__}: cci (tradingview), rsi (tradingview)", s.explain())

        @signal
        def plain(close: Price) -> Price:
            return weir.ema(close, 14)
        self.assertNotIn("weir.ta", plain.explain())

    def test_on_a_timeframe(self):
        """`on=` passes the clock to every stateful op: a daily RSI steps once per completed day,
        and equals the RSI of the completed days' closes."""
        T = 24 * 60
        t = np.datetime64("2024-01-01T00:00:00") + np.arange(T).astype("timedelta64[h]")
        c = random_series(3, T=T)["close"]

        @signal
        def daily(t: Time, close: Price):
            day = timeframe("1D", bar="1h")
            return {"rsi": ta.rsi(day.last(close), 14, on=day), "closed": day.closed}
        out = daily.backtest(t=t, close=c)
        closes = c[23::24]
        ref = pine.rsi(closes, 14)
        rows = np.flatnonzero(out["closed"].to_numpy() == 1.0)
        self.assertEqual(len(rows), len(closes))
        self.assertEqual(len(close_enough(out["rsi"].to_numpy()[rows], ref)), 0)
        with self.assertRaises(WeirError) as e:
            @signal
            def bad(close: Price) -> Ratio:
                return ta.rsi(close, 14, on="week")
        self.assertEqual(e.exception.codes, ["W0211"])

    def test_from_weir_import_ta(self):
        self.assertIs(weir.ta, ta)
        self.assertNotIn("rsi", weir.__all__)  # the namespace doesn't gain the library's names
        for name in goldens.PROGRAMS:
            doc = getattr(ta, name).__doc__
            for line in ("**Convention:**", "**Warm-up:**", "**NaN:**", "**Reference test:**"):
                self.assertIn(line, doc, f"ta.{name}")


class PlantedBugs(unittest.TestCase):
    """§6.4's library bugs, each caught by a reference (they patch the library, then restore it)."""

    def _caught(self, module, name, replacement, check):
        original = getattr(module, name)
        setattr(module, name, replacement)
        ta_columns.ALL = None
        try:
            return not check()
        finally:
            setattr(module, name, original)
            ta_columns.ALL = None

    def _transcription_passes(self):
        d = ta_fixture.load_series()
        w, p = ta_columns.weir_columns(d), ta_columns.pine_columns(d)
        return all(len(close_enough(w[n], p[n], atol=ATOL.get(n, 0.0))) == 0 for n in ta_columns.NAMES
                   if n not in CCI_WINDOWS)

    def _goldens_pass(self):
        programs = goldens._programs()
        for name, sig in programs.items():
            ir_path, golden_path = goldens.paths(name)
            with open(ir_path, encoding="utf-8") as f:
                if goldens.frozen_ir(sig) != f.read():
                    return False
        return True

    def test_rma_seeded_with_the_first_value(self):
        from weir.ta import averages, bands, oscillators, trend
        original = averages.seeded

        def first_value_seed(x, n, alpha):  # the case study's `ema(x, 2n - 1)`
            return weir.ema(x, 2 * n - 1) if alpha == 1.0 / n else original(x, n, alpha)
        modules = (averages, bands, oscillators, trend)
        for mod in modules:
            mod.seeded = first_value_seed
        ta_columns.ALL = None
        try:
            self.assertFalse(self._transcription_passes())
            self.assertFalse(self._goldens_pass())
        finally:
            for mod in modules:
                mod.seeded = original
            ta_columns.ALL = None
        self.assertTrue(self._transcription_passes())
        self.assertTrue(self._goldens_pass())

    def test_bb_with_the_sample_std(self):
        from weir.ta import bands
        self.assertTrue(self._caught(bands, "biased_stdev", lambda x, n: weir.rolling_std(x, n),
                                     self._transcription_passes))

    def test_rsi_branches_swapped(self):
        from weir.ta import oscillators

        def swapped(up, down):
            return weir.where(up == 0.0, 0.0, weir.where(down == 0.0, 100.0, 100.0 - 100.0 / (1.0 + up / down)))
        self.assertTrue(self._caught(oscillators, "rsi_value", swapped, self._flat_start_is_100))

    def _flat_start_is_100(self):
        return ta_columns.weir_columns(ta_fixture.load_series())["rsi_14"][14] == 100.0

    def test_atr_without_the_first_bars_range(self):
        from weir.ta import bands
        original = bands.true_range
        self.assertTrue(self._caught(bands, "true_range",
                                     lambda h, l, c, handle_na: original(h, l, c, False),
                                     self._transcription_passes))

    def test_a_default_changed(self):
        """MACD's slow length 26 -> 27, CCI's length 20 -> 21, DMI's ADX smoothing 14 -> 20:
        the signatures golden and the programs called at their defaults both catch each."""
        for fn, defaults in ((ta.macd, (12, 27, 9)), (ta.cci, (21,)), (ta.dmi, (14, 20)),
                             (ta.stoch_kd, (14, 3, 3)), (ta.kc, (20, 2.5, True, None)), (ta.bb, (21, 2.0, "sma"))):
            inner = fn.__wrapped__
            saved = inner.__defaults__
            inner.__defaults__ = defaults
            try:
                with self.subTest(function=fn.__name__):
                    with open(goldens.SIGNATURES, encoding="utf-8") as f:
                        self.assertNotEqual(goldens.signatures(), f.read())
                    self.assertFalse(self._goldens_pass())
            finally:
                inner.__defaults__ = saved
        self.assertTrue(self._goldens_pass())

    def test_definition_edited_in_place(self):
        from weir.ta import oscillators
        self.assertTrue(self._caught(oscillators, "raw_stoch",
                                     lambda s, h, l, n: 100.0 * (s - weir.rolling_min(l, n))
                                     / (weir.rolling_max(h, n) - weir.rolling_min(l, n) + 0.0),
                                     self._goldens_pass))


if __name__ == "__main__":
    unittest.main()
