"""Design 0020, phase 5: back-adjusted futures prices (``BackAdjustedPrice``, §4.6 and D5).

``adjusted(close, method="difference")`` is ``close - G(t)``, ``G`` the sum of the gaps ``new - old`` of the rolls that
have taken effect. It is a price up to an offset, so its type is affine, as a timestamp's is: two subtract to a
``Price``, one shifts by a ``Price``, averages of it keep the offset, two compare; a ratio, a logarithm, a fixed level
(0 included) and the broker are refused (W0214, W0215).
"""

import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

os.environ["NO_COLOR"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import back_adjusted_golden_program as g  # noqa: E402
import weir  # noqa: E402
from test_adjusted import (D, H, N_RANDOM, T0, bars, caught, compile_error, flat_bars, lineno_of, quiet,  # noqa: E402
                           rows, run, table, ts, us_of)
import test_second_warmup as sw  # noqa: E402
from test_guarantees import same  # noqa: E402
from weir import (BackAdjustedPrice, Bool, Orders, Price, Ratio, Time, Volume, adjusted, as_traded, clip,  # noqa: E402
                  crossover, cs_rank, cummax, cumprod, cumsum, diff, ema, engine_py, exp, expanding_mean, expanding_std,
                  ffill, fillna, floor, isnan, lag, load_state, log, log_return, maximum, minimum, pct_change, retick,
                  rolling_corr, rolling_cov, rolling_kurt, rolling_max, rolling_mean, rolling_meandev, rolling_median,
                  rolling_min, rolling_quantile, rolling_rank, rolling_regression, rolling_skew, rolling_std,
                  rolling_sum, rolling_var, rolling_vwap, rolling_weighted, scan, sign, signal, sqrt, strategy, ta,
                  timeframe, units, valuewhen, vwap, where, zscore)
from weir import actions as wa  # noqa: E402
from weir.compiler import DIVIDENDS_IR_VERSION  # noqa: E402
from weir.units import BACK_ADJUSTED  # noqa: E402

NAN = float("nan")
RUST = weir.engine() == "rust"
ENGINES = ("python", "rust") if RUST else ("python",)


def back(x):
    return adjusted(x, method="difference")


def rolls(effective, gaps, **cols) -> pd.DataFrame:
    """The user's table: difference rolls."""
    return pd.DataFrame({"effective": [ts(e) for e in effective], "kind": "roll", "value": list(gaps),
                         "method": "difference", **cols})


def random_rolls(t, rng, n=None, instruments=None) -> pd.DataFrame:
    """Random difference rolls (dyadic gaps of both signs), some sharing a time, before the first row, after the last,
    in gaps, and announced before, at and after their effective time."""
    n = int(rng.integers(1, 9)) if n is None else n
    eff, ann = [], []
    for i in range(n):
        u = rng.random()
        e = (float(rng.choice(t)) if u < 0.4 else eff[-1] if u < 0.55 and eff else
             float(t[0] + float(rng.integers(-72, 24 * (len(t) + 3))) * H))
        v = rng.random()
        eff.append(e)
        ann.append(e if v < 0.4 else e - float(rng.integers(0, 240)) * H if v < 0.8 else e + float(rng.integers(1, 72)) * H)
    gaps = [float(rng.integers(-640, 641)) / 64 or 0.25 for _ in range(n)]
    extra = {} if instruments is None else {"instrument": [str(rng.choice(instruments)) for _ in range(n)]}
    return rolls(eff, gaps, announced=[ts(a) for a in ann], **extra)


def dyadic(df) -> pd.DataFrame:
    """Prices in 1/64ths: sums and differences of them are exact."""
    out = df.copy()
    for c in ("open", "close", "high", "low"):
        if c in out:
            out[c] = np.round(out[c] * 64) / 64
    return out


def oracle(t, acts) -> np.ndarray:
    """G on every row, from the table with no engine code: the gaps of the rolls effective after the first row, each
    from the first row at or after both its effective time and its announcement."""
    tb = table(acts)
    eff, known, gap = (np.asarray(tb[c], dtype=np.float64) for c in ("effective", "known_at", "gap"))
    return np.array([sum(x for e, k, x in zip(eff, known, gap) if t[0] < e <= u and k <= u) for u in t], dtype=float)


@signal
def offset(t: Time, close: Price) -> {"g": Price, "again": Price}:
    """G(t) itself: what ``as_traded`` adds back to a level held from the first row."""
    p = back(close)
    first = valuewhen(isnan(lag(close, 1)), p)
    return {"g": as_traded(first) - valuewhen(isnan(lag(close, 1)), close), "again": as_traded(p)}


MENU = {
    "move": lambda c, h, lo, v, n: back(c) - lag(back(c), 1),
    "trend": lambda c, h, lo, v, n: ema(back(c), n) - rolling_mean(back(c), n + 1),
    "cross": lambda c, h, lo, v, n: crossover(back(c), ema(back(c), n)),
    "z": lambda c, h, lo, v, n: zscore(back(c), n),
    "range": lambda c, h, lo, v, n: rolling_max(back(h), n) - rolling_min(back(lo), n),
    "atr": lambda c, h, lo, v, n: ta.atr(back(h), back(lo), back(c), n),
    "rsi": lambda c, h, lo, v, n: ta.rsi(back(c), n),
    "rma": lambda c, h, lo, v, n: as_traded(ta.rma(back(c), n)),
    "vwap": lambda c, h, lo, v, n: as_traded(rolling_vwap(back(c), v, n)),
    "stop": lambda c, h, lo, v, n: as_traded(rolling_min(back(lo), n)),
    "slope": lambda c, h, lo, v, n: rolling_regression(back(c), n).slope,
    "ret": lambda c, h, lo, v, n: diff(back(c), 1) / lag(c, 1),
    "shift": lambda c, h, lo, v, n: as_traded(back(c) + (h - lo)),
}
# exact whatever the offset on dyadic prices; the others agree to rounding
EXACT = {"move", "cross", "range", "atr", "stop", "ret", "shift"}


def program(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 6))
    pick = sorted(rng.choice(sorted(MENU), size=int(rng.integers(2, 6)), replace=False).tolist())

    def body(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> dict:
        return {k: MENU[k](close, high, low, volume, n) for k in pick}

    body.__name__ = f"back{seed}"
    return signal(body)


def case(seed):
    rng = np.random.default_rng(52_000 + seed)
    t = rows(int(rng.integers(15, 60)), rng)
    return rng, t, dyadic(bars(t, rng)), random_rolls(t, rng), program(seed)


# =====================================================================================================================
class HandCases(unittest.TestCase):
    """The old contract trades at 100, 101, 102; at row 3 the next one, 10 dearer, takes over."""

    t = T0 + np.arange(6) * D
    px = [100.0, 101.0, 102.0, 113.0, 114.0, 112.0]

    def go(self, sig, acts, px=None):
        df = pd.DataFrame({"close": self.px if px is None else px}, index=pd.DatetimeIndex([ts(u) for u in self.t]))
        out = [run(sig, df, acts, engine=e) for e in ENGINES]
        for o in out[1:]:
            self.assertTrue(same(o, out[0]))
        return out[0]

    def test_a_roll_is_no_move(self):
        @signal
        def f(t: Time, close: Price) -> {"raw": Price, "move": Price, "top": Price}:
            p = back(close)
            return {"raw": close - lag(close, 1), "move": p - lag(p, 1), "top": as_traded(rolling_max(p, 3))}
        got = self.go(f, rolls([self.t[3]], [10.0]))
        self.assertEqual(got[1:, 0].tolist(), [1.0, 1.0, 11.0, 1.0, -2.0])
        self.assertEqual(got[1:, 1].tolist(), [1.0, 1.0, 1.0, 1.0, -2.0])
        # the highest of three closes, in the contract trading on the row: on row 3, max(101, 102, 103) + 10
        self.assertEqual(got[2:, 2].tolist(), [102.0, 113.0, 114.0, 114.0])

    def test_the_offset(self):
        t = self.t
        cases = [
            ([t[3]], [10.0], None, [0, 0, 0, 10, 10, 10]),
            ([t[3] - 6 * H], [-2.5], None, [0, 0, 0, -2.5, -2.5, -2.5]),  # effective between two rows
            ([t[2], t[2], t[4]], [1.0, 0.5, -3.0], None, [0, 0, 1.5, 1.5, -1.5, -1.5]),  # two on a row
            ([t[0], t[0] - D], [7.0, 8.0], None, [0] * 6),  # before the data: its first row is after them
            ([t[0] - D], [8.0], [t[2]], [0] * 6),  # and whenever it is announced
            ([t[2]], [4.0], [t[3] + H], [0, 0, 0, 0, 4, 4]),  # announced late: applied when known, not before
            ([t[4]], [4.0], [t[1]], [0, 0, 0, 0, 4, 4]),  # announced early: applied when effective
            ([t[5] + D], [4.0], None, [0] * 6),
        ]
        for eff, gaps, ann, want in cases:
            with self.subTest(eff=eff, ann=ann):
                acts = rolls(eff, gaps, **({} if ann is None else {"announced": [ts(a) for a in ann]}))
                got = self.go(offset, acts)
                self.assertEqual(got[:, 0].tolist(), [float(w) for w in want])
                self.assertEqual(got[:, 1].tolist(), self.px)

    def test_a_negative_series(self):
        """The reason for the type: an offset above the price makes the series negative, where a ratio flips sign."""
        @signal
        def f(t: Time, close: Price) -> {"move": Price, "up": Bool}:
            p = back(close)
            return {"move": p - lag(p, 1), "up": p > lag(p, 1)}
        got = self.go(f, rolls([self.t[3]], [200.0]), px=[1.0, 2.0, 1.5, 202.0, 201.0, 203.0])
        self.assertEqual(got[1:, 0].tolist(), [1.0, -0.5, 0.5, -1.0, 2.0])
        self.assertEqual(got[1:, 1].tolist(), [1.0, 0.0, 1.0, 0.0, 1.0])

    def test_an_empty_table_changes_nothing(self):
        for empty in (rolls([], []), rolls([], []).drop(columns="method"), table(rolls([], []))):
            self.assertEqual(self.go(offset, empty)[:, 0].tolist(), [0.0] * 6)

    def test_a_ticked_price(self):
        @signal
        def f(t: Time, close: Price(tick=0.25)) -> {"move": Price, "lvl": Price}:
            p = back(close)
            return {"move": p - lag(p, 1), "lvl": as_traded(p + (close - lag(close, 1)))}
        got = self.go(f, rolls([self.t[3]], [10.25]))
        self.assertEqual(got[1:, 0].tolist(), [1.0, 1.0, 0.75, 1.0, -2.0])
        self.assertEqual(got[1:, 1].tolist(), [102.0, 103.0, 124.0, 115.0, 110.0])


# =====================================================================================================================
class Algebra(unittest.TestCase):
    P = BACK_ADJUSTED

    def types(self, make):
        """The type of ``make``'s value over a derived and over a vendor's back-adjusted price: the same rule."""
        seen = []

        @signal
        def derived(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> Bool:
            seen.append(make(back(close), back(high), back(low), close, volume).ty)
            return close > lag(close, 1)

        @signal
        def vendor(t: Time, raw: Price, close: BackAdjustedPrice, high: BackAdjustedPrice, low: BackAdjustedPrice,
                   volume: Volume) -> Bool:
            seen.append(make(close, high, low, raw, volume).ty)
            return raw > lag(raw, 1)
        self.assertEqual(BackAdjustedPrice.name, "back-adjusted price (as supplied)")
        self.assertEqual(self.P if seen[1] == BackAdjustedPrice else seen[1], seen[0])
        return seen[0]

    def test_names(self):
        self.assertEqual(BACK_ADJUSTED.name, "back-adjusted price")
        self.assertNotEqual(BACK_ADJUSTED, BackAdjustedPrice)
        self.assertTrue(BACK_ADJUSTED.adjusted and BACK_ADJUSTED.is_point and not BACK_ADJUSTED.is_num)
        self.assertEqual((BACK_ADJUSTED.vendor, BackAdjustedPrice.vendor), (False, True))
        self.assertEqual(BackAdjustedPrice.unadjusted(), Price)

    def test_what_keeps_the_offset(self):
        for name, make in {
            "shift up": lambda p, h, lo, c, v: p + (c - lag(c, 1)),
            "shift up, price first": lambda p, h, lo, c, v: (c - lag(c, 1)) + p,
            "shift down": lambda p, h, lo, c, v: p - (h - lo),
            "midpoint": lambda p, h, lo, c, v: lo + (h - lo) / 2,
            "lag": lambda p, h, lo, c, v: lag(p, 3),
            "ema": lambda p, h, lo, c, v: ema(p, 5),
            "ema in time": lambda p, h, lo, c, v: ema(p, halflife="2D"),
            "ewm": lambda p, h, lo, c, v: p.ewm(span=5).mean(),
            "mean": lambda p, h, lo, c, v: rolling_mean(p, 5),
            "mean in time": lambda p, h, lo, c, v: rolling_mean(p, "5D"),
            "expanding mean": lambda p, h, lo, c, v: expanding_mean(p),
            "vwap": lambda p, h, lo, c, v: vwap(p, v),
            "rolling vwap": lambda p, h, lo, c, v: rolling_vwap(p, v, 5),
            "max": lambda p, h, lo, c, v: rolling_max(p, 5), "cummax": lambda p, h, lo, c, v: cummax(p),
            "median": lambda p, h, lo, c, v: rolling_median(p, 5),
            "quantile": lambda p, h, lo, c, v: rolling_quantile(p, 5, 0.3),
            "minimum": lambda p, h, lo, c, v: minimum(p, h), "clip": lambda p, h, lo, c, v: clip(p, lo, h),
            "where": lambda p, h, lo, c, v: where(p > h, p, lo), "where nan": lambda p, h, lo, c, v: where(p > h, p),
            "maximum inf": lambda p, h, lo, c, v: maximum(p, -math.inf),
            "ffill": lambda p, h, lo, c, v: ffill(p), "fillna": lambda p, h, lo, c, v: fillna(p, lag(p, 1)),
            "valuewhen": lambda p, h, lo, c, v: valuewhen(p > lo, p),
            "weights that sum to 1": lambda p, h, lo, c, v: rolling_weighted(p, [1 / 6, 2 / 6, 3 / 6]),
            "fitted": lambda p, h, lo, c, v: rolling_regression(p, 5).fitted,
            "intercept": lambda p, h, lo, c, v: rolling_regression(p, 5).intercept,
            "timeframe": lambda p, h, lo, c, v: timeframe("1W", bar="1D").last(p),
            "timeframe so far": lambda p, h, lo, c, v: timeframe("1W", bar="1D").so_far.max(p),
            "scan": lambda p, h, lo, c, v: scan(NAN, lambda s: where(isnan(s), p, maximum(s, p)), unit=p.ty),
        }.items():
            with self.subTest(op=name):
                self.assertEqual(self.types(make), self.P)

    def test_what_drops_it(self):
        for name, (make, want) in {
            "difference": (lambda p, h, lo, c, v: p - h, Price),
            "diff": (lambda p, h, lo, c, v: diff(p, 2), Price),
            "comparison": (lambda p, h, lo, c, v: p >= h, Bool),
            "crossover": (lambda p, h, lo, c, v: crossover(p, ema(p, 5)), Bool),
            "isnan": (lambda p, h, lo, c, v: isnan(p), Bool),
            "std": (lambda p, h, lo, c, v: rolling_std(p, 5), Price),
            "std in time": (lambda p, h, lo, c, v: rolling_std(p, "5D"), Price),
            "var": (lambda p, h, lo, c, v: rolling_var(p, 5), Price * Price),
            "expanding std": (lambda p, h, lo, c, v: expanding_std(p), Price),
            "meandev": (lambda p, h, lo, c, v: rolling_meandev(p, 5), Price),
            "zscore": (lambda p, h, lo, c, v: zscore(p, 5), Ratio),
            "rank": (lambda p, h, lo, c, v: rolling_rank(p, 5), Ratio),
            "corr": (lambda p, h, lo, c, v: rolling_corr(p, h, 5), Ratio),
            "cov": (lambda p, h, lo, c, v: rolling_cov(p, h, 5), Price * Price),
            "skew": (lambda p, h, lo, c, v: rolling_skew(p, 5), Ratio),
            "kurt": (lambda p, h, lo, c, v: rolling_kurt(p, 5), Ratio),
            "slope": (lambda p, h, lo, c, v: rolling_regression(p, 5).slope, Price),
            "residual": (lambda p, h, lo, c, v: rolling_regression(p, 5).residual, Price),
            "weights that sum to 0": (lambda p, h, lo, c, v: rolling_weighted(p, [-0.5, -0.5, 1.0]), Price),
            "timeframe count": (lambda p, h, lo, c, v: timeframe("1W", bar="1D").count(p), Ratio),
        }.items():
            with self.subTest(op=name):
                self.assertEqual(self.types(make), want)

    def test_what_is_refused(self):
        for name, (make, message) in {
            "ratio": (lambda p, h, lo, c, v: p / h, "cannot use `/`"),
            "pct_change": (lambda p, h, lo, c, v: pct_change(p), "`pct_change`"),
            "log_return": (lambda p, h, lo, c, v: log_return(p), "`log_return`"),
            "log": (lambda p, h, lo, c, v: log(p), "`log`"), "exp": (lambda p, h, lo, c, v: exp(p), "`exp`"),
            "sum": (lambda p, h, lo, c, v: p + h, "cannot use `+`"),
            "times 2": (lambda p, h, lo, c, v: p * 2, "cannot use `*`"),
            "half": (lambda p, h, lo, c, v: p / 2, "cannot use `/`"),
            "inverse": (lambda p, h, lo, c, v: 1 / p, "cannot use `/`"),
            "notional": (lambda p, h, lo, c, v: p * v, "cannot use `*`"),
            "price minus point": (lambda p, h, lo, c, v: c - p, "cannot use `-`"),
            "times a price": (lambda p, h, lo, c, v: c * p, "cannot use `*`"),
            "over a price": (lambda p, h, lo, c, v: p / c, "cannot use `/`"),
            "plus a volume": (lambda p, h, lo, c, v: p + v, "cannot use `+`"),
            "mod": (lambda p, h, lo, c, v: p % h, "cannot use `%`"),
            "negated": (lambda p, h, lo, c, v: -p, "`-`"), "abs": (lambda p, h, lo, c, v: abs(p), "`abs`"),
            "square": (lambda p, h, lo, c, v: p ** 2, "`**`"), "sqrt": (lambda p, h, lo, c, v: sqrt(p), "`sqrt`"),
            "sign": (lambda p, h, lo, c, v: sign(p), "`sign`"), "floor": (lambda p, h, lo, c, v: floor(p), "`floor`"),
            "round": (lambda p, h, lo, c, v: round(p, 2), "`round`"),
            "cumsum": (lambda p, h, lo, c, v: cumsum(p), "`cumsum`"),
            "cumprod": (lambda p, h, lo, c, v: cumprod(p), "`cumprod`"),
            "rolling sum": (lambda p, h, lo, c, v: rolling_sum(p, 3), "`rolling_sum`"),
            "weights that sum to 2": (lambda p, h, lo, c, v: rolling_weighted(p, [1, 1]), "weights that sum to 2"),
            "timeframe sum": (lambda p, h, lo, c, v: timeframe("1W", bar="1D").sum(p), "`sum`"),
            "regression x": (lambda p, h, lo, c, v: rolling_regression(h - lo, 5, x=p).slope, "`x=`"),
            "a raw price": (lambda p, h, lo, c, v: p > c, "cannot compare"),
            "maximum with a raw price": (lambda p, h, lo, c, v: maximum(p, c), "cannot use `maximum`"),
            "where with a raw price": (lambda p, h, lo, c, v: where(p > h, p, c), "cannot choose between"),
            "across instruments": (lambda p, h, lo, c, v: cs_rank(p), "`cs_rank`"),
            "a level": (lambda p, h, lo, c, v: p > 5000, "the fixed level `5000"),
            "a level first": (lambda p, h, lo, c, v: 5000 < p, "the fixed level `5000"),
            "zero is a level": (lambda p, h, lo, c, v: p > 0, "the fixed level `0"),
            "plus a number": (lambda p, h, lo, c, v: p + 1.5, "the fixed level `1.5`"),
            "minus a number": (lambda p, h, lo, c, v: p - 1.5, "the fixed level `1.5`"),
            "fillna": (lambda p, h, lo, c, v: fillna(p, 0.0), "the fixed level `0"),
            "a scan from 0": (lambda p, h, lo, c, v: scan(0.0, lambda s: maximum(s, p), unit=p.ty), "the fixed level `0"),
            "a scan's step": (lambda p, h, lo, c, v: scan(NAN, lambda s: 1.0, unit=p.ty), "the fixed level `1"),
        }.items():
            for vendor in (False, True):
                with self.subTest(op=name, vendor=vendor):
                    self.assertRefused(make, vendor, message)

    def assertRefused(self, make, vendor, message, code="W0214"):
        def build():
            if vendor:
                @signal
                def f(t: Time, raw: Price, close: BackAdjustedPrice, high: BackAdjustedPrice, low: BackAdjustedPrice,
                      volume: Volume) -> Bool:
                    return isnan(make(close, high, low, raw, volume))
            else:
                @signal
                def f(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> Bool:
                    return isnan(make(back(close), back(high), back(low), close, volume))
        d = compile_error(self, build, code, message=message)
        self.assertEqual(os.path.basename(d.loc.filename), os.path.basename(__file__))

    def test_the_spans_and_messages(self):
        def ratio():
            @signal
            def f(t: Time, close: Price) -> Ratio:
                p = back(close)
                return p / lag(p, 1) - 1  # the return
        compile_error(self, ratio, "W0214", line=lineno_of(ratio, "# the return"), help="adjusted(close)",
                      message="cannot use `/` on `back-adjusted price` and `back-adjusted price`: the result depends "
                              "on the unknown offset")

        def vendor():
            @signal
            def f(close: BackAdjustedPrice) -> Bool:
                return close > 5000
        d = compile_error(self, vendor, "W0214", message="lookahead bias: `back-adjusted price (as supplied)` "
                                                         "compared with the fixed level `5000`")
        self.assertIn("later rolls", d.label)

        def both():
            @signal
            def f(t: Time, close: Price, vc: BackAdjustedPrice) -> Bool:
                return back(close) > vc
        compile_error(self, both, "W0214", message="they carry different adjustments")

    def test_ta(self):
        """Every ``weir.ta`` function compiles on back-adjusted prices: an average is again one, a spread is a price,
        an oscillator a ratio."""
        P, calls = self.P, {
            "sma": (lambda p, h, lo: ta.sma(p, 10), {self.P}), "ema": (lambda p, h, lo: ta.ema(p, 10), {self.P}),
            "rma": (lambda p, h, lo: ta.rma(p, 10), {self.P}), "wma": (lambda p, h, lo: ta.wma(p, 10), {self.P}),
            "tr": (lambda p, h, lo: ta.tr(h, lo, p), {Price}), "atr": (lambda p, h, lo: ta.atr(h, lo, p, 14), {Price}),
            "stdev": (lambda p, h, lo: ta.stdev(p, 20), {Price}), "bb": (lambda p, h, lo: ta.bb(p, 20, 2.0), {self.P}),
            "kc": (lambda p, h, lo: ta.kc(h, lo, p, 20, 2.0), {self.P}), "rsi": (lambda p, h, lo: ta.rsi(p, 14), {Ratio}),
            "macd": (lambda p, h, lo: ta.macd(p, 12, 26, 9), {Price}),
            "stoch": (lambda p, h, lo: ta.stoch(p, h, lo, 14), {Ratio}),
            "stoch_kd": (lambda p, h, lo: ta.stoch_kd(p, h, lo, 14, 1, 3), {Ratio}),
            "cci": (lambda p, h, lo: ta.cci(p, 20), {Ratio}), "dmi": (lambda p, h, lo: ta.dmi(h, lo, p, 14, 14), {Ratio}),
            "percentile_nearest_rank": (lambda p, h, lo: ta.percentile_nearest_rank(p, 20, 50), {self.P}),
        }
        fns = [n for n in ta.__all__ if callable(getattr(ta, n)) and n[0].islower()]
        self.assertEqual(sorted(calls), sorted(fns))  # a new `weir.ta` function needs a case here
        rng = np.random.default_rng(5)
        t = rows(80, rng)
        df = bars(t, rng)
        acts = random_rolls(t, rng, 5)
        for name, (make, want) in calls.items():
            with self.subTest(fn=name):
                got = set()

                def body(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> dict:
                    out = make(back(close), back(high), back(low))
                    parts = out._asdict() if hasattr(out, "_asdict") else {"value": out}
                    got.update(v.ty for v in parts.values())
                    return {k: as_traded(v) if v.ty == P else v for k, v in parts.items()}
                s = signal(body)
                self.assertEqual(got, want)
                outs = [run(s, df, acts, engine=e) for e in ENGINES]
                self.assertTrue(all(same(o, outs[0]) for o in outs))
                self.assertTrue(np.isfinite(outs[0][-20:]).all())

    def test_ta_rma_is_the_raw_average_without_rolls(self):
        @signal
        def f(t: Time, close: Price) -> {"back": Price, "raw": Price}:
            return {"back": as_traded(ta.rma(back(close), 7)), "raw": ta.rma(close, 7)}
        rng = np.random.default_rng(6)
        df = bars(rows(60, rng), rng)
        df.iloc[[0, 20, 33], 0] = NAN
        out = run(f, df[["close"]], rolls([], []))
        np.testing.assert_allclose(out[:, 0], out[:, 1], rtol=1e-13)


class Misuse(unittest.TestCase):
    def signal_error(self, make, code, message, **kw):
        def build():
            @signal
            def f(t: Time, close: Price, volume: Volume) -> Bool:
                return isnan(make(close, volume))
        return compile_error(self, build, code, message=message, **kw)

    def test_the_constructor(self):
        self.signal_error(lambda c, v: adjusted(v, method="difference"), "W0216", "of a volume")
        self.signal_error(lambda c, v: adjusted(c, dividends=True, method="difference"), "W0216", "`dividends=True`")
        self.signal_error(lambda c, v: adjusted(c, method="panama"), "W0216", "\"ratio\" or \"difference\"")
        self.signal_error(lambda c, v: adjusted(c, method=["difference"]), "W0216", "\"ratio\" or \"difference\"")
        self.signal_error(lambda c, v: back(back(c)), "W0216", "already adjusted")
        self.signal_error(lambda c, v: back(c / lag(c, 1)), "W0216", "takes a raw price or volume")
        self.signal_error(lambda c, v: (adjusted(c) / lag(adjusted(c), 1)) * (back(c) - lag(back(c), 1)), "W0216",
                          "by ratio or by difference, not both")
        self.signal_error(lambda c, v: (back(c) - lag(back(c), 1)) * adjusted(v), "W0216", "not both")

    def test_ratio_is_the_default(self):
        @signal
        def f(t: Time, close: Price) -> Ratio:
            return adjusted(close, method="ratio") / lag(adjusted(close), 1)
        self.assertTrue(f.saved_ir().startswith("weir-ir 18\n"))
        self.assertIn(" fields 4\n", f.saved_ir())

    def test_the_broker_refuses_it(self):
        def order(orders):
            def build():
                @strategy
                def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
                    return orders(back(close), back(low))
            return build
        for what, orders in {
            "`stop`": lambda p, lo: Orders(entry=1.0, stop=rolling_min(lo, 3)),
            "`target`": lambda p, lo: Orders(entry=1.0, target=p),
            "`limit(...)`": lambda p, lo: Orders(entry=1.0, entry_type=weir.limit(p)),
        }.items():
            with self.subTest(field=what):
                compile_error(self, order(orders), "W0215", message="is a `back-adjusted price`", help="as_traded(x)")

        @strategy
        def fine(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            p = back(close)
            return Orders(entry=where(p > ema(p, 5), 1.0, 0.0), stop=as_traded(rolling_min(back(low), 3)))
        self.assertTrue(fine.splits and fine.ir.gaps)

        def inputs():
            @strategy
            def s(open: Price, high: Price, low: Price, close: BackAdjustedPrice) -> Orders:
                return Orders(entry=1.0)
        compile_error(self, inputs, "W0215", message="input `close` is a `back-adjusted price (as supplied)`")

    def test_outputs_retick_ticks_and_as_traded(self):
        def output():
            @signal
            def f(t: Time, close: Price) -> Price:
                return ema(back(close), 20)
        compile_error(self, output, "W0215", message="a signal's output is a `back-adjusted price`", help="as_traded(x)")
        self.signal_error(lambda c, v: retick(back(c), 0.25, rounding="nearest"), "W0215", "`retick`")

        def ticked():
            @signal
            def f(close: BackAdjustedPrice(tick=0.25)) -> Bool:
                return close > lag(close, 1)
        compile_error(self, ticked, "W0215", message="can't have a tick")

        def vendor():
            @signal
            def f(t: Time, close: BackAdjustedPrice) -> Price:
                return as_traded(close)
        compile_error(self, vendor, "W0215", message="Weir doesn't know the factors", help="method=\"difference\"")

    def test_a_futures_chain_adjusts_by_ratio(self):
        import futures_golden_program as fg

        def build():
            @signal(futures=fg.FUT)
            def f(t: Time, open: Price, high: Price, low: Price, close: Price) -> Bool:
                p = back(close)
                return p > lag(p, 1)
        compile_error(self, build, "W0216", message="trades a futures chain")


# =====================================================================================================================
class TheOffset(unittest.TestCase):
    """The kernel against an oracle with no engine code, what may not depend on the offset, and planted bugs."""

    def wrong(self, n=N_RANDOM) -> int:
        bad = 0
        for seed in range(n):
            _, t, df, acts, _ = case(seed)
            got = run(offset, df[["close"]], acts, engine="python")
            bad += not same(got[:, 0], oracle(t, acts))
        return bad

    def test_against_the_oracle(self):
        self.assertEqual(self.wrong(), 0)

    def test_planted_kernels_are_caught(self):
        real = engine_py.AdjustState.settle

        def sign_flipped(st, t):
            g0 = st.g
            real(st, t)
            st.g = g0 - (st.g - g0)

        def applied_when_visible(st, t):
            real(st, math.inf)

        def no_anchor(st, t):
            real(st, t)
            st.first = -math.inf

        def last_one_only(st, t):
            before, g0 = [a for a in st.pending if a[0] <= t and a[0] > st.first], st.g
            real(st, t)
            if before:
                st.g = g0 + before[-1][4]
        for bug in (sign_flipped, applied_when_visible, no_anchor, last_one_only):
            with self.subTest(bug=bug.__name__), mock.patch.object(engine_py.AdjustState, "settle", bug):
                self.assertGreater(self.wrong(), 0)

    def test_the_answer_does_not_depend_on_where_the_data_starts(self):
        """The same rows from a later start (another anchor, so another offset): what has no memory of the rows left
        out is the same, to the bit where the arithmetic is exact."""
        def f(t: Time, close: Price, high: Price, low: Price, volume: Volume) -> dict:
            return {k: MENU[k](close, high, low, volume, 4) for k in ("move", "range", "stop", "ret", "vwap", "z")}
        f = signal(f)
        shifted = 0
        for seed in range(N_RANDOM):
            _, t, df, acts, _ = case(seed)
            k = len(df) // 2
            whole, late = run(f, df, acts)[k + 8:], run(f, df.iloc[k:], acts)[8:]
            self.assertTrue(same(whole[:, :4], late[:, :4]), seed)
            np.testing.assert_allclose(whole[:, 4:], late[:, 4:], rtol=1e-9, atol=1e-9)
            shifted += oracle(t, acts)[k] != 0.0
        self.assertGreater(shifted, 5)

    def test_a_vendor_series_and_the_derived_one_agree(self):
        """A vendor's Panama series is the derived one plus a constant: every allowed value is the same."""
        def on(p, h, lo, v):
            return {"move": p - lag(p, 1), "above": p > ema(p, 4), "range": rolling_max(h, 4) - rolling_min(lo, 4),
                    "atr": ta.atr(h, lo, p, 4), "std": rolling_std(p, 5), "macd": ta.macd(p, 3, 6, 4).hist,
                    "gap": p - rolling_vwap(p, v, 4)}

        @signal
        def derived(t: Time, close: Price, high: Price, low: Price, volume: Volume):
            return on(back(close), back(high), back(low), volume)

        @signal
        def supplied(t: Time, close: BackAdjustedPrice, high: BackAdjustedPrice, low: BackAdjustedPrice, volume: Volume):
            return on(close, high, low, volume)
        for seed in range(N_RANDOM // 2):
            _, t, df, acts, _ = case(seed)
            acts = acts.drop(columns="announced")  # a vendor applies every roll at its effective time
            shift = oracle(t, acts)
            vendor = df.copy()
            for c in ("close", "high", "low"):
                vendor[c] = df[c] - shift + shift[-1]
            with quiet():
                b = supplied.backtest(vendor).to_numpy(dtype=np.float64)
            np.testing.assert_allclose(run(derived, df, acts), b, rtol=1e-8, atol=1e-8, err_msg=str(seed))


class Causality(unittest.TestCase):
    def test_later_rolls_change_nothing_before(self):
        moved = 0
        for seed in range(N_RANDOM):
            rng, t, df, acts, sig = case(seed)
            k = int(rng.integers(3, len(t)))
            whole = run(sig, df, acts)
            known = np.asarray(table(acts)["known_at"], dtype=np.float64)
            before = run(sig, df, acts[known < t[k]].reset_index(drop=True))
            self.assertTrue(same(whole[:k], before[:k]), seed)
            moved += not same(whole[k:], before[k:])
            cut = df.copy()
            cut.iloc[k:] *= 2.0
            self.assertTrue(same(run(sig, cut, acts)[:k], whole[:k]), seed)
        self.assertGreater(moved, 3)

    def test_the_vendor_series_leaks_and_weir_does_not(self):
        """The planted lookahead of D5: a vendor's back-adjusted closes typed as ``Price``. The same day's answer to a
        fixed level, and its return, change with a roll after it; typed honestly neither compiles; what does compile
        gives the same answer on both downloads."""
        rng = np.random.default_rng(83)
        n, k = 400, 300
        t = T0 + np.arange(n) * D
        close = np.round((100 + np.cumsum(rng.normal(0, 1, n))) * 64) / 64
        idx = pd.DatetimeIndex([ts(u) for u in t])
        first, later = (pd.DataFrame({"close": close + c}, index=idx).iloc[:k] for c in (0.0, 12.5))  # before the roll at
        # row k, and after it: the vendor moved every earlier close by its gap

        @signal
        def naive(close: Price) -> {"level": Bool, "ret": Ratio}:
            return {"level": close > 100.0, "ret": close / lag(close, 1) - 1}
        a, b = naive.backtest(first), naive.backtest(later)
        self.assertGreater(int((a["level"] != b["level"]).sum()), 20)
        self.assertGreater(int((a["ret"].iloc[1:] != b["ret"].iloc[1:]).sum()), 200)

        for make in (lambda c: c > 100.0, lambda c: c / lag(c, 1) - 1 > 0):
            def honest():
                @signal
                def f(close: BackAdjustedPrice) -> Bool:
                    return make(close)
            compile_error(self, honest, "W0214")

        @signal
        def fine(close: BackAdjustedPrice) -> {"move": Price, "up": Bool}:
            return {"move": close - lag(close, 1), "up": close > rolling_max(lag(close, 1), 20)}
        self.assertTrue(same(fine.backtest(first).to_numpy(), fine.backtest(later).to_numpy()))

        @signal
        def weirs(t: Time, close: Price) -> {"level": Bool, "move": Price}:
            p = back(close)
            return {"level": close > 100.0, "move": p - lag(p, 1)}
        raw = close.copy()
        raw[k:] += 12.5
        df = pd.DataFrame({"close": raw}, index=idx)
        self.assertTrue(same(run(weirs, df, rolls([t[k]], [12.5]))[:k], run(weirs, df.iloc[:k], rolls([], []))))


# =====================================================================================================================
def push(live, ev, j, instrument=()):
    live.event("actions", *instrument, known_at=int(ev["known_at"].iloc[j]), effective=ts(ev["effective"].iloc[j]),
               gap=float(ev["gap"].iloc[j]))


def drive(sig, df, ev, rng, engine, late_p=0.0, restart=None, columns=None):
    """Live over ``df``: each roll pushed before the first row that sees it, or (``late_p``) a row or two later;
    ``restart=(row, engine)`` restores a snapshot in that engine. Returns the outputs, the logs and the snapshot."""
    t = us_of(df.index)
    known = np.asarray(ev["known_at"], dtype=np.float64)
    order = np.argsort(known, kind="stable")
    slot = np.searchsorted(t, known[order], side="left")
    late = rng.random(len(slot)) < late_p
    slot[late] += rng.integers(1, 3, int(late.sum()))
    slot = np.maximum.accumulate(np.minimum(slot, len(t))) if len(slot) else slot
    live, logs, outs, i, raw = sig.live(clock=lambda: 1e18, engine=engine), [], [], 0, None
    for r in range(len(t) + 1):
        if restart is not None and r == restart[0]:
            raw = live.state_bytes()
            logs.append((live.log, live.event_log["actions"]))
            live = load_state(sig, raw, clock=lambda: 1e18, engine=restart[1])
        while i < len(order) and slot[i] <= r:
            push(live, ev, int(order[i]))
            i += 1
        if r < len(t):
            out = live.update(t=df.index[r], **{c: float(df[c].iloc[r]) for c in df.columns})
            out = out if isinstance(out, dict) else out.values
            outs.append([float(out[n]) for n in (columns or sig.output_names)])
    logs.append((live.log, live.event_log["actions"]))
    return np.array(outs), logs, raw


class LiveAndRust(unittest.TestCase):
    def test_backtests(self):
        for seed in range(N_RANDOM * 2):
            _, _, df, acts, sig = case(seed)
            outs = [run(sig, df, acts, engine=e) for e in ENGINES]
            self.assertTrue(all(same(o, outs[0]) for o in outs), seed)

    def test_live_equals_the_backtest_and_replays_when_late(self):
        lates = 0
        for seed in range(N_RANDOM):
            rng, _, df, acts, sig = case(seed)
            ev = table(acts)
            want = run(sig, df, acts)
            for engine in ENGINES:
                with quiet():
                    got, logs, _ = drive(sig, df, ev, np.random.default_rng(seed), engine)
                self.assertTrue(same(got, want), (seed, engine))
                (got, logs, _), late = caught("W0917", lambda: drive(sig, df, ev, np.random.default_rng(seed), engine,
                                                                     late_p=0.5))
                lates += len(late)
                (log_, evs), = logs
                self.assertIn("gap", evs.columns)
                with quiet():
                    again = sig.backtest(log_, actions=evs).to_numpy(dtype=np.float64)
                self.assertTrue(same(got, again), (seed, engine))
        self.assertGreater(lates, 10)

    def test_snapshots_move_between_engines(self):
        for seed in range(N_RANDOM):
            rng, _, df, acts, sig = case(seed)
            ev, k = table(acts), int(rng.integers(1, len(df)))
            want, raws = run(sig, df, acts), set()
            for a in ENGINES:
                for b in ENGINES:
                    with quiet():
                        got, _, raw = drive(sig, df, ev, np.random.default_rng(seed), a, restart=(k, b))
                    raws.add(raw)
                    self.assertTrue(same(got, want), (seed, a, b))
            self.assertEqual(len(raws), 1, seed)  # the engines write the same bytes

    def test_a_snapshot_without_the_offset_is_caught(self):
        real = engine_py.AdjustState.load

        def forgets(st, r):
            real(st, r)
            st.g = 0.0
        bad = 0
        with mock.patch.object(engine_py.AdjustState, "load", forgets):
            for seed in range(N_RANDOM):
                _, _, df, acts, _ = case(seed)
                with quiet():
                    got, _, _ = drive(offset, df[["close"]], table(acts), np.random.default_rng(seed), "python",
                                      restart=(len(df) - 2, "python"))
                bad += not same(got, run(offset, df[["close"]], acts))
        self.assertGreater(bad, 5)

    def panel(self, seed):
        rng = np.random.default_rng(53_000 + seed)
        names, frames = ["A", "B", "C"], []
        for name in names:
            t = rows(int(rng.integers(15, 40)), rng, gap_p=0.3)
            df = dyadic(bars(t, rng))
            df.index = pd.MultiIndex.from_arrays([df.index, [name] * len(df)], names=["t", "instrument"])
            frames.append(df)
        long = pd.concat(frames).sort_index()
        t_all = np.unique(us_of(long.index.get_level_values(0)))
        return names, long, random_rolls(t_all, rng, 9, instruments=names), t_all

    def test_panels(self):
        for seed in range(N_RANDOM // 4):
            names, long, acts, t_all = self.panel(seed)
            sig, ev = program(seed), table(acts)
            want = run(sig, long, acts, engine="python")
            for name in names:  # each instrument alone is the same
                mine = long.xs(name, level=1)
                own = acts[acts["instrument"] == name].drop(columns="instrument").reset_index(drop=True)
                self.assertTrue(same(run(sig, mine, own), want[long.index.get_level_values(1) == name]), (seed, name))
            known = np.asarray(ev["known_at"], dtype=np.float64)
            for engine in ENGINES:
                self.assertTrue(same(run(sig, long, acts, engine=engine), want), (seed, engine))
                with quiet():
                    live = sig.live(universe=names, clock=lambda: 1e18, engine=engine)
                    order, i, got = np.argsort(known, kind="stable"), 0, {}
                    for r, u in enumerate(t_all):
                        if r == len(t_all) // 2:
                            live = load_state(sig, live.state_bytes(), universe=names, instruments=live.instruments,
                                              t=ts(t_all[r - 1]), clock=lambda: 1e18, engine=ENGINES[-1])
                        while i < len(order) and known[order[i]] <= u:
                            push(live, ev, int(order[i]), (ev["instrument"].iloc[int(order[i])],))
                            i += 1
                        cs = long.xs(ts(u), level=0)
                        out = live.update(ts(u), {n: {c: float(cs.loc[n, c]) for c in cs.columns} for n in cs.index})
                        got.update({(ts(u), n): [float(v[k]) for k in sig.output_names] for n, v in out.items()})
                self.assertTrue(same(np.array([got[k] for k in long.index]), want), (seed, engine))

    def test_warmups_and_feeds(self):
        for seed in range(N_RANDOM // 2):
            rng, t, df, acts, sig = case(seed)
            ev, k = table(acts), int(rng.integers(2, len(df) - 1))
            known = np.asarray(ev["known_at"], dtype=np.float64)
            want = run(sig, df, acts)
            for engine in ENGINES:
                with quiet():
                    live = sig.live(clock=lambda: 1e18, engine=engine)
                    live.warmup(df.iloc[:k], actions=ev[known <= t[k - 1]].reset_index(drop=True))
                    rest = [j for j in np.argsort(known, kind="stable") if known[j] > t[k - 1]]
                    got = []
                    for r in range(k, len(df)):
                        while rest and known[rest[0]] <= t[r]:
                            push(live, ev, int(rest.pop(0)))
                        out = live.update(t=df.index[r], **{c: float(df[c].iloc[r]) for c in df.columns})
                        got.append([float(out[n]) for n in sig.output_names])
                self.assertTrue(same(np.array(got), want[k:]), (seed, engine))


class MissingPrices(unittest.TestCase):
    def test_a_vwap_leaves_out_the_volume_of_a_bar_without_a_price(self):
        """As ``vwap`` does for a price (LUC-191): back-adjusted, the answer is the price's, moved by the offset."""
        @signal
        def sig(t: Time, close: Price, volume: Volume):
            p = adjusted(close, method="difference")
            return {"all": as_traded(vwap(p, volume)), "raw_all": vwap(close, volume),
                    "time": as_traded(rolling_vwap(p, volume, "3D")), "raw_time": rolling_vwap(close, volume, "3D"),
                    "count": as_traded(rolling_vwap(p, volume, 3)), "raw_count": rolling_vwap(close, volume, 3)}
        idx = pd.date_range("2024-01-01", periods=8, freq="1D", tz="UTC")
        df = pd.DataFrame({"t": idx, "close": [10.0, 12.0, np.nan, 14.0, 15.0, np.nan, 11.0, 13.0],
                           "volume": [1.0, 3.0, 100.0, 4.0, 8.0, 50.0, 2.0, 6.0]}, index=idx)
        for engine in ENGINES:
            res = sig.backtest(df, actions=rolls([], []), engine=engine)
            for name in ("all", "time", "count"):
                self.assertTrue(same(res[name].to_numpy(), res["raw_" + name].to_numpy()), (engine, name))
            self.assertEqual(res["all"].iloc[4], (10.0 + 36.0 + 56.0 + 120.0) / 16.0)


class NothingReadsIt(unittest.TestCase):
    def test_a_strategy_that_drops_its_back_adjusted_price(self):
        """``event_log`` lists the rolls of a program that calls ``adjusted()`` and doesn't use it, with their gaps."""
        @strategy(size=units(1), splits=True)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            adjusted(close, method="difference")
            return Orders(where(close > lag(close, 1), 1.0, 0.0))
        idx = pd.date_range("2024-01-01", periods=5, freq="1D", tz="UTC")
        df = pd.DataFrame({"t": idx, **{c: [10.0, 11.0, 12.0, 11.0, 13.0] for c in ("open", "high", "low", "close")}},
                          index=idx)
        live = s.live()
        live.event("actions", known_at=idx[0], effective=idx[2], gap=-1.5)
        for i in range(5):
            live.update(**{k: v for k, v in df.iloc[i].to_dict().items()})
        log = live.event_log["actions"]
        self.assertEqual(log["gap"].tolist(), [-1.5])
        again = s.live()
        again.warmup(live.log, actions=log)
        again.warmup(live.log.iloc[:0], actions=log)  # the same roll isn't another
        self.assertEqual(again.event_log["actions"]["gap"].tolist(), [-1.5])
        with self.assertRaisesRegex(ValueError, "takes difference rolls only"):
            live.event("actions", known_at=idx[4], effective=idx[4], split=2.0)


@signal
def _yesterday(t: Time, close: Price):
    return as_traded(lag(adjusted(close, method="difference"), 1))


def _held(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    return Orders(1.0, stop=as_traded(lag(adjusted(close, method="difference"), 1)) - 8.0)


@weir.portfolio
def _book(t: Time, open: Price, close: Price) -> weir.Weights:
    return weir.Weights(as_traded(lag(adjusted(close, method="difference"), 1)) / close * 0.125)


class ATableGivenAgain(unittest.TestCase):
    """``tests/test_second_warmup.py`` for difference rolls: each gap moves the prices once, and gaps add up."""

    PROGRAMS = {"signal": (_yesterday, False), "signal panel": (_yesterday, True),
                "strategy": (strategy(size=units(1), name="gap_one")(_held), False),
                "sleeves": (strategy(size=units(1), sleeves=2, name="gap_two")(_held), True), "portfolio": (_book, True)}

    @staticmethod
    def table(acts, panel):
        """``acts``: ``(bar, gap)``, or with the bar it is announced on."""
        out = sw.table([("roll", a[0], a[1], *a[2:]) for a in acts], panel)
        return out.assign(method="difference")

    def run_parts(self, program, panel, engine, parts, restore=False):
        """``parts``: ``(first bar, the bar after the last, acts)`` of each warmup."""
        run, got = sw.Run(program, panel, engine), []
        for lo, hi, acts in parts:
            got.append(run.warmup(lo, hi, self.table(acts, panel)))
            if restore:
                run.reload(ENGINES[hi % len(ENGINES)])
        return run, np.concatenate(got)

    def each(self):
        for name, (program, panel) in self.PROGRAMS.items():
            for engine in ENGINES:
                for restore in (False, True):
                    yield name, program, panel, engine, restore

    def test_each_gap_once(self):
        n = sw.N
        for name, program, panel, engine, restore in self.each():
            for acts in ([(2, 1.5)], [(2, 1.5), (4, -0.5)], [(2, 1.5), (3, -1.5), (9, 0.25, 6)], [(2, -1.5, 6)], [(0, 3.0), (2, 1.0)]):
                with self.subTest(program=name, engine=engine, restore=restore, acts=acts):
                    _, want = self.run_parts(program, panel, engine, [(0, n, acts)])
                    _, got = self.run_parts(program, panel, engine, [(0, 3, acts), (3, 5, acts), (5, 8, acts), (8, n, acts)], restore)
                    np.testing.assert_array_equal(got, want)

    def test_the_hand_case(self):
        # 14 yesterday, and the roll was four bars before: given twice, its gap of 1.5 would make it 15.5
        for engine in ENGINES:
            _, got = self.run_parts(_yesterday, False, engine, [(0, 5, [(2, 1.5)]), (5, 6, [(2, 1.5)])])
            self.assertEqual(got[-1, 0], 14.0)

    def test_pushed_and_then_in_the_table(self):
        for name, program, panel, engine, restore in self.each():
            for at in (3, 8):
                with self.subTest(program=name, engine=engine, restore=restore, at=at):
                    run = sw.Run(program, panel, engine)
                    run.warmup(0, 2, self.table([], panel))
                    for inst in "AB" if panel else [None]:
                        run.live.event("actions", *([inst] if panel else []), known_at=sw.T[1], effective=sw.T[at], gap=1.5)
                    run.warmup(2, 5, self.table([], panel))
                    if restore:
                        run.reload()
                    got = run.warmup(5, sw.N, self.table([(at, 1.5, 1)], panel))
                    _, want = self.run_parts(program, panel, engine, [(0, sw.N, [(at, 1.5, 1)])])
                    np.testing.assert_array_equal(got, want[-len(got):])

    def test_missed_or_corrected(self):
        for name, program, panel, engine, restore in self.each():
            with self.subTest(program=name, engine=engine, restore=restore):
                run, _ = self.run_parts(program, panel, engine, [(0, 5, [(2, 1.5)])], restore)
                before = run.live.state_bytes()
                with self.assertRaisesRegex(ValueError, "the roll of 2 .*(isn't what was applied|may have been applied)"):
                    run.warmup(5, sw.N, self.table([(2, 2.0)], panel))
                if restore:  # a missed one of the same gap alone: the state's sum can't tell it, its announcement can
                    with self.assertRaisesRegex(ValueError, "the roll of 1.5 .*may have been applied"):
                        run.warmup(5, sw.N, self.table([(3, 1.5)], panel))
                self.assertEqual(run.live.state_bytes(), before)
                with self.assertWarnsRegex(weir.WeirWarning, "W0917"):  # the whole table with the missed one: late, once
                    got = sw.values(run.live.warmup((sw.LONG if panel else sw.BARS).loc[sw.T[5]:], actions=self.table(
                        [(2, 1.5), (3, 0.5)], panel)))
                late, _ = self.run_parts(program, panel, engine, [(0, 5, [(2, 1.5)])])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    for inst in "AB" if panel else [None]:
                        late.live.event("actions", *([inst] if panel else []), known_at=sw.T[3], effective=sw.T[3], gap=0.5)
                np.testing.assert_array_equal(got, late.warmup(5, sw.N, self.table([], panel)))

    def test_postponed_before_its_date(self):
        for name, program, panel, engine, restore in self.each():
            for new in ((9, 1.5, 4), (8, 2.0, 4)):
                with self.subTest(program=name, engine=engine, restore=restore, new=new):
                    run, _ = self.run_parts(program, panel, engine, [(0, 3, [(8, 1.5, 2)])], restore)
                    with self.assertRaisesRegex(ValueError, "is still to come"):
                        run.warmup(3, sw.N, self.table([new], panel))

    def test_random_parts(self):
        for seed in range(80):
            rng = np.random.default_rng(seed)
            name = list(self.PROGRAMS)[seed % len(self.PROGRAMS)]
            program, panel = self.PROGRAMS[name]
            acts = [(int(at), float(rng.integers(-8, 9)) / 4.0 or 0.25, int(np.clip(at + rng.integers(-4, 3), 0, sw.N - 1)))
                    for at in rng.integers(0, sw.N, rng.integers(1, 6))]
            cuts = [0, *sorted(set(rng.integers(1, sw.N, 3).tolist())), sw.N]
            engine = ENGINES[seed % len(ENGINES)]
            _, want = self.run_parts(program, panel, engine, [(0, sw.N, acts)])
            _, got = self.run_parts(program, panel, engine, [(a, b, acts) for a, b in zip(cuts, cuts[1:])], seed % 3 == 0)
            np.testing.assert_array_equal(got, want, (seed, acts, cuts))


class Strategies(unittest.TestCase):
    """The broker trades the raw prices; a position or an order held across a roll warns (W0217)."""

    @staticmethod
    def strat(**kw):
        @strategy(size=weir.percent_of_equity(50), capital=10_000.0, **kw)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            p = back(close)
            return Orders(entry=where(p > ema(p, 3), 1.0, 0.0), exit=p < ema(p, 6),
                          stop=as_traded(rolling_min(back(low), 5)))
        return s

    def test_backtest_and_live_in_both_engines_with_their_warnings(self):
        s, warned = self.strat(), 0
        for seed in range(10):
            rng = np.random.default_rng(54_000 + seed)
            t = rows(50, rng)
            df = dyadic(bars(t, rng))
            df["open"] = df["close"].shift(1).fillna(df["close"])
            df = df[["open", "high", "low", "close"]]
            ev = table(random_rolls(t, rng, 5))
            names = list(s.output_names)
            want, counts = None, set()
            for engine in ENGINES:
                res, back_w = caught("W0217", lambda: s.backtest(df, actions=ev, engine=engine))
                got = res.bars[names].to_numpy(dtype=np.float64)
                want = got if want is None else want
                self.assertTrue(same(got, want), (seed, engine))
                n = int(back_w[0].split(" splits or rolls")[0].rsplit(" ", 1)[1]) if back_w and "splits or rolls" in \
                    back_w[0] else len(back_w)
                (live, _, _), live_w = caught("W0217", lambda: drive(s, df, ev, np.random.default_rng(0), engine,
                                                                     restart=(25, ENGINES[0]), columns=names))
                self.assertTrue(same(live, want), (seed, engine))
                self.assertEqual(len(live_w), n, (seed, engine))
                feed = s.live(clock=lambda: 1e18, engine=engine)
                _, feed_w = caught("W0217", lambda: feed.warmup(df, actions=ev))
                self.assertEqual(len(feed_w), n, (seed, engine))
                counts.add(n)
            self.assertEqual(len(counts), 1)
            warned += counts.pop()
        self.assertGreater(warned, 3)

    def test_the_level_follows_the_contract(self):
        """A lowest low of the last three bars, computed across a roll of +10, is in the contract that trades."""
        t = T0 + np.arange(6) * D
        df = flat_bars(t, [100.0, 101.0, 102.0, 113.0, 114.0, 115.0])

        @strategy(size=units(1), capital=1_000.0)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(back(close) > lag(back(close), 1), 1.0, 0.0),
                          stop=as_traded(rolling_min(back(low), 3)) - 0.5)
        res, got = caught("W0217", lambda: s.backtest(df, actions=rolls([t[3]], [10.0])))
        self.assertEqual(res.bars["stop"].tolist()[3:], [110.5, 111.5, 112.5])
        self.assertEqual(len(got), 1)
        self.assertIn("row 3", got[0])

    def test_a_panel_strategy(self):
        t = T0 + np.arange(6) * D
        df = pd.concat({"A": flat_bars(t, [100, 101, 102, 113, 114, 115]), "B": flat_bars(t, [50, 51, 52, 53, 54, 55])},
                       names=["instrument"]).swaplevel().sort_index()
        acts = rolls([t[3]], [10.0], instrument=["A"])

        @strategy(size=units(1), capital=2_000.0, sleeves=2)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(back(close) > lag(back(close), 1), 1.0, 0.0))
        for engine in ENGINES:
            _, got = caught("W0217", lambda: s.backtest(df, actions=acts, engine=engine))
            self.assertEqual(len(got), 1)
            live = s.live(universe=["A", "B"], clock=lambda: 1e18, engine=engine)
            _, got = caught("W0217", lambda: live.warmup(df, actions=acts))
            self.assertEqual(len(got), 1)
            self.assertIn("`A`", got[0])


# =====================================================================================================================
class Tables(unittest.TestCase):
    t = T0 + np.arange(6) * D

    def test_events(self):
        ev = table(pd.DataFrame({"effective": [ts(self.t[1]), ts(self.t[2])], "kind": "roll", "value": [-3.5, 0.0],
                                 "method": "difference"}))
        self.assertEqual(ev[["split", "cash", "roll", "gap"]].to_numpy().tolist(),
                         [[1.0, 0.0, 1.0, -3.5], [1.0, 0.0, 1.0, 0.0]])
        self.assertIs(wa.events(ev), ev)
        plain = table(pd.DataFrame({"effective": [ts(self.t[1])] * 3, "kind": "roll", "value": [1.1, 1.2, 1.3],
                                    "method": ["ratio", None, ""]}))
        self.assertEqual(plain.columns.tolist(), ["known_at", "effective", "split", "cash", "roll"])  # as ever
        self.assertEqual(plain["roll"].tolist(), [1.1, 1.2, 1.3])

    def test_bad_tables(self):
        def acts(kind="roll", value=1.0, method="difference"):
            return pd.DataFrame({"effective": [ts(self.t[1])], "kind": [kind], "value": [value], "method": [method]})
        for table_, message in (
                (acts(value=NAN), "a difference roll's gap .* is a finite price difference"),
                (acts(value=math.inf), "is a finite price difference"),
                (acts(kind="split", value=2.0), "is a split with method \"difference\": only a roll has one"),
                (acts(method="panama"), "unknown method 'panama' of the action at row 0"),
                (acts(method="ratio", value=-1.0), "every value is finite and positive"),
                (table(acts()).assign(gap=NAN), "`gap` of the action at row 0 must be finite")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                wa.events(table_)

    def ways(self, sig, acts):
        """The table through a backtest, a warmup, and a live push."""
        df = pd.DataFrame({"close": np.arange(6.0) + 10}, index=pd.DatetimeIndex([ts(u) for u in self.t]))
        long = pd.concat({"A": df}, names=["instrument"]).swaplevel()
        yield lambda: sig.backtest(df, actions=acts)
        yield lambda: sig.live().warmup(df, actions=acts)
        yield lambda: sig.backtest(long, actions=acts.assign(instrument="A"))
        yield lambda: sig.live(universe=["A"]).warmup(long, actions=acts.assign(instrument="A"))

    def test_a_program_takes_one_kind_of_roll(self):
        @signal
        def ratio(t: Time, close: Price) -> Ratio:
            return adjusted(close) / lag(adjusted(close), 1)
        eff = ts(self.t[2])
        for run_ in self.ways(ratio, rolls([self.t[2]], [1.5])):
            with self.assertRaisesRegex(ValueError, "a difference roll .* for `ratio`, which adjusts by ratio"):
                run_()
        for live in (ratio.live(), ratio.live(universe=["A"])):
            args = () if live is None or not hasattr(live, "instruments") else ("A",)
            with self.assertRaisesRegex(TypeError, "which adjusts by ratio"):
                live.event("actions", *args, known_at=eff, effective=eff, gap=1.5)
        for kind, value, what in (("split", 2.0, "a split"), ("dividend", 0.5, "a dividend"), ("roll", 1.1, "a ratio roll")):
            acts = pd.DataFrame({"effective": [eff], "kind": [kind], "value": [value]})
            for run_ in self.ways(offset, acts):
                with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, f"is {what}.*takes difference rolls only"):
                    run_()
            field = {"split": "split", "dividend": "cash", "roll": "roll"}[kind]
            live = offset.live()
            with self.assertRaisesRegex(ValueError, what):
                live.event("actions", known_at=eff, effective=eff, **{field: value})
            self.assertEqual(len(live.event_log["actions"]), 0)
        with self.assertRaisesRegex(ValueError, "`gap` of an action of `actions` must be finite"):
            offset.live().event("actions", known_at=eff, effective=eff, gap=NAN)

    def test_a_strategy_checks_a_live_push(self):
        eff = ts(self.t[2])
        for live, args in ((Strategies.strat().live(), ()), (Strategies.strat(sleeves=1).live(universe=["A"]), ("A",))):
            live.event("actions", *args, known_at=eff, effective=eff, gap=2.5)
            with self.assertRaisesRegex(ValueError, "a split"):
                live.event("actions", *args, known_at=eff, effective=eff, split=2.0)

    def test_unadjust(self):
        """A vendor's Panama series (each row raw plus the later rolls' gaps) comes back exactly."""
        for seed in range(N_RANDOM // 2):
            _, t, df, acts, _ = case(seed)
            acts = acts.drop(columns="announced")
            eff, gap = np.asarray(table(acts)["effective"], dtype=float), np.asarray(table(acts)["gap"], dtype=float)
            cut = t[-3]
            later = np.array([sum(x for e, x in zip(eff, gap) if u < e <= cut) for u in t])
            vendor = df.copy()
            for c in ("close", "high", "low"):
                vendor[c] = df[c] + later
            got = wa.unadjust(vendor, acts, as_of=ts(cut), prices=("high", "low", "close"), volumes=("volume",))
            self.assertTrue(got.equals(df), seed)
        mixed = pd.concat([rolls([t[2]], [1.0]), pd.DataFrame({"effective": [ts(t[3])], "kind": ["split"], "value": [2.0]})])
        with self.assertRaisesRegex(ValueError, "is a split"):
            wa.unadjust(vendor, mixed.reset_index(drop=True), as_of=ts(cut))

    def test_a_table_with_both_kinds_is_refused_by_both(self):
        mixed = pd.concat([rolls([self.t[2]], [1.0]), pd.DataFrame({"effective": [ts(self.t[3])], "kind": ["roll"],
                                                                    "value": [1.1]})]).reset_index(drop=True)
        for run_ in self.ways(offset, mixed):
            with self.assertRaisesRegex(ValueError, "a ratio roll"):
                run_()


class Saved(unittest.TestCase):
    def test_the_text(self):
        text = offset.saved_ir()
        self.assertTrue(text.startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))
        self.assertTrue(offset.ir.to_text().startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))
        self.assertIn("event 0 actions scope instrument bar 0.0 delay 0.0 period 0 revision 0 fields 5\n", text)
        self.assertIn("field 0 4 gap Price\n", text)
        self.assertIn("\nadjust 0 2 0.0 4.0\n", text)
        self.assertEqual(offset.program_text(), text)
        self.assertIn("ev[actions].adjust(gap)", offset.explain())

    def test_a_calendar_field_and_an_unused_call(self):
        @signal
        def f(t: Time, close: Price) -> Bool:
            p = back(close)
            return (p > lag(p, 1)) & (weir.hour(t, "UTC") > 3)
        self.assertTrue(f.saved_ir().startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))

        @signal
        def unused(t: Time, close: Price) -> Ratio:
            back(close)
            return close / lag(close, 1)
        df = pd.DataFrame({"close": [1.0, 2.0]}, index=pd.DatetimeIndex([ts(T0), ts(T0 + D)]))
        for e in ENGINES:
            self.assertEqual(run(unused, df, rolls([], []), engine=e).ravel().tolist()[1:], [2.0])
        self.assertTrue(unused.saved_ir().startswith(f"weir-ir {DIVIDENDS_IR_VERSION}\n"))

    def test_a_vendor_series_needs_nothing_new(self):
        @signal
        def f(close: BackAdjustedPrice) -> Price:
            return close - lag(close, 1)
        self.assertFalse(f.event_inputs)
        self.assertNotIn(f"weir-ir {DIVIDENDS_IR_VERSION}", f.saved_ir())
        df = pd.DataFrame({"close": [1.0, -2.0, 4.0]})
        for e in ENGINES:
            self.assertEqual(f.backtest(df, engine=e).tolist()[1:], [-3.0, 6.0])
        if RUST:
            from weir import engine_rust
            self.assertEqual(engine_rust.RustProgram(f.ir, f.saved_ir()).fingerprint,
                             weir.snapshot.fingerprint(f.saved_ir()))


class Goldens(unittest.TestCase):
    """``tests/golden/v33_back_adjusted*``: their programs and data still match them, in both engines."""

    @staticmethod
    def lines(name):
        with open(os.path.join(HERE, "golden", name), encoding="utf-8") as f:
            return [ln for ln in f if not ln.startswith("#")]

    @staticmethod
    def unhex(text):
        return [np.uint64(int(v, 16)).view(np.float64) for v in text.split()]

    def test_the_files_describe_the_programs(self):
        def strip(text):
            return [ln for ln in text.splitlines() if not ln.startswith(("#", "writer "))]
        for name in ("v33_back_adjusted", "v33_back_adjusted_panel"):
            self.assertEqual(strip("".join(self.lines(name + ".weir-ir"))), strip(g.v33_back_adjusted.saved_ir()))
        self.assertEqual(self.lines("v33_back_adjusted.events"), g.event_lines(g.single()[-1]))
        self.assertEqual(self.lines("v33_back_adjusted_panel.events"),
                         g.event_lines(g.panel()[1], {n: j for j, n in enumerate(g.NAMES)}))

    def test_one_instrument(self):
        t, close, high, low, volume, ev = g.single()
        golden = [ln.split("->") for ln in self.lines("v33_back_adjusted.golden")]
        self.assertTrue(same([self.unhex(i) for i, _ in golden], np.column_stack([t, close, high, low, volume])))
        want = np.array([self.unhex(o) for _, o in golden])
        for engine in ENGINES:
            with quiet():
                out = g.v33_back_adjusted.backtest(t=t, close=close, high=high, low=low, volume=volume, actions=ev,
                                                   engine=engine).to_numpy(dtype=np.float64)
            self.assertTrue(same(out, want), engine)

    def test_panel(self):
        df, pev = g.panel()
        grid = {u: r for r, u in enumerate(sorted({int(x.value // 1000) for x in df.index.get_level_values(0)}))}
        want = {}
        for line in self.lines("v33_back_adjusted_panel.panel-golden")[1:]:
            at, rest = line.split(":")
            want[tuple(map(int, at.split()))] = self.unhex(rest.split("->")[1])
        for engine in ENGINES:
            res = run(g.v33_back_adjusted, df, pev, engine=engine)
            got = {(grid[int(x.value // 1000)], g.NAMES.index(n)): v for (x, n), v in zip(df.index, res)}
            self.assertEqual(got.keys(), want.keys())
            self.assertTrue(all(same(got[c], want[c]) for c in want), engine)


if __name__ == "__main__":
    unittest.main()
