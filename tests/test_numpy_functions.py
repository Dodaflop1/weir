"""NumPy's functions on a series: refused where they work on the whole history, unchanged where they are right.

`np.median(close)` used to be `close` itself: NumPy put the series in an array of one element, whose median is that
element. `close / np.median(close)` was 1 on every bar.
"""

import unittest

import numpy as np
import pandas as pd

import weir.engine_rust as engine_rust
from weir import Events, Price, Ratio, Time, WeirError, fillna, signal, timeframe, where

ENGINES = ("python", "rust") if engine_rust.available() else ("python",)
N = 40
RNG = np.random.default_rng(7)
CLOSE = 100 + np.cumsum(RNG.normal(size=N))
OPEN = CLOSE + RNG.normal(size=N) * 0.3
T = pd.date_range("2024-01-02 14:30", periods=N, freq="5min", tz="UTC")
FRAME = pd.DataFrame({"close": CLOSE, "open": OPEN}, index=T)


def compiled(f):
    def s(close: Price, open: Price):
        return f(close, open)
    return signal(s)


def refusal(f):
    try:
        compiled(f)
    except WeirError as e:
        return e.diagnostics[0]
    return None


# Each reads the whole history. The text is what the error tells the reader to use.
WHOLE = {
    "np.median": (lambda c, o: np.median(c), "rolling_median(x, n)"),
    "np.average": (lambda c, o: np.average(c), "rolling_mean(x, n)"),
    "np.percentile": (lambda c, o: np.percentile(c, 90), "rolling_quantile(x, n, q)"),
    "np.quantile": (lambda c, o: np.quantile(c, 0.9), "rolling_quantile(x, n, q)"),
    "np.nanmedian": (lambda c, o: np.nanmedian(c), "rolling_median(x, n)"),
    "np.mean": (lambda c, o: np.mean(c), "rolling_mean(x, n)"),
    "np.nanmean": (lambda c, o: np.nanmean(c), "rolling_mean(x, n)"),
    "np.std": (lambda c, o: np.std(c), "rolling_std(x, n)"),
    "np.var": (lambda c, o: np.var(c), "rolling_var(x, n)"),
    "np.sum": (lambda c, o: np.sum(c), "rolling_sum(x, n)"),
    "np.prod": (lambda c, o: np.prod(c), "cumprod(x)"),
    "np.ptp": (lambda c, o: np.ptp(c), "rolling_max(x, n) - rolling_min(x, n)"),
    "np.max": (lambda c, o: np.max(c), "rolling_max(x, n)"),
    "np.min": (lambda c, o: np.min(c), "rolling_min(x, n)"),
    "np.argmax": (lambda c, o: c * np.argmax(c), "bars_since_highest(x, n)"),
    "np.size": (lambda c, o: c / np.size(c), "rolling_count(~isnan(x), n)"),
    "np.flip": (lambda c, o: np.flip(c), "lag(x, k)"),
    "np.roll": (lambda c, o: np.roll(c, 1), "lag(x, k)"),
    "np.sort": (lambda c, o: np.sort(c), "rolling_rank(x, n)"),
    "np.unique": (lambda c, o: np.unique(c)[0], "lag(x, k)"),
    "np.take": (lambda c, o: np.take(c, -1), "lag(x, k)"),
    "np.dot": (lambda c, o: np.dot(c, o), "rolling_sum(x * y, n)"),
    "np.inner": (lambda c, o: np.inner(c, o), "rolling_sum(x * y, n)"),
    "np.linalg.multi_dot": (lambda c, o: np.linalg.multi_dot([c, o]), "rolling_sum(x * y, n)"),
    "np.linalg.norm": (lambda c, o: np.linalg.norm(c), "sqrt(rolling_sum(x * x, n))"),
    "np.einsum": (lambda c, o: np.einsum("...->", c), "lag(x, k)"),
    "np.fft.fftn": (lambda c, o: np.fft.fftn(c), "lag(x, k)"),
}

# Not about the whole history, and not right on a series: Weir's own function is.
INSTEAD = {
    "np.nan_to_num": (lambda c, o: np.nan_to_num(c), "fillna(x, 0.0)"),
    "np.where": (lambda c, o: np.where(c > o, c, o), "where(cond, a, b)"),
    "np.where([])": (lambda c, o: np.where([c > o], c, o), "where(cond, a, b)"),
    "np.where(rows)": (lambda c, o: np.where(np.arange(N) > 5, c, o)[0], "where(cond, a, b)"),
    "np.select": (lambda c, o: np.select([True, c > o], [c, o], 0.0), "where(cond1, a"),
    "np.choose": (lambda c, o: np.choose(c > o, [c, o]), "where(k == 0, a, b)"),
    "np.piecewise": (lambda c, o: np.piecewise(c, [c > o], [1.0, 2.0]), "where(cond1, a"),
    "np.append": (lambda c, o: np.append(c, o).mean(), "np.stack([x, y])"),
    "np.hstack": (lambda c, o: np.hstack([c, o]).mean(), "np.stack([x, y])"),
    "np.convolve": (lambda c, o: np.convolve(c, [0.5, 0.5]), "rolling_weighted(x, weights)"),
    "np.interp": (lambda c, o: np.interp(c, [90.0, 110.0], [0.0, 1.0]), "Weir's own"),
    "np.digitize": (lambda c, o: np.digitize(c, [90.0, 110.0]), "Weir's own"),
    "np.isin": (lambda c, o: np.isin(c, [1.0, 2.0]), "Weir's own"),
    "np.searchsorted": (lambda c, o: np.searchsorted([90.0, 110.0], c), "Weir's own"),
    "np.linspace": (lambda c, o: np.linspace(c, o, 3), "Weir's own"),
    "np.sinc": (lambda c, o: np.sinc(c), "Weir's own"),
    "np.apply_along_axis": (lambda c, o: np.apply_along_axis(np.median, 0, c), "Weir's own"),
    "np.apply_over_axes": (lambda c, o: np.apply_over_axes(np.sum, c, [0]), "Weir's own"),
    "np.round": (lambda c, o: np.round(c, 1), "round(x, decimals)"),
    "np.cumsum": (lambda c, o: np.cumsum(c)[0], "cumsum(x)"),
    "np.cumprod": (lambda c, o: np.cumprod(c)[0], "cumprod(x)"),
    "np.polyval": (lambda c, o: np.polyval([2.0, 1.0], c), "a * x * x + b * x + c"),
    "np.diff": (lambda c, o: np.diff(c), "diff(x, k)"),
}

# Right before and right now: (the program, the same on whole columns).
RIGHT = {
    "abs": (lambda c, o: np.abs(c - o), np.abs(CLOSE - OPEN)),
    "add": (lambda c, o: np.add(c, o), CLOSE + OPEN),
    "subtract": (lambda c, o: np.subtract(c, 2.0), CLOSE - 2.0),
    "multiply": (lambda c, o: np.multiply(2.0, c), 2.0 * CLOSE),
    "divide": (lambda c, o: np.divide(c, o), CLOSE / OPEN),
    "negative": (lambda c, o: np.negative(c), -CLOSE),
    "square": (lambda c, o: np.square(c), CLOSE * CLOSE),
    "floor": (lambda c, o: np.floor(c), np.floor(CLOSE)),
    "ceil": (lambda c, o: np.ceil(c), np.ceil(CLOSE)),
    "a numpy number": (lambda c, o: np.float64(2.0) * c + np.int64(1), 2.0 * CLOSE + 1),
    "a numpy comparison": (lambda c, o: where(np.float64(100.0) < c, c, o), np.where(CLOSE > 100.0, CLOSE, OPEN)),
    "sum across series": (lambda c, o: np.sum([c, o], axis=0), CLOSE + OPEN),
    "mean across series": (lambda c, o: np.mean([c, o], axis=0), (CLOSE + OPEN) / 2),
    "average across series": (lambda c, o: np.average([c, o], axis=0, weights=[3.0, 1.0]), (3 * CLOSE + OPEN) / 4),
    "stack": (lambda c, o: np.stack([c, o]).mean(axis=0), (CLOSE + OPEN) / 2),
    "vstack": (lambda c, o: np.vstack([c, o]).sum(axis=0)[0], None),
    "column_stack": (lambda c, o: np.column_stack([c, o]).sum(axis=1)[0], None),
    "weights": (lambda c, o: np.dot([0.5, 0.25], [c, o]), 0.5 * CLOSE + 0.25 * OPEN),
    "dot with a number": (lambda c, o: np.dot(c, 2.0), 2.0 * CLOSE),
    "inner with a number": (lambda c, o: np.inner(2.0, c), 2.0 * CLOSE),
    "kron with a number": (lambda c, o: np.kron(c, 2.0), 2.0 * CLOSE),
    "where with a setting": (lambda c, o: np.where(True, c, o) * 2.0, 2.0 * CLOSE),
    "where with a setting that is off": (lambda c, o: np.where(np.bool_(False), c, o) * 2.0, 2.0 * OPEN),
    "where with a number": (lambda c, o: np.where(5 > 3, c, 1.0) * 2.0, 2.0 * CLOSE),
    "select with settings": (lambda c, o: np.select([False, True], [c, o], 0.0) * 2.0, 2.0 * OPEN),
    "select's default": (lambda c, o: np.select(condlist=[False], choicelist=[c], default=o) * 2.0, 2.0 * OPEN),
    "choose with a setting": (lambda c, o: np.choose(1, [c, o]) * 2.0, 2.0 * OPEN),
    "einsum": (lambda c, o: np.einsum("...->...", c) * 2.0, 2.0 * CLOSE),
    "real": (lambda c, o: np.real(c) * 2.0, 2.0 * CLOSE),
    "copy": (lambda c, o: np.copy(c) * 2.0, 2.0 * CLOSE),
    "squeeze": (lambda c, o: np.squeeze(np.atleast_1d(c)) * 2.0, 2.0 * CLOSE),
    "ones_like": (lambda c, o: c * np.ones_like(c).item(), CLOSE),
    "zeros_like": (lambda c, o: c + np.zeros_like(c).item(), CLOSE),
    "full_like": (lambda c, o: np.full_like(c, o) * 2.0, 2.0 * OPEN),
    "asarray": (lambda c, o: np.asarray(c) * 2.0, 2.0 * CLOSE),
    "ndim": (lambda c, o: c if np.ndim(c) == 0 else o, CLOSE),
    "round": (lambda c, o: round(c, 1), np.round(CLOSE, 1)),
    "builtin sum": (lambda c, o: sum([c, o]), CLOSE + OPEN),
}
RIGHT["vstack"] = (RIGHT["vstack"][0], CLOSE + OPEN)
RIGHT["column_stack"] = (RIGHT["column_stack"][0], CLOSE + OPEN)


class TheWholeHistory(unittest.TestCase):
    def test_it_is_refused_with_what_to_use(self):
        for name, (f, instead) in WHOLE.items():
            with self.subTest(name):
                d = refusal(f)
                self.assertIsNotNone(d, "compiled")
                self.assertEqual(d.code, "W0102")
                self.assertIn(f"`{name}`", d.message.replace("np.amax", "np.max").replace("np.amin", "np.min"))
                self.assertIn(instead, " ".join(d.help))

    def test_the_readers_program(self):
        with self.assertRaises(WeirError) as e:
            @signal
            def stretch(close: Price) -> Ratio:
                return close / np.median(close)
        self.assertEqual(str(e.exception).strip().splitlines()[0],
                         "error[W0102]: lookahead bias: `np.median` works on the whole history, including the future")
        self.assertIn("use a causal version: `rolling_median(x, n)`", str(e.exception))
        self.assertIn("return close / np.median(close)", str(e.exception))

    def test_the_error_points_at_the_readers_line(self):
        for f in (lambda c, o: np.median(c), lambda c, o: np.round(c), lambda c, o: np.linalg.norm(c)):
            self.assertEqual(refusal(f).loc.filename, __file__)

    def test_every_error_of_a_program_is_reported(self):
        with self.assertRaises(WeirError) as e:
            compiled(lambda c, o: np.median(c) + np.flip(o) + c.max())
        self.assertEqual([d.code for d in e.exception.diagnostics], ["W0102"] * 3)

    def test_results_that_are_unpacked(self):
        def f(c, o):
            counts, edges = np.histogram(c)
            return c * edges
        self.assertEqual(refusal(f).code, "W0102")

    def test_values_that_are_not_inputs(self):
        def higher(t: Time, open: Price, high: Price, low: Price, close: Price):
            return close / np.median(timeframe("30min", bar="5min").last(close))

        def event(t: Time, close: Price, news: Events(size=Ratio, bar="5min")):
            return close * news.latest(np.median(news.size))

        for f in (higher, event):
            with self.subTest(f.__name__), self.assertRaises(WeirError) as e:
                signal(f)
            self.assertEqual(e.exception.diagnostics[0].code, "W0102")


class NotOnASeries(unittest.TestCase):
    def test_it_names_weirs_function(self):
        for name, (f, instead) in INSTEAD.items():
            with self.subTest(name):
                d = refusal(f)
                self.assertIsNotNone(d, "compiled")
                self.assertEqual(d.code, "W0301")
                self.assertIn(f"`{name.split('(')[0]}` does not work on a series",
                              d.message.replace("np.around", "np.round"))
                self.assertNotIn("lookahead", d.message)
                self.assertIn(instead, " ".join(d.help))

    def test_nan_to_num_left_the_nans(self):  # why it is refused, and that the fix does what it was for
        gaps = FRAME.assign(close=np.where(np.arange(N) % 7 == 3, np.nan, CLOSE))
        for engine in ENGINES:
            got = compiled(lambda c, o: fillna(c, 0.0)).backtest(gaps, engine=engine)
            np.testing.assert_array_equal(np.asarray(got), np.nan_to_num(gaps["close"].to_numpy()))


class StillRight(unittest.TestCase):
    def test_the_answers(self):
        for name, (f, want) in RIGHT.items():
            for engine in ENGINES:
                with self.subTest(name, engine=engine):
                    got = np.asarray(compiled(f).backtest(FRAME, engine=engine), dtype=float)
                    np.testing.assert_allclose(got, want, rtol=1e-12)


    def test_einsum_bar_by_bar(self):
        f = lambda c, o: np.einsum("...,...->...", c, o)  # noqa: E731
        if np.lib.NumpyVersion(np.__version__) < "1.25.0":  # its einsum takes no objects at all, so no series
            with self.assertRaisesRegex(TypeError, "invalid data type for einsum"):
                compiled(f)
            return
        for engine in ENGINES:
            np.testing.assert_allclose(np.asarray(compiled(f).backtest(FRAME, engine=engine)), CLOSE * OPEN, rtol=1e-12)


class EveryFunction(unittest.TestCase):
    """No function that NumPy lets a series take over returns the series, or a constant, by accident."""

    # Right on a series, or only about its type, layout or text.
    FINE = set("""
        array asarray asanyarray ascontiguousarray asfortranarray require copy atleast_1d atleast_2d atleast_3d
        expand_dims squeeze reshape ravel transpose permute_dims matrix_transpose broadcast_to broadcast_arrays
        stack vstack column_stack dstack block zeros_like ones_like full_like empty_like copyto clip real imag
        real_if_close isreal iscomplex isrealobj iscomplexobj ndim shape result_type min_scalar_type can_cast
        common_type may_share_memory shares_memory array_repr array_str array2string row_stack dot inner vdot kron
        outer tensordot matmul vecdot
    """.split())

    TAKE_A_FUNCTION = {"apply_along_axis", "apply_over_axes"}  # their first argument; WHOLE has them

    def test_one_series_and_nothing_else(self):
        seen = set()
        for module in (np, np.linalg, np.fft):
            for attr in sorted(vars(module)):
                func = getattr(module, attr)
                if not hasattr(func, "_implementation") or func.__name__ in self.FINE | self.TAKE_A_FUNCTION:
                    continue
                for more in ((), (2,), (2, 3)):
                    try:
                        d = refusal(lambda c, o, func=func, more=more: func(c, *more))
                    except TypeError:  # not this many arguments
                        continue
                    seen.add(func.__name__)
                    with self.subTest(f"{module.__name__}.{attr}", more=more):
                        self.assertIsNotNone(d, "compiled")
                        self.assertIn(d.code, ("W0102", "W0301", "W0303"))
        self.assertGreater(len(seen), 150)


if __name__ == "__main__":
    unittest.main()
