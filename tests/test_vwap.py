"""`vwap` and `rolling_vwap` over missing prices and volumes, against exact fractions: a bar counts only when it
has both, so its volume never stays in the denominator without its price. Both engines, live, and a restored state."""

import os
import sys
import unittest
from fractions import Fraction as F

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

import weir  # noqa: E402
from weir import Price, Ratio, Time, Volume, rolling_mean, rolling_vwap, signal, timeframe, vwap  # noqa: E402

ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
NAN = float("nan")
MIN = 60_000_000


@signal
def averages(t: Time, p: Price, v: Volume) -> {"all": Price, "time": Price, "count": Price}:
    return {"all": vwap(p, v), "time": rolling_vwap(p, v, "5min"), "count": rolling_vwap(p, v, 5)}


def data(seed, rows=70):
    """Prices and whole volumes (some 0) on an uneven clock, with gaps in neither, one or both."""
    g = np.random.default_rng(seed)
    p = np.round(100 + np.cumsum(g.normal(size=rows)), 2)
    v = g.integers(0, 9, rows).astype(float)
    if seed % 4:
        p[g.random(rows) < 0.15] = NAN
    if seed % 4 > 1:
        v[g.random(rows) < 0.15] = NAN
    us = 1_700_000_000_000_000 + np.cumsum(g.integers(0, 150, rows)) * 1_000_000
    return us, p, v


def exact(p, v, rows) -> float:
    """Σ price · volume / Σ volume over the rows that have both; NaN with no volume."""
    rows = [j for j in rows if p[j] == p[j] and v[j] == v[j]]
    total = sum(F(v[j]) for j in rows)
    return float(sum(F(p[j]) * F(v[j]) for j in rows) / total) if total else NAN


class Vwap(unittest.TestCase):
    def assert_close(self, got, want, what):
        got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=what)
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0, err_msg=what)

    def test_against_exact_fractions(self):
        for seed in range(24):
            us, p, v = data(seed)
            n = len(p)
            both = ~(np.isnan(p) | np.isnan(v))
            want = {"all": [exact(p, v, range(i + 1)) if both[i] else NAN for i in range(n)],
                    "time": [exact(p, v, [j for j in range(i + 1) if us[j] > us[i] - 5 * MIN]) for i in range(n)],
                    "count": [exact(p, v, range(i - 4, i + 1)) if i >= 4 and both[i - 4:i + 1].all() else NAN
                              for i in range(n)]}
            frame = pd.DataFrame({"t": pd.to_datetime(us, unit="us"), "p": p, "v": v})
            for engine in ENGINES:
                got = averages.backtest(frame, engine=engine)
                for name, values in want.items():
                    self.assert_close(got[name], values, f"seed {seed}, {engine}, {name}")

    def test_live_and_a_restored_state_give_the_backtest(self):
        for seed in (1, 2, 3):
            us, p, v = data(seed)
            frame = pd.DataFrame({"t": pd.to_datetime(us, unit="us"), "p": p, "v": v})
            want = averages.backtest(frame, engine="python").to_numpy()
            for engine in ENGINES:
                self.assertEqual(averages.backtest(frame, engine=engine).to_numpy().tobytes(), want.tobytes())
                for other in ENGINES:
                    live, rows = averages.live(engine=engine), []
                    for i in range(len(p)):
                        if i == 35:
                            live = weir.load_state(averages, live.state_bytes(), engine=other)
                        rows.append(list(live.update(t=frame["t"][i], p=p[i], v=v[i]).values()))
                    self.assertEqual(np.array(rows, dtype=float).tobytes(), want.tobytes(), f"{engine} to {other}")

    def test_a_price_still_warming_up(self):
        """Clean data: the first 19 bars have a volume and no average yet. A flat price is its own average."""
        @signal
        def f(close: Price, volume: Volume) -> Price:
            return vwap(rolling_mean(close, 20), volume)

        for engine in ENGINES:
            got = f.backtest(close=np.full(400, 100.0), volume=np.full(400, 10.0), engine=engine)
            self.assert_close(got, np.r_[np.full(19, NAN), np.full(381, 100.0)], engine)

    def test_a_bar_without_a_price_leaves_a_time_window_at_once(self):
        t = pd.date_range("2024-01-02 14:30", periods=8, freq="1min")
        p = np.array([100.0, NAN] + [100.0] * 6)
        for engine in ENGINES:
            got = averages.backtest(t=t, p=p, v=np.full(8, 10.0), engine=engine)
            self.assert_close(got["time"], np.full(8, 100.0), engine)
            self.assert_close(got["all"], np.where(np.isnan(p), NAN, 100.0), engine)

    def test_ticked_prices_and_a_timeframe(self):
        @signal
        def f(t: Time, p: Price(tick=0.25), v: Volume) -> {"bars": Price, "days": Price}:
            day = timeframe("1D", bar="6h")
            return {"bars": vwap(p, v), "days": vwap(day.last(p), day.sum(v), on=day)}

        t = pd.date_range("2024-01-01", periods=16, freq="6h")
        p = np.where(np.arange(16) // 4 == 1, NAN, 100.25)  # no price on the second day, but volume
        for engine in ENGINES:
            got = f.backtest(t=t, p=p, v=np.full(16, 3.0), engine=engine)
            self.assert_close(got["bars"], np.where(np.isnan(p), NAN, 100.25), engine)
            self.assertEqual(set(got["days"].dropna()), {100.25}, engine)

    def test_without_gaps_nothing_changes(self):
        """The bits of the plain ratio of sums, which is what both functions were before."""
        from weir import cumsum, rolling_sum

        @signal
        def plain(t: Time, p: Price, v: Volume) -> {"all": Price, "time": Price, "count": Price}:
            return {"all": cumsum(p * v) / cumsum(v), "time": rolling_sum(p * v, "5min") / rolling_sum(v, "5min"),
                    "count": rolling_sum(p * v, 5) / rolling_sum(v, 5)}

        for seed in (0, 4, 8):
            us, p, v = data(seed)
            for engine in ENGINES:
                a, b = (s.backtest(t=pd.to_datetime(us, unit="us"), p=p, v=v, engine=engine) for s in (averages, plain))
                self.assertEqual(a.to_numpy().tobytes(), b.to_numpy().tobytes(), engine)

    def test_a_count_window_keeps_its_program(self):
        """`rolling_vwap` over a count was right: its fingerprint, and so its live state, stay."""
        from weir import rolling_sum

        @signal
        def f(p: Price, v: Volume) -> Price:
            return rolling_vwap(p, v, 5)

        ours = f.ir.to_text()

        @signal
        def f(p: Price, v: Volume) -> Price:
            return rolling_sum(p * v, 5) / rolling_sum(v, 5)

        self.assertEqual(ours, f.ir.to_text())

    def test_a_number_as_the_volume(self):
        """An equal weight for every bar that has a price, `Price(tick=)` included."""
        t = pd.date_range("2024-01-02 14:30", periods=7, freq="1min")
        for unit in (Price, Price(tick=0.25)):
            @signal
            def f(t: Time, p: unit):
                return {"all": vwap(p, 1), "time": rolling_vwap(p, 1, "5min"), "half": vwap(p, 0.5),
                        "count": rolling_vwap(p, 1, 2)}

            for p in ([100, NAN, NAN, 100, 100, NAN, 100], [100, NAN, 101.5, 99.25, NAN, 98, 102.75]):
                p = np.array(p, dtype=float)
                ones, has = np.ones(7), ~np.isnan(p)
                every = [exact(p, ones, range(i + 1)) if has[i] else NAN for i in range(7)]
                want = {"all": every, "half": every, "time": [exact(p, ones, range(max(0, i - 4), i + 1))
                                                              for i in range(7)],
                        "count": [exact(p, ones, (i - 1, i)) if i and has[i - 1:i + 1].all() else NAN
                                  for i in range(7)]}
                for engine in ENGINES:
                    got = f.backtest(t=t, p=p, engine=engine)
                    for name, values in want.items():
                        self.assert_close(got[name], values, f"{unit}, {engine}, {name}")

    def test_a_price_that_is_a_number(self):
        @signal
        def f(v: Volume):
            return vwap(100.0, v)
        for engine in ENGINES:
            self.assert_close(f.backtest(v=np.array([3.0, NAN, 5.0]), engine=engine), [100, NAN, 100], engine)

    def test_a_volume_that_is_not_one_is_named(self):
        """The messages speak of the volume, not of how the average is built."""
        for unit, code, words in ((weir.Bool, "W0302", "found a condition"), (weir.Category, "W0209", "`Category` in")):
            for name, build in (("vwap", lambda p, v: vwap(p, v)),
                                ("rolling_sum", lambda p, v: rolling_vwap(p, v, "5min"))):
                with self.assertRaises(weir.WeirError) as e:
                    @signal
                    def f(t: Time, p: Price, v: unit):
                        return build(p, v)
                self.assertEqual(e.exception.codes, [code, code])
                last = e.exception.diagnostics[-1].message
                self.assertIn(words, last)
                self.assertIn(name, last)
                self.assertNotIn("where", str(e.exception.diagnostics[-1].message))

    def test_misuse_is_reported_once(self):
        with self.assertRaises(weir.WeirError) as e:
            @signal
            def f(p: Price, v: Volume) -> Ratio:
                return vwap(p, v)
        self.assertEqual(e.exception.codes, ["W0403"])


if __name__ == "__main__":
    unittest.main()
