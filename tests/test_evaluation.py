"""`information_coefficient` with equal values, and `random_entry_control` with trades that close on their entry's
bar: the two functions of `weir.research` corrected in `weir/evaluation.py`, since `research.py` can't change while the
bull-flag shadow run hashes it."""

import contextlib
import hashlib
import importlib.util
import os
import subprocess
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import weir  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, from_entry, lag, notional, research, strategy,  # noqa: E402
                  where)
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402

NAN = float("nan")


def original():
    """`research.py` on its own, with its own two functions."""
    spec = importlib.util.spec_from_file_location("weir._research_alone", research.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ALONE = original()


def spearman(x, y) -> float:
    """From the definition: Pearson's correlation of the average ranks, as plain sums."""
    def ranks(v):
        return [sum(b < a for b in v) + (sum(b == a for b in v) + 1) / 2 for a in v]
    a, b = ranks(list(x)), ranks(list(y))
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((p - ma) * (q - mb) for p, q in zip(a, b))
    return num / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5


class InformationCoefficient(unittest.TestCase):
    def test_equal_values_share_their_average_rank(self):
        g = np.random.default_rng(0)
        for signal in (g.integers(0, 2, 200), g.integers(-1, 2, 200), np.round(g.normal(size=200)),
                       np.where(np.arange(200) == 7, 1.0, 0.0)):
            returns = g.normal(size=200) + 0.5 * signal
            for r in (returns, np.round(returns)):
                got = research.information_coefficient(signal, r)
                self.assertAlmostEqual(got, spearman(signal, r), places=12)
                order = g.permutation(200)
                self.assertAlmostEqual(research.information_coefficient(signal[order], r[order]), got, places=12)

    def test_it_agrees_with_ic_series(self):
        g = np.random.default_rng(1)
        index = pd.MultiIndex.from_product([pd.date_range("2024", periods=5), range(40)])
        s = pd.Series(g.integers(-1, 2, 200).astype(float), index=index)
        r = pd.Series(g.normal(size=200), index=index)
        each = [research.information_coefficient(s.loc[t], r.loc[t]) for t in index.levels[0]]
        series = research.ic_series(r)(s)
        np.testing.assert_allclose(np.asarray(series, dtype=float), each, rtol=0, atol=1e-12)

    def test_one_value_is_nan(self):
        rising = np.arange(6.0)
        for x, y in ((np.ones(6), rising), (rising, np.ones(6)), (np.full(6, 0.1), rising),
                     (np.r_[1, 1, 1, NAN, 1, 1], rising), (np.r_[0.0, -0.0, 0, 0, 0, 0], rising)):
            for method in ("spearman", "pearson"):
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    self.assertTrue(np.isnan(research.information_coefficient(x, y, method)))

    def test_other_results_keep_every_bit(self):
        g = np.random.default_rng(2)
        for n in (3, 4, 50, 1001):
            s, r = g.normal(size=n), g.standard_t(3, size=n)
            s[5:n:7], r[6:n:11] = NAN, np.inf
            for method in ("spearman", "pearson"):
                self.assertEqual(research.information_coefficient(s, r, method),
                                 ALONE.information_coefficient(s, r, method))
        self.assertTrue(np.isnan(research.information_coefficient([1.0, 2.0], [2.0, 1.0])))
        ties = g.integers(0, 3, 50)  # "pearson" never ranks
        self.assertEqual(research.information_coefficient(ties, s[:50], "pearson"),
                         ALONE.information_coefficient(ties, s[:50], "pearson"))


def bars(seed=3, rows=400) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(g.normal(0, 0.01, rows)))
    o = np.r_[100, c[:-1]] * (1 + g.normal(0, 0.002, rows))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + abs(g.normal(0, 0.004, rows))),
                         "low": np.minimum(o, c) * (1 - abs(g.normal(0, 0.004, rows))), "close": c},
                        index=pd.bdate_range("2015-01-01", periods=rows))


def make(sleeves=None, **exits):
    kw = {"size": notional(10_000), "costs": Costs(commission_pct=0.02), "capital": 10_000}

    @strategy(**kw, **({"sleeves": sleeves} if sleeves else {}))
    def s(open: Price, high: Price, low: Price, close: Price):
        up = close > lag(close, 1)
        return Orders(entry=where(up, 1.0, where(close < 0.995 * lag(close, 1), -1.0, 0.0)), **exits)
    return s


TIGHT = {"stop": from_entry(-0.01), "target": from_entry(0.02)}


class RandomEntryControl(unittest.TestCase):
    def entries_given(self, control, s, data, **kw):
        """What the control gives back, and the sides of the entries it gave each random run."""
        given, real = [], research._entry_column

        def spy(plan, rng, res, frame, cols):
            column = real(plan, rng, res, frame, cols)
            given.append(np.sort(np.asarray(column, dtype=float)[np.asarray(column) != 0]))
            return column
        with mock.patch.object(research, "_entry_column", spy), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return control(s, data, runs=5, seed=4, **kw), given

    def test_every_random_run_gets_every_entry_and_its_side(self):
        one = bars()
        panel = pd.concat({"A": bars(1), "B": bars(2)}, names=["instrument"]).swaplevel().sort_index()
        for sleeves, data in ((None, one), (2, panel)):
            for exits, all_same_bar in (({"exit_on_close": True}, True), ({**TIGHT, "exits_on_fill_bar": True}, False)):
                s = make(sleeves, **exits)
                b = s.backtest(data).bars
                filled = b["entry_price"].notna()
                closed = filled & (b["position"] == 0)
                self.assertTrue(closed.any())
                self.assertEqual(bool(closed[filled].all()), all_same_bar)
                sides = np.sort(np.sign(b["entry_qty"][filled]))
                self.assertEqual(set(sides), {-1.0, 1.0})
                out, given = self.entries_given(research.random_entry_control, s, data)
                self.assertEqual(out["entries"], len(sides))
                self.assertEqual(len(given), 5)
                for column in given:
                    np.testing.assert_array_equal(column, sides)
                self.assertFalse(np.isnan(out["percentile"]))

    def check_same_bar_closes(self, s, data):
        """Some entries close on their own bar, and every random run still gets all of them, with their sides."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = s.backtest(data).bars
        filled = b["entry_price"].notna()
        self.assertTrue((filled & (b["position"] == 0)).any())
        sides = np.sort(np.sign(b["entry_qty"][filled]))
        out, given = self.entries_given(research.random_entry_control, s, data)
        self.assertEqual(out["entries"], len(sides))
        self.assertEqual(len(given), 5)
        for column in given:
            np.testing.assert_array_equal(column, sides)

    def test_an_instrument_delisted_on_its_entry_bar(self):
        """No option set: B's last bar is the one its last order fills on, and the delisting closes it there."""
        @strategy(size=notional(1_000), sleeves=2)
        def s(open: Price, high: Price, low: Price, close: Price, go: Ratio):
            return Orders(entry=go, exit=lag(go, 5) != 0)
        a, b = bars(1).assign(go=0.0), bars(2).iloc[:150].assign(go=0.0)
        for frame, rows in ((a, (20, 60, 300)), (b, (30, 90, 148))):  # B's bars end at 149
            frame.iloc[list(rows), frame.columns.get_loc("go")] = [1.0, -1.0, 1.0]
        self.check_same_bar_closes(s, pd.concat({"A": a, "B": b}, names=["instrument"]).swaplevel().sort_index())

    def test_an_account_rule_that_flattens_on_the_entry_bar(self):
        @strategy(size=notional(50_000), capital=50_000, bar="4h",
                  account_rules=AccountRules(calendar="24/7", tz="UTC", daily_loss=DailyLoss(100)))
        def s(t: Time, open: Price, high: Price, low: Price, close: Price):
            return Orders(entry=where(close > lag(close, 1), 1.0, -1.0), exit=close < lag(close, 3))
        frame = bars(5)
        frame.index = pd.date_range("2024-01-01", periods=len(frame), freq="4h")
        self.check_same_bar_closes(s, frame)

    def test_a_reload_keeps_the_corrected_functions(self):
        """In a process of its own, since a reload replaces the module for every other test."""
        code = ("import importlib, weir, weir.evaluation as e; from weir import research\n"
                "importlib.reload(e); importlib.reload(weir); importlib.reload(weir)\n"
                "assert research.information_coefficient([1, 1, 2, 3], [1, 2, 3, 5]) > 0.9\n"
                "importlib.reload(research); importlib.reload(weir)\n"
                "assert research.information_coefficient.__module__ == 'weir.evaluation'\n"
                "assert research.information_coefficient([1, 1, 1], [1, 2, 3]) != 1.0\n")
        env = {**os.environ, "PYTHONPATH": os.path.dirname(os.path.dirname(weir.__file__))}
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_a_single_run_from_its_definition(self):
        data, s = bars(), make(exit_on_close=True)
        b = s.backtest(data).bars
        side = np.sign(b["entry_qty"][b["entry_price"].notna()].to_numpy())
        g = np.random.default_rng(9)
        entry = np.zeros(len(data))
        entry[g.choice(np.arange(20, len(data) - 1), size=len(side), replace=False)] = g.permutation(side)
        want = s.with_entries().backtest(data, _entry=entry).stats()["sharpe"]
        self.assertEqual(research.random_entry_control(s, data, runs=1, seed=9, start=20)["runs"][0], want)

    def test_other_strategies_keep_every_bit(self):
        panel = pd.concat({"A": bars(1), "B": bars(2)}, names=["instrument"]).swaplevel().sort_index()
        for sleeves, data in ((None, bars()), (2, panel)):
            s = make(sleeves, **TIGHT)
            b = s.backtest(data).bars
            self.assertFalse((b["entry_price"].notna() & (b["position"] == 0)).any())
            new = research.random_entry_control(s, data, runs=8, seed=5, start=10)
            old = ALONE.random_entry_control(s, data, runs=8, seed=5, start=10)
            self.assertEqual(new.pop("runs").tobytes(), old.pop("runs").tobytes())
            self.assertEqual(new, old)

    def test_fragility_s_baseline_row_is_the_control(self):
        s, data = make(exit_on_close=True), bars()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rep = research.fragility(s, data, control=6, seed=2, workers=1)
        want = research.random_entry_control(s, data, runs=6, seed=2)
        row = rep.table.iloc[0]
        self.assertEqual((row["control_pct"], row["control_median"]), (want["percentile"], want["median"]))
        self.assertFalse(np.isnan(want["percentile"]))

    def test_the_same_errors(self):
        flat = bars().assign(close=100.0)
        for control in (research.random_entry_control, ALONE.random_entry_control):
            with self.assertRaisesRegex(ValueError, "need at least one entry"):
                control(make(exit_on_close=True), flat, runs=1)


def blanks(frame, share=0.4, seed=0):
    """The frame with whole rows blank, never the first two."""
    out, g = frame.copy(), np.random.default_rng(seed)
    gone = g.random(len(out)) < share
    gone[:2] = False
    out[gone] = NAN
    return out


@contextlib.contextmanager
def strategy_backtests(profits):
    """Every strategy backtest inside adds its trades' profits to ``profits``."""
    real = weir.Strategy.backtest

    def spy(self, *args, **kw):
        res = real(self, *args, **kw)
        profits.append(res.trades["pnl"].tolist())
        return res
    with mock.patch.object(weir.Strategy, "backtest", spy):
        yield


class RowsWithoutPrices(unittest.TestCase):
    """The strategy decides nothing on a blank row, so a random entry placed there would be lost."""

    def data(self):
        one = blanks(bars(3))
        one.iloc[-4:] = NAN  # and none after the last row with prices
        panel = pd.concat({"A": blanks(bars(1), seed=1), "B": bars(2)}, names=["instrument"])
        return (None, one), (2, panel.swaplevel().sort_index())

    def test_the_single_control_places_every_entry_on_a_row_with_prices(self):
        for sleeves, data in self.data():
            for start in (0, 25):
                s = make(sleeves, **TIGHT)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = s.backtest(data)
                    plan, total = weir.evaluation.entry_plan(res, start)
                self.assertEqual(total, int(res.bars["entry_price"].notna().sum()))
                close = data["close"].to_numpy()
                lanes = [np.arange(len(data))] if sleeves is None else [res._rows[n] for n in res.instruments]
                for (room, _), rows in zip(plan, lanes, strict=True):
                    want = [r for r in rows[start:] if np.isfinite(close[r])][:-1]
                    self.assertEqual(room.tolist(), want)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    old = ALONE.random_entry_control(s, data, runs=3, seed=1, start=start)
                    new = research.random_entry_control(s, data, runs=3, seed=1, start=start)
                self.assertFalse(np.array_equal(old["runs"], new["runs"]))

    def test_the_sweep_s_control_too(self):
        S = sys.modules["weir.sweep"]  # `weir.sweep` is the function
        for sleeves, data in self.data():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = make(sleeves, **TIGHT).backtest(data)
            close = data["close"].to_numpy()
            for start in (0, 25):
                for rows, room, at, offsets, _ in S._shift_plan(res, start, 1):
                    ok = [r for r in rows if np.isfinite(close[r])]
                    self.assertEqual(room.tolist(), [r for r in rows[start:] if np.isfinite(close[r])][:-1])
                    inside = np.isin(at, room)
                    np.testing.assert_array_equal(room[offsets[inside]], at[inside])
                    before = ok.index(room[0]) if len(room) else 0
                    for a, k in zip(at[~inside], offsets[~inside]):  # before `start`: it wraps to the room's end
                        self.assertEqual(k, (ok.index(a) - before) % len(room))

    def test_blank_rows_between_the_prices_change_no_random_run(self):
        """The same rows with blank ones between them: the same entries, on the same prices, in every run."""
        @strategy(size=notional(10_000), capital=10_000)
        def s(open: Price, high: Price, low: Price, close: Price, go: Ratio):
            return Orders(entry=go, **TIGHT)
        dense = bars(3, rows=200)
        dense["go"] = np.where(np.arange(200) % 9 == 4, 1.0, 0.0)
        sparse = pd.DataFrame(NAN, index=pd.date_range("2024", periods=600), columns=dense.columns)
        at = np.sort(np.random.default_rng(0).choice(np.arange(2, 595), 198, replace=False))
        at = np.r_[0, 1, at]
        sparse.iloc[at] = dense.to_numpy()
        runs, final = {}, {}
        for name, data in (("dense", dense), ("sparse", sparse)):
            final[name] = []
            with strategy_backtests(final[name]), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                runs[name] = research.random_entry_control(s, data, runs=6, seed=2, freq=None)
        self.assertEqual(runs["dense"]["entries"], runs["sparse"]["entries"])
        self.assertEqual(len(final["dense"]), 7)  # the strategy's own backtest and the six random ones
        self.assertEqual(final["dense"], final["sparse"])

    def test_too_few_rows_with_prices(self):
        data = bars(3, rows=60)
        s = make(None, exit_on_close=True)
        self.assertGreater(int(s.backtest(data).bars["entry_price"].notna().sum()), 25)
        data.iloc[40:59] = NAN
        with self.assertRaisesRegex(ValueError, "need room for .* only 20 rows with prices can take one"):
            research.random_entry_control(s, data, runs=1, start=20)


class TheFrozenFile(unittest.TestCase):
    def test_research_py_is_as_it_was(self):
        """When the shadow run has stopped and these move into research.py, this test goes with evaluation.py."""
        with open(research.__file__, "rb") as f:
            text = f.read().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(text).hexdigest(),
                         "4e84ec5d89e76247c95b9298e7f195cdcdab1bf3ceb7582fb52cf744da2a267b")

    def test_every_import_gives_the_corrected_functions(self):
        from weir.research import information_coefficient, random_entry_control
        for f in (information_coefficient, random_entry_control, weir.research.information_coefficient):
            self.assertEqual(f.__module__, "weir.evaluation")
        self.assertEqual(research.stats.__module__, "weir.research")


if __name__ == "__main__":
    unittest.main()
