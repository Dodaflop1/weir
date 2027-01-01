"""The quantile-spread report (design 0024, §3.6 and §6.2): ``weir.factor.quantile_report``.

* **An oracle** written here member by member, on random panels with gaps, listings and delistings, both entries.
* **Against ``@portfolio``:** the compounded buckets and spread are the equity of zero-cost portfolios (D10 (2)).
* **No survivorship**, hand cases, the same report from both engines and from a live log, and **planted bugs**.
"""

import inspect
import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, os.path.dirname(__file__))

import weir  # noqa: E402
from test_cross_section import quiet  # noqa: E402
from weir import Category, Price, Ratio, WeirWarning, Weights, cs_bucket, cs_sum, factor, lag, portfolio, where  # noqa: E402
from weir.factor import quantile_report  # noqa: E402

SEEDS = range(12)
K = 3


def panel(seed, n=9, T=36) -> pd.DataFrame:
    """Prices with gaps, listings, delistings and now and then a row without an open or a close."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2024-01-01", periods=T, tz="UTC")
    rows = {}
    for j in range(n):
        first = int(rng.integers(0, T // 2)) if j % 3 == 1 else 0
        last = int(rng.integers(T // 2, T)) if j % 3 == 2 else T
        c = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.04, T)))
        o = c * np.exp(rng.normal(0, 0.02, T))
        for t in range(first, last):
            if rng.random() > 0.08:
                rows[days[t], f"I{j}"] = (o[t], c[t], round(float(rng.normal()), 1))
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["open", "close", "x"]).sort_index()
    df.index = pd.MultiIndex.from_tuples(df.index, names=["time", "instrument"])
    return df


@weir.signal
def bucketed(x: Ratio) -> Category:
    return cs_bucket(x, K, min_count=1)


def mondays(df) -> pd.Series:
    t = df.index.get_level_values(0)
    return pd.Series(t.weekday == 0, index=df.index)


def assigned(df, engine=None) -> pd.Series:
    return quiet(bucketed.backtest, df[["x"]], engine=engine)


def oracle(b, prices, entry, cost, signal) -> dict:
    """The report by definition, one member at a time."""
    times = sorted(prices.index.get_level_values(0).unique())
    px = {i: g.droplevel(1) for i, g in prices.groupby(level=1)}
    starts = [t for t in times if t.weekday() == 0 and t < times[-1]]
    out = {n: [] for n in ("returns", "counts", "missed", "delisted", "turnover", "spread_turnover", "ic")}
    before, drifted = None, {}
    for p, t in enumerate(starts):
        final = p == len(starts) - 1
        end = times[-1] if final else starts[p + 1]
        members = b[b.index.get_level_values(0) == t].droplevel(0).dropna()
        ret, missed, gone = {}, [], []
        for i in members.index:
            g = px[i]
            if entry == "close":
                at, col, stop = t, "close", end
            else:
                at, col = times[times.index(t) + 1], "open"
                stop = end if final else times[times.index(end) + 1]
            if at not in g.index or math.isnan(g[col][at]):
                missed.append(i)
                continue
            known = g["close"].dropna()
            opens = entry == "next_open" and not final
            if opens and stop in g.index and not math.isnan(g["open"][stop]):
                x = g["open"][stop]
            else:
                x = known[known.index < stop].iloc[-1] if opens else known[known.index <= stop].iloc[-1]
            if known.index[-1] < stop:
                gone.append(i)
            ret[i] = x / g[col][at] - 1
        groups = [[i for i in members.index if members[i] == q] for q in range(1, K + 1)]
        out["counts"].append([sum(i in ret for i in m) for m in groups])
        out["returns"].append([np.mean([ret[i] for i in m if i in ret]) if any(i in ret for i in m) else np.nan
                               for m in groups])
        out["missed"].append([sum(i in missed for i in m) for m in groups])
        out["delisted"].append([sum(i in gone for i in m) for m in groups])
        out["turnover"].append([np.nan if before is None or not m else np.mean([i not in before[q] for i in m])
                                for q, m in enumerate(groups)])
        n = out["counts"][-1]
        w = {}
        if n[0] and n[-1]:
            w = {i: s / c for s, c, m in ((1, n[-1], groups[-1]), (-1, n[0], groups[0])) for i in m if i in ret}
        out["spread_turnover"].append(sum(abs(w.get(i, 0) - drifted.get(i, 0)) for i in {*w, *drifted}))
        equity = 1 + sum(v * ret[i] for i, v in w.items())
        drifted = {i: v * (1 + ret[i]) / equity for i, v in w.items()}
        before = groups
        s = signal[signal.index.get_level_values(0) == t].droplevel(0)
        r = pd.Series(ret, dtype=float)
        both = pd.concat([s.reindex(r.index), r], axis=1).dropna()
        out["ic"].append(both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()) if len(both) >= 3 else np.nan)
    r = np.array(out["returns"])
    out["spread"] = r[:, -1] - r[:, 0]
    out["net_spread"] = out["spread"] - cost * np.array(out["spread_turnover"])
    return out


def check_oracle(seeds=SEEDS) -> set:
    bad, seen = set(), {"missed": 0, "delisted": 0}
    for seed in seeds:
        df = panel(seed)
        b = assigned(df)
        for entry in factor.ENTRIES:
            rep = quiet(quantile_report, b, df, rebalance=mondays(df), entry=entry, signal=df["x"], cost=0.002, k=K)
            want = oracle(b, df, entry, 0.002, df["x"])
            for name, w in want.items():
                if not np.allclose(getattr(rep, name).to_numpy(dtype=float), np.array(w, dtype=float), rtol=0,
                                   atol=1e-12, equal_nan=True):
                    bad.add(name)
            seen = {n: v + int(getattr(rep, n).to_numpy().sum()) for n, v in seen.items()}
    return bad if min(seen.values()) > 0 else bad | {f"coverage {seen}"}


def book(kind):
    @portfolio(capital=1.0, long_only=False, max_gross=2.0, fills="close", cost_basis="pre_trade", cash_buffer=0.0,
               absent="last_close")
    def held(open: Price, close: Price, x: Ratio, monday: weir.Bool) -> Weights:
        b = cs_bucket(x, K, min_count=1)

        def leg(q):
            on = where(b == q, 1.0, 0.0)
            return on / cs_sum(on)
        return Weights(leg(K) - leg(1) if kind == "spread" else leg(kind), rebalance=monday)

    return held


def check_portfolios(seeds=SEEDS) -> float:
    """The largest relative difference between the compounded report and the portfolios' equity at the rebalances."""
    worst = 0.0
    for seed in seeds:
        df = panel(seed)
        df = df.dropna()
        rep = quiet(quantile_report, assigned(df), df, rebalance=mondays(df), entry="close", k=K)
        grown = rep.cumulative()
        data = df.assign(monday=mondays(df).astype(float), _delist=0.0)
        for kind in (*range(1, K + 1), "spread"):
            equity = quiet(book(kind).backtest, data).equity
            at = equity.reindex(grown.index).to_numpy()
            worst = max(worst, float(np.max(np.abs(grown[kind].to_numpy() / at - 1.0))))
    return worst


def small() -> tuple:
    """Two rebalances of three instruments over five days, by hand. C's data ends on day 3."""
    days = pd.date_range("2024-01-01", periods=5)
    close = {"A": [10, 11, 12, 13, 14], "B": [20, 20, 18, 18, 9], "C": [5, 6, 8]}
    rows = [(days[t], i, c - 1.0, float(c)) for i, v in close.items() for t, c in enumerate(v)]
    df = pd.DataFrame(rows, columns=["time", "instrument", "open", "close"]).set_index(["time", "instrument"])
    b = pd.Series([2.0, 1.0, 2.0, 1.0, 2.0], index=pd.MultiIndex.from_tuples(
        [(days[0], "A"), (days[0], "B"), (days[0], "C"), (days[3], "A"), (days[3], "B")]))
    return b, df, days


class Report(unittest.TestCase):
    def test_against_the_oracle(self):
        self.assertEqual(check_oracle(), set())

    def test_the_buckets_are_portfolios(self):
        self.assertLess(check_portfolios(), 1e-10)

    def test_by_hand_at_the_close(self):
        b, df, days = small()
        rep = quantile_report(b, df, entry="close")
        # day 1 to day 4: A 13/10, C 8/5 (its last close); B 18/20. Day 4 to 5: B 9/18, A 14/13
        np.testing.assert_allclose(rep.returns.to_numpy(), [[-0.1, (0.3 + 0.6) / 2], [14 / 13 - 1, -0.5]], atol=1e-15)
        self.assertEqual(rep.delisted.to_numpy().tolist(), [[0, 1], [0, 0]])
        self.assertEqual(rep.turnover.iloc[1].tolist(), [1.0, 1.0])
        self.assertEqual(rep.spread_turnover.iloc[0], 2.0)
        self.assertEqual(rep.cumulative().index.tolist(), [days[0], days[3], days[4]])

    def test_by_hand_at_the_next_open(self):
        b, df, _ = small()
        rep = quantile_report(b, df)
        # entered at day 2's opens (A 10, B 19, C 5), out at day 5's (A 13, B 8), C at its last close, 8
        np.testing.assert_allclose(rep.returns.iloc[0], [8 / 19 - 1, (0.3 + 0.6) / 2], atol=1e-15)
        # the last period: in at day 5's opens, out at day 5's closes
        np.testing.assert_allclose(rep.returns.iloc[1], [14 / 13 - 1, 9 / 8 - 1], atol=1e-15)

    def test_a_delisted_instrument_is_not_dropped(self):
        b, df, _ = small()
        without = df.index.get_level_values(1) != "C"
        some = quantile_report(b[b.index.get_level_values(1) != "C"], df[without], entry="close")
        self.assertNotEqual(some.returns.iloc[0, 1], quantile_report(b, df, entry="close").returns.iloc[0, 1])

    def test_an_instrument_that_cannot_be_entered(self):
        b, df, days = small()
        for lost in (df.drop((days[1], "A")), df.assign(open=df["open"].where(df.index != (days[1], "A")))):
            rep = quantile_report(b, lost)
            self.assertEqual((rep.missed.iloc[0, 1], rep.counts.iloc[0, 1]), (1, 1))
            self.assertAlmostEqual(rep.returns.iloc[0, 1], 0.6)
        b = pd.concat([b, pd.Series([1.0], index=pd.MultiIndex.from_tuples([(days[0], "Z")]))])
        self.assertEqual(quantile_report(b, df).missed.iloc[0, 0], 1)

    def test_both_engines_and_live(self):
        df = panel(3)
        engines = ["python"] + (["rust"] if weir.engine() == "rust" else [])
        reports = [quiet(quantile_report, assigned(df, e), df, k=K) for e in engines]
        live = bucketed.live(universe=[])
        quiet(live.warmup, df[["x"]])
        reports.append(quiet(quantile_report, quiet(bucketed.backtest, live.log), df, k=K))
        for rep in reports[1:]:
            pd.testing.assert_frame_equal(rep.returns, reports[0].returns, check_exact=True, check_index_type=False)
            pd.testing.assert_frame_equal(rep.summary(), reports[0].summary(), check_exact=True)

    def test_summary(self):
        df = panel(1)
        rep = quiet(quantile_report, assigned(df), df, rebalance=mondays(df), k=K, signal=df["x"])
        s = rep.summary()
        self.assertEqual(list(s.index), ["Q1", "Q2", "Q3", "Q3-Q1"])
        self.assertEqual(rep.periods, 52)
        r = rep.returns[2].dropna()
        self.assertAlmostEqual(s.loc["Q2", "mean"], r.mean())
        self.assertAlmostEqual(s.loc["Q2", "t"], r.mean() / r.sem())
        self.assertAlmostEqual(s.loc["Q2", "annualised"], (1 + r).prod() ** (52 / len(r)) - 1)
        spread = rep.spread.dropna()
        self.assertAlmostEqual(s.loc["Q3-Q1", "sharpe"], spread.mean() / spread.std() * math.sqrt(52))
        self.assertLess(s.loc["Q3-Q1", "sharpe_lo"], s.loc["Q3-Q1", "sharpe"])
        b, prices, _ = small()
        up = quantile_report(b[:3], prices, entry="close", periods=100)
        self.assertEqual((up.periods, up.summary().loc["Q2-Q1", "monotonicity"]), (100, 1.0))

    def test_rebalances_per_year(self):
        def periods(days):
            index = pd.MultiIndex.from_product([days, ["A", "B"]])
            px = pd.DataFrame({"open": 1.0, "close": 1.0}, index=index)
            return quantile_report(pd.Series([1.0, 2.0] * len(days), index=index), px).periods

        weekdays = pd.bdate_range("2021-01-01", "2024-12-31")
        self.assertEqual(periods(weekdays), 261)
        self.assertEqual(periods(weekdays[weekdays.weekday == 0]), 52)
        self.assertEqual(periods(pd.date_range("2021-01-01", "2024-12-31")), 365)
        session = pd.DatetimeIndex([d + pd.Timedelta(hours=h) for d in weekdays for h in range(10, 17)])
        self.assertAlmostEqual(periods(session), 261 * 7, delta=5)
        self.assertEqual(periods(pd.to_datetime(["2024-01-01", "2024-01-08"])), 52)  # one period
        self.assertAlmostEqual(periods(pd.to_datetime(["2018-01-01", "2020-01-01", "2022-01-01", "2024-01-01"])), 0.5,
                               delta=0.001)

    def test_a_gain_too_large_to_annualise(self):
        """Ten one-minute bars, one bucket up 0.2% a bar: infinite over a year, without an error or a warning."""
        minutes = pd.date_range("2024-01-02 10:00", periods=10, freq="min")
        index = pd.MultiIndex.from_product([minutes, ["A", "B"]])
        up = 100 * 1.002 ** np.arange(10)
        px = pd.DataFrame({"open": np.column_stack([np.full(10, 50.0), up]).ravel()}, index=index)
        rep = quantile_report(pd.Series([1.0, 2.0] * 10, index=index), px.assign(close=px["open"]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s = rep.summary()
        self.assertEqual(s.loc["Q2", "annualised"], math.inf)
        self.assertEqual(s.loc["Q1", "annualised"], 0.0)

    def test_a_late_action_is_no_news_to_a_report(self):
        days = pd.date_range("2024-01-01", periods=5)
        index = pd.MultiIndex.from_product([days, ["A", "B"]])
        px = pd.DataFrame({"open": [100.0, 50.0] * 2 + [50.0, 50.0] * 3}, index=index)
        table = pd.DataFrame({"instrument": ["A", "B", "B"], "effective": [days[2], days[1], days[3]],
                              "announced": [days[3], days[1], days[3]], "kind": ["split", "dividend", "roll"],
                              "value": [2.0, 5.0, 1.5]})
        with self.assertWarnsRegex(WeirWarning, "W0911"):  # it is late, as a split column says
            weir.actions.split_column(px, table)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rep = quantile_report(pd.Series([1.0, 2.0] * 5, index=index), px.assign(close=px["open"]), actions=table)
        self.assertTrue((rep.returns == 0.0).all().all())  # the dividend and the roll are ignored

    def test_the_summary_leaves_out_empty_periods(self):
        """Before a signal has warmed up its buckets are empty: no return, not a return of 0."""
        df = panel(1, T=120)
        b, flag = assigned(df), mondays(df)
        warm = b.where(df.index.get_level_values(0) >= pd.Timestamp("2024-03-01", tz="UTC"))
        s = quiet(quantile_report, warm, df, rebalance=flag, k=K)
        self.assertGreater(int(s.spread.isna().sum()), 5)
        short = quiet(quantile_report, warm, df, k=K, periods=52,
                      rebalance=flag & (df.index.get_level_values(0) >= pd.Timestamp("2024-03-01", tz="UTC")))
        pd.testing.assert_frame_equal(s.summary(), short.summary())
        self.assertEqual(s.summary().loc["Q3-Q1", "periods"], s.spread.notna().sum())

    def test_splits(self):
        """Prices as they traded and the splits give the report on split-adjusted prices."""
        df = panel(2)
        b, flag = assigned(df), mondays(df)
        times = df.index.get_level_values(0).unique()
        splits = [("I0", times[9], 2.0), ("I0", times[20], 0.1), ("I3", times[14], 3.0), ("I2", times[7], 2.0)]
        raw = df.copy()
        for inst, at, q in splits:
            raw.loc[(raw.index.get_level_values(1) == inst) & (raw.index.get_level_values(0) >= at), ["open", "close"]] /= q
        table = pd.DataFrame({"instrument": [i for i, _, _ in splits], "effective": [t for _, t, _ in splits],
                              "kind": "split", "value": [q for *_, q in splits]})
        for entry in factor.ENTRIES:
            want = quiet(quantile_report, b, df, rebalance=flag, entry=entry, k=K, signal=df["x"])
            got = quiet(quantile_report, b, raw.sample(frac=1, random_state=0), rebalance=flag, entry=entry, k=K,
                        signal=df["x"], actions=table)
            np.testing.assert_allclose(got.returns, want.returns, atol=1e-12)
            np.testing.assert_allclose(got.ic, want.ic, atol=1e-12)
            unaware = quiet(quantile_report, b, raw, rebalance=flag, entry=entry, k=K)
            self.assertGreater(np.nanmax(np.abs(unaware.returns.to_numpy() - want.returns.to_numpy())), 0.05)

    def test_an_entry_price_that_is_none(self):
        """An infinite, zero or negative open is no price: missed, and out of the rank correlation too."""
        days = pd.date_range("2024-01-01", periods=3)
        index = pd.MultiIndex.from_product([days, list("ABCD")])
        px = pd.DataFrame({"open": 10.0, "close": [10.0] * 8 + [11.0, 12.0, 13.0, 99.0]}, index=index)
        b, score = (pd.Series(v, index=index[:4]) for v in ([1.0, 1.0, 2.0, 2.0], [1.0, 2.0, 3.0, -9.0]))
        for bad in (np.inf, -np.inf, 0.0, -5.0, np.nan):
            px.loc[(days[1], "D"), "open"] = bad
            rep = quantile_report(b, px, signal=score)
            self.assertEqual((rep.missed.iloc[0, 1], rep.counts.iloc[0, 1]), (1, 1))
            np.testing.assert_allclose(rep.returns.iloc[0], [0.15, 0.3])
            self.assertAlmostEqual(rep.ic.iloc[0], 1.0)  # of A, B and C

    def test_a_ruined_spread(self):
        b, df, days = small()
        df.loc[(days[3], "A"), "close"] = 50.0
        with self.assertWarnsRegex(WeirWarning, "W0910"):
            quantile_report(b.replace({1.0: 2.0, 2.0: 1.0}), df, entry="close").summary()

    def test_empty_buckets_warn(self):
        b, df, _ = small()
        with self.assertWarnsRegex(WeirWarning, r"W0921: buckets that are empty in more than 5% of the 2 periods: 3 \(100%\)"
                                   ) as w:
            rep = quantile_report(b, df, k=3)
        self.assertEqual(w.filename, __file__)
        self.assertTrue(rep.returns[3].isna().all() and rep.spread.isna().all())
        self.assertEqual(rep.cumulative()["spread"].tolist(), [1.0] * 3)

    def test_what_it_refuses(self):
        b, df, days = small()
        for change, text in (({"entry": "open"}, "entry="), ({"k": 1}, "k=1"), ({"cost": -1}, "cost="),
                             ({"rebalance": pd.Series([True], index=days[-1:])}, "no rebalance")):
            with self.assertRaisesRegex(ValueError, text):
                quantile_report(b, df, **change)
        for bad, text in ((b - 1, "counts from 0"), (b + 0.5, "whole numbers"), (b * np.nan, "no bucket"),
                          (pd.concat([b, b]), "two values")):
            with self.assertRaisesRegex(ValueError, text):
                quantile_report(bad, df)
        with self.assertRaisesRegex(KeyError, "open"):
            quantile_report(b, df[["close"]])
        with self.assertRaisesRegex(ValueError, "two rows"):
            quantile_report(b, pd.concat([df, df]))
        with self.assertRaises(TypeError):
            quantile_report(b.droplevel(1), df)
        for args, name in (((b.swaplevel(), df), "buckets"), ((b, df.swaplevel()), "prices")):
            with self.assertRaisesRegex(ValueError, f"`{name}`.*indexed by"):
                quantile_report(*args)

    def test_a_rebalance_column_is_any_instruments(self):
        b, df, days = small()
        flag = pd.Series(0.0, index=df.index)
        flag[(days[0], "B")] = 1.0
        rep = quantile_report(b, df, rebalance=flag)
        self.assertEqual(rep.returns.index.tolist(), [days[0]])
        by_time = pd.Series([True, False, False, False, False], index=days)
        pd.testing.assert_frame_equal(quantile_report(b, df, rebalance=by_time).returns, rep.returns,
                                      check_freq=False)


def planted(owner, name, old, new):
    src = inspect.getsource(getattr(owner, name))
    assert src.count(old) == 1, old
    space: dict = {}
    exec(inspect.cleandoc("\n" + src).replace(inspect.cleandoc(old), inspect.cleandoc(new)), vars(factor), space)  # noqa: S102
    return mock.patch.object(owner, name, space[name])


class PlantedBugs(unittest.TestCase):
    def test_delisted_members_dropped(self):
        with planted(factor._Grid, "returns", "missed = ~((E > 0.0) & np.isfinite(E))", "missed = ~(E > 0.0) | delisted"):
            self.assertIn("returns", check_oracle())
            self.assertGreater(check_portfolios(), 1e-10)

    def test_next_open_entering_at_the_decision(self):
        with planted(factor._Grid, "returns", "i, x = after[period], out[period]",
                     "i, x = after[period] - 1, out[period]"):
            self.assertIn("returns", check_oracle())

    def test_turnover_without_drift(self):
        with planted(factor, "_book_turnover", "drifted[:-1]", "book[:-1]"):
            self.assertIn("spread_turnover", check_oracle())


if __name__ == "__main__":
    unittest.main()
