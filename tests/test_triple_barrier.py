"""Design 0030, phase 3: triple-barrier labels and meta-labels (LUC-90, D6).

**The label is the outcome of the trade Weir would place**, so the test that matters runs that trade: a strategy that
enters on the row, with ``Orders(frozen=True, stop=from_entry(-lower), target=from_entry(upper))`` and a market exit
decided at the end of the last bar held, through the broker itself, on both engines. Entry price, exit price, exit bar,
reason and return must be the same bits, on random bars with gaps, missing rows, random widths and sides, with and
without a tick grid and costs, and through delistings. Then hand cases, one per rule, and the broker's rules planted
wrong one at a time, each of which the equivalence must catch.
"""

import inspect
import itertools
import os
import sys
import unittest
import unittest.mock
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "python"), HERE]

import weir  # noqa: E402
from test_labels import ENGINES, bars, codes, error, gone, lane, long, same  # noqa: E402
from weir import (Costs, Orders, Price, Ratio, Time, TrainingSet, adjusted, cs_rank, from_entry, lag, lead,  # noqa: E402
                  log_return, rolling_mean, rolling_std, signal, strategy, timeframe, training_set, units, where)
from weir import labels  # noqa: E402
from weir.labels import TripleBarrier, fwd_return, triple_barrier  # noqa: E402

REASONS = {"target": 1.0, "stop": -1.0, "exit": 0.0, "close": 2.0}
SEEDS = int(os.environ.get("WEIR_BARRIER_SEEDS", "6"))


def rough(n, seed, tick=None, missing=0.0):
    """Bars that jump between closes and are wide, so that levels are gapped over and both reached in one bar."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.standard_t(3, n) * 0.012))
    open = np.r_[close[0], close[:-1]] * np.exp(rng.standard_t(3, n) * 0.008)
    top = np.maximum(open, close) * (1 + np.abs(rng.normal(0, 0.012, n)))
    low = np.minimum(open, close) * (1 - np.abs(rng.normal(0, 0.012, n)))
    df = pd.DataFrame({"open": open, "high": top, "low": low, "close": close},
                      index=pd.date_range("2024-01-01", periods=n, tz="UTC"))
    if tick is not None:
        df = (df / tick).round() * tick
        df = df.round(6)
    df[rng.random(n) < missing] = np.nan
    df["up"] = rng.uniform(0.004, 0.05, n)
    df["down"] = rng.uniform(0.004, 0.05, n)
    df.loc[rng.random(n) < 0.05, "up"] = np.inf      # no target
    df.loc[rng.random(n) < 0.05, "down"] = np.nan    # a width still warming up
    df["way"] = rng.choice([1.0, -1.0, 0.0], n, p=[0.45, 0.45, 0.1])
    return df


def labelled(max_bars, costs=None, tick=None, side=True):
    P = Price if tick is None else Price(tick=tick)

    @training_set(name="barriers")
    def f(open: P, high: P, low: P, close: P, up: Ratio, down: Ratio, way: Ratio):
        tb = triple_barrier(open, high, low, upper=up, lower=down, max_bars=max_bars, side=way if side else None,
                            costs=costs)
        return TrainingSet({"one": close / close}, tb._asdict())
    return f


def trades_of(df_or_panel, max_bars, costs, tick, engine, lanes=None):
    """The broker's trades, one row's signal at a time: entries on the rows where ``sig`` is not 0."""
    P = Price if tick is None else Price(tick=tick)
    kw = {} if lanes is None else {"sleeves": lanes}

    @strategy(size=units(1), costs=costs or Costs(), capital=1e6, **kw)
    def trade(open: P, high: P, low: P, close: P, up: Ratio, down: Ratio, sig: Ratio) -> Orders:
        return Orders(entry=sig, frozen=True, stop=from_entry(-down), target=from_entry(up),
                      exit=lag(sig, max_bars) != 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return trade.backtest(df_or_panel, engine=engine).trades


def compare(case, df, max_bars, costs=None, tick=None, engine="python", delists=True):
    """The labels of ``df`` (one instrument, which delists when ``delists``) against the broker's trades, for every
    offset of non-overlapping entries. Returns the barriers seen."""
    ts = labelled(max_bars, costs, tick)
    other = rough(len(df) + 40, 999, tick)  # trades on to the data's end
    panel = long(A=gone(df), Z=other) if delists else None
    seen, real = [], labels._walk
    with unittest.mock.patch.object(labels, "_walk", lambda *a: seen.append(real(*a)) or seen[-1]):
        fr = ts.frame(panel if delists else df, engine=engine, bar="1D")
    got = pd.DataFrame({k: v for k, v in seen[-1].items()},
                       index=(panel if delists else df).index)
    got = got.xs("A", level=1) if delists else got
    reasons = set()
    apart = max_bars + 2
    for offset in range(apart):
        sig = pd.Series(0.0, index=df.index)
        rows = np.arange(offset, len(df), apart)
        sig.iloc[rows] = df["way"].iloc[rows]
        sig[df["down"].isna()] = 0.0  # the label is unknown there; the broker would trade with no stop
        # the broker makes no decision on a bar without prices, so the exit it is asked for there never comes
        limit = rows + max_bars
        blind = [r for r, v in zip(rows, limit) if v < len(df) and np.isnan(df["open"].iloc[v])]
        late = [r for r, v in zip(rows, limit + 1) if v < len(df) and np.isnan(df["open"].iloc[v])]
        entry = [r for r in rows if r + 1 < len(df) and np.isnan(df["open"].iloc[r + 1])]
        skip = set(blind) | set(late) | set(entry)
        sig.iloc[sorted(skip)] = 0.0
        given = df.assign(sig=sig)
        if delists:
            t = trades_of(long(A=given, Z=other.assign(sig=0.0)), max_bars, costs, tick, engine, lanes=2)
            t = t[t["instrument"] == "A"] if len(t) else t
        else:
            t = trades_of(given, max_bars, costs, tick, engine)
        t = t[t["exit_price"].notna()]
        times = list(df.index)
        by_row = {times.index(r.entry_time) - 1: r for r in t.itertuples()}
        for row in np.flatnonzero(sig.to_numpy()):
            lab = got.iloc[row]
            if row not in by_row:
                case.assertTrue(np.isnan(lab["ret"]), f"row {row}: no trade, but the label is {lab.to_dict()}")
                continue
            r = by_row.pop(row)
            what = f"row {row}, max_bars {max_bars}, {costs}, tick {tick}, {engine}"
            case.assertEqual(lab["entry_price"], r.entry_price, what)
            case.assertEqual(lab["exit_price"], r.exit_price, what)
            case.assertEqual(lab["barrier"], REASONS[r.reason], what)
            case.assertEqual(lab["bars"], times.index(r.exit_time) - times.index(r.entry_time), what)
            case.assertEqual(lab["ret"], r.pnl / abs(r.entry_price), what)
            case.assertEqual(lab["label"], 1.0 if r.pnl > 0 else 0.0, what)
            case.assertEqual(lab["known"], (r.exit_time + pd.Timedelta("1D")).value / 1000, what)
            reasons.add(r.reason)
        case.assertEqual(by_row, {}, "trades with no label")
        for row in skip:  # and those rows' labels say nothing unless a barrier came before the missing row
            if row in entry:
                case.assertTrue(np.isnan(got["ret"].iloc[row]))
    return reasons, fr


COSTS = {"none": None, "percent": Costs(commission_pct=0.07, slippage_pct=0.05, half_spread_pct=0.02),
         "amounts": Costs(slippage=0.03, half_spread=0.01, commission_per_unit=0.005, commission_pct=0.1)}
TICKED = {"none": None, "ticks": Costs(slippage_ticks=2, half_spread_ticks=1, commission_per_unit=0.01),
          "rounded": Costs(slippage_pct=0.03, slippage=0.004, commission_pct=0.05)}


class AgainstTheBroker(unittest.TestCase):
    def run_all(self, tick, costs, engines=ENGINES):
        seen = set()
        for seed, (name, c) in itertools.product(range(SEEDS), costs.items()):
            max_bars = (1, 2, 3, 5, 8, 13)[seed % 6]
            for engine in engines:
                with self.subTest(seed=seed, costs=name, max_bars=max_bars, engine=engine):
                    df = rough(150, seed, tick, missing=0.04 if seed % 2 else 0.0)
                    seen |= compare(self, df, max_bars, c, tick, engine, delists=seed % 3 != 0)[0]
        return seen

    def test_prices_off_a_grid(self):
        self.assertEqual(self.run_all(None, COSTS), set(REASONS))

    def test_prices_on_a_grid(self):
        self.assertEqual(self.run_all(0.05, TICKED), set(REASONS))

    def test_a_long_without_a_side_is_a_side_of_one(self):
        """And its label is the barrier, with the return's sign at the time limit."""
        df = rough(200, 5)
        df["way"] = 1.0
        a, b = labelled(4, side=False).frame(df, bar="1D"), labelled(4).frame(df, bar="1D")
        for part in ("ret", "bars", "barrier"):
            same(a._labels[part], b._labels[part])
        by = a._labels["barrier"]
        same(a._labels["label"], np.where(np.isnan(by), np.nan, np.where(by == 0.0, np.sign(a._labels["ret"]), by)))
        same(b._labels["label"], np.where(np.isnan(by), np.nan, a._labels["ret"] > 0))

    def test_the_brokers_rules_planted_wrong(self):
        """Each bug of the design's table, put into the walk's own source: the equivalence must fail."""
        source = inspect.getsource(labels._walk)
        bugs = {
            "the brackets act on the fill bar": ("for k in range(1, spec.max_bars", "for k in range(0, spec.max_bars"),
            "both in one bar: the stop first": ("t_first = high_first == long", "t_first = np.zeros(len(who), bool)"),
            "a gap fills at the level": ("leave(who[gap_b], x[gap_b], -1.0", "leave(who[gap_b], b[gap_b], -1.0"),
            "the levels anchored on the raw open": ("level(price(paid), up, s > 0), level(price(paid), -lo, s < 0)",
                                                    "level(price(raw), up, s > 0), level(price(raw), -lo, s < 0)"),
            "a gap checked before the time limit": ("range(1, spec.max_bars + (1 if spec.closes else 0))",
                                                    "range(1, spec.max_bars + 1)"),
            "the time limit a bar late": ("limit = first + spec.max_bars", "limit = first + spec.max_bars + 1"),
            "the entry on the signal's own open": ("first = i if spec.closes else i + 1", "first = i"),
            "levels not mirrored for a short": ("p * (1.0 + s * v))", "p * (1.0 + v))"),
            "slippage in the trader's favour": ("got = out - s * adverse(out)", "got = out + s * adverse(out)"),
            "a delisting's rows dropped": ("leave(who[fine], c[last[who[fine]]], 2.0, last[who[fine]])",
                                           "leave(who[fine], np.nan * c[last[who[fine]]], 2.0, last[who[fine]])"),
            "the commission charged once": (" - (pay * spec.rate + spec.unit)", ""),
        }
        for name, (right, wrong) in bugs.items():
            with self.subTest(bug=name):
                self.assertEqual(source.count(right), 1, "the walk changed: write the bug again")
                space = dict(vars(labels))
                exec(compile(source.replace(right, wrong), "<planted>", "exec"), space)
                with unittest.mock.patch.object(labels, "_walk", space["_walk"]):
                    with self.assertRaises((AssertionError, KeyError)):
                        for seed in (1, 2):
                            compare(self, rough(150, seed), 5, COSTS["percent"], None)
        for name, (right, wrong) in {
                "levels rounded the wrong way": ("*tick, True),\n                                           "
                                                 "ticks.levels_to_ticks(x, *tick, False)",
                                                 "*tick, False),\n                                           "
                                                 "ticks.levels_to_ticks(x, *tick, True)"),
                "a cost rounded down": ("np.where(x > 0.0, x, 0.0), *tick, True)",
                                        "np.where(x > 0.0, x, 0.0), *tick, False)")}.items():
            with self.subTest(bug=name):
                self.assertEqual(source.count(right), 1, "the walk changed: write the bug again")
                space = dict(vars(labels))
                exec(compile(source.replace(right, wrong), "<planted>", "exec"), space)
                with unittest.mock.patch.object(labels, "_walk", space["_walk"]), self.assertRaises(AssertionError):
                    for seed in (1, 2, 4):
                        compare(self, rough(150, seed, 0.05), 5, TICKED["rounded"], 0.05)
        compare(self, rough(150, 1), 5, COSTS["percent"], None)  # and without a bug it passes


def table(rows, extra=None, start="2024-01-01"):
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float,
                      index=pd.date_range(start, periods=len(rows), tz="UTC"))
    return df.assign(**(extra or {}))


def outcome(rows, *, upper=0.05, lower=0.05, max_bars=3, row=0, panel=None, **kw):
    """The labels of one row, by hand-written bars."""
    @training_set
    def f(open: Price, high: Price, low: Price, close: Price):
        tb = triple_barrier(open, high, low, upper=upper, lower=lower, max_bars=max_bars, **kw)
        return TrainingSet({"one": close / close}, tb._asdict())
    fr = f.frame(rows if panel is None else panel, bar="1D")
    name = None if panel is None else "A"
    return {k: lane(fr, name, k)[row] for k in TripleBarrier._fields}, fr


FLAT = (100, 101, 99, 100)


class HandCases(unittest.TestCase):
    """Entered at 100, the open of the second bar; levels at 105 and 95."""

    def check(self, rows, **want):
        kw = want.pop("kw", {})
        got, fr = outcome(table(rows), **kw)
        for k, v in want.items():
            if isinstance(v, float) and np.isnan(v):
                self.assertTrue(np.isnan(got[k]), f"{k}: {got}")
            else:
                self.assertAlmostEqual(got[k], v, places=12, msg=f"{k}: {got}")
        return fr

    def test_the_target_and_the_stop(self):
        self.check([FLAT, FLAT, (100, 106, 99, 104), FLAT, FLAT], label=1, ret=0.05, bars=1, barrier=1)
        self.check([FLAT, FLAT, FLAT, (100, 101, 94, 96), FLAT], label=-1, ret=-0.05, bars=2, barrier=-1)

    def test_a_gap_through_the_stop_fills_at_the_open(self):
        self.check([FLAT, FLAT, (90, 92, 89, 91), FLAT, FLAT], label=-1, ret=-0.10, bars=1, barrier=-1)
        self.check([FLAT, FLAT, (110, 112, 109, 111), FLAT, FLAT], label=1, ret=0.10, bars=1, barrier=1)

    def test_both_in_one_bar_the_extreme_nearer_the_open_first(self):
        self.check([FLAT, FLAT, (101, 106, 94, 100), FLAT, FLAT], label=1, ret=0.05, barrier=1)   # the high is nearer
        self.check([FLAT, FLAT, (99, 106, 94, 100), FLAT, FLAT], label=-1, ret=-0.05, barrier=-1)
        self.check([FLAT, FLAT, (100, 106, 94, 100), FLAT, FLAT], label=-1, barrier=-1)           # a tie: the low

    def test_a_touch_on_the_entrys_own_bar_does_not_count(self):
        self.check([FLAT, (100, 110, 90, 100), FLAT, FLAT, (102, 103, 101, 102)], label=1, ret=0.02, bars=3, barrier=0)

    def test_the_time_limit(self):
        rows = [FLAT, FLAT, FLAT, FLAT, (98, 99, 97, 98), FLAT]
        self.check(rows, label=-1, ret=-0.02, bars=3, barrier=0)
        self.check(rows, label=0, ret=-0.02, bars=3, barrier=0, kw={"vertical": "zero"})
        self.check([FLAT] * 6, label=0, ret=0, bars=3, barrier=0)
        self.check([FLAT, FLAT, (103, 104, 102, 103)], label=1, ret=0.03, bars=1, barrier=0, kw={"max_bars": 1})

    def test_the_time_limit_and_a_gap_on_one_open_is_the_time_limit(self):
        self.check([FLAT, FLAT, FLAT, FLAT, (90, 91, 89, 90)], label=-1, ret=-0.10, bars=3, barrier=0)
        self.check([FLAT, FLAT, FLAT, FLAT, (110, 111, 109, 110)], label=1, ret=0.10, bars=3, barrier=0)

    def test_known_when_it_ends_not_at_the_limit(self):
        day = pd.Timedelta("1D")
        rows = [FLAT, FLAT, (100, 106, 99, 104), FLAT, FLAT, FLAT]
        fr = self.check(rows, label=1)
        at = fr._index
        self.assertEqual(fr.t1["label"].iloc[0], at[2] + day)
        fr = self.check([FLAT] * 8, label=0)
        self.assertEqual(fr.t1["label"].iloc[0], at[0] + 4 * day + day)  # the end of the limit's bar, 4 rows on

    def test_the_data_end(self):
        fr = self.check([FLAT] * 4, label=np.nan, ret=np.nan, bars=np.nan, barrier=np.nan)
        self.assertEqual(fr.censored["data_end"].tolist(), [4] * 4)
        fr = self.check([FLAT, FLAT, (100, 106, 99, 104)], label=1)  # it ended before the data did
        self.assertEqual(fr.censored["data_end"].tolist(), [2] * 4)

    def test_a_delisting_inside_the_horizon(self):
        a = table([FLAT, FLAT, (100, 102, 98, 97)])
        z = table([FLAT] * 9)
        a = gone(a)
        got, fr = outcome(None, panel=long(A=a, Z=z))
        self.assertEqual((got["label"], got["bars"], got["barrier"]), (-1, 1, 2))
        self.assertAlmostEqual(got["ret"], -0.03)
        self.assertEqual(fr._known["ret"][list(zip(fr._lane, fr._start)).index((0, fr._start[0]))],
                         (a.index[-1] + pd.Timedelta("1D")).value / 1000)
        got, _ = outcome(None, panel=long(A=a, Z=z), row=1)  # entered on the last bar, closed at its close
        self.assertEqual((got["bars"], got["barrier"]), (0, 2))
        self.assertAlmostEqual(got["ret"], -0.03)
        got, fr = outcome(None, panel=long(A=a, Z=z), row=2)  # no next open: no trade
        self.assertTrue(np.isnan(got["ret"]))
        self.assertEqual(fr.censored["delisted"].tolist(), [1] * 4)
        hit = table([FLAT, FLAT, (100, 106, 98, 97)])  # the last bar's levels come before its close
        self.assertEqual(outcome(None, panel=long(A=gone(hit), Z=z))[0]["barrier"], 1)

    def test_missing_bars_and_widths(self):
        gone = (np.nan,) * 4
        self.check([FLAT, gone, FLAT, FLAT, FLAT, FLAT], ret=np.nan)                # nothing to enter at
        self.check([FLAT, FLAT, gone, (100, 106, 99, 104), FLAT], label=1, bars=2)  # a hole on the way is skipped
        self.check([FLAT, FLAT, FLAT, FLAT, gone, FLAT], ret=np.nan)                # no open at the limit
        self.check([gone, FLAT, (100, 106, 99, 104), FLAT, FLAT], ret=np.nan)       # no signal on a bar without prices

        @training_set
        def f(open: Price, high: Price, low: Price, close: Price):
            tb = triple_barrier(open, high, low, upper=rolling_std(log_return(close), 3), lower=0.01, max_bars=2)
            return TrainingSet({"one": close / close}, {"y": tb.ret})
        fr = f.frame(bars(20), bar="1D")
        self.assertTrue(np.isnan(fr._labels["y"][:3]).all())
        self.assertTrue(np.isfinite(fr._labels["y"][3:17]).all())
        self.assertEqual(fr.censored.loc["y"].sum(), int(np.isinf(fr._known["y"]).sum()))
        self.assertTrue((fr._known["y"][:3] == fr._end[:3]).all())  # missing, not unknown

    def test_meta_labels(self):
        up = [FLAT, FLAT, (100, 106, 99, 104), FLAT, FLAT]
        self.check(up, label=1, ret=0.05, kw={"side": 1})
        self.check(up, label=0, ret=-0.05, barrier=-1, kw={"side": -1})  # a short's stop is above
        down = [FLAT, FLAT, (100, 101, 94, 96), FLAT, FLAT]
        self.check(down, label=1, ret=0.05, barrier=1, kw={"side": -1})
        # at the limit: did it make money, after costs?
        still = [FLAT, FLAT, FLAT, FLAT, (100.05, 101, 99, 100)]
        self.check(still, label=1, kw={"side": 1})
        self.check(still, label=0, barrier=0, kw={"side": 1, "costs": Costs(commission_pct=0.1)})
        self.check(still, label=0, kw={"side": 1, "vertical": "zero", "costs": Costs(commission_pct=0.1)})

        @training_set
        def f(open: Price, high: Price, low: Price, close: Price, way: Ratio):
            tb = triple_barrier(open, high, low, upper=0.05, lower=0.05, max_bars=3, side=way)
            return TrainingSet({"one": close / close}, {"y": tb.label, "r": tb.ret})
        fr = f.frame(table([FLAT] * 9, {"way": [0, 1, np.nan, -1, 1, 1, 1, 1, 1]}), bar="1D")
        self.assertEqual([np.isnan(v) for v in fr._labels["y"]], [True, False, True, False, False] + [True] * 4)
        self.assertEqual(fr.censored.loc["y"].tolist(), [4, 0])

    def test_no_barrier_on_one_side(self):
        inf = float("inf")
        rows = [FLAT, FLAT, (100, 150, 99, 140), (140, 141, 90, 95), FLAT]
        self.check(rows, label=-1, barrier=-1, bars=2, kw={"upper": inf})
        self.check([FLAT, FLAT, (100, 101, 60, 70), (70, 120, 69, 110), FLAT], label=1, barrier=1, kw={"lower": inf})

    def test_the_books_own_version(self):
        """Entered at the close, tested on closes: a wick is no touch, and the exit is the close that crossed."""
        kw = {"entry": "close", "path": "close"}
        rows = [FLAT, (100, 120, 80, 101), (101, 108, 100, 107), FLAT, FLAT]
        fr = self.check(rows, label=1, ret=0.07, bars=2, barrier=1, kw=kw)
        self.assertEqual(fr.horizons["label"], 3)
        self.check([FLAT, FLAT, FLAT, (100, 101, 97, 98), FLAT], label=-1, ret=-0.02, bars=3, barrier=0, kw=kw)
        # against the definition, on random closes
        c = bars(300, 3)["close"].to_numpy()
        got = outcome(bars(300, 3), upper=0.02, lower=0.015, max_bars=7, **kw)[1]._labels
        for i in range(300 - 7):
            path = c[i + 1:i + 8] / c[i] - 1
            hits = [j for j, r in enumerate(path) if r >= 0.02 or r <= -0.015]
            j = hits[0] if hits else 6
            self.assertAlmostEqual(got["ret"][i], path[j], places=12)
            self.assertEqual(got["label"][i], (1 if path[j] > 0 else -1) if hits else np.sign(path[j]))
        self.assertTrue(np.isnan(got["ret"][-1]))


class AsLabels(unittest.TestCase):
    def test_what_is_computed_from_one(self):
        """Its outputs are labels like any other: leads, windows, cross-sections and their ``known_at``."""
        lanes = {"A": rough(60, 1), "B": rough(45, 2), "C": rough(60, 3).iloc[::2]}
        for d in lanes.values():
            d["down"] = d["down"].fillna(0.01)

        @training_set
        def f(open: Price, high: Price, low: Price, close: Price, up: Ratio, down: Ratio):
            tb = triple_barrier(open, high, low, upper=up, lower=down, max_bars=5)
            return TrainingSet({"one": close / close}, {
                "ret": tb.ret, "bars": tb.bars, "led": lead(tb.ret, 2), "late": lag(tb.ret, 3), "sum": weir.rolling_sum(tb.ret, 3),
                "scaled": tb.ret / up, "rank": cs_rank(tb.ret), "won": tb.ret > 0,
                "both": tb.ret - fwd_return(open, 3, skip=1), "filled": weir.fillna(tb.ret, 0.0)})
        self.assertEqual(f.horizons, {"ret": 6, "bars": 6, "led": 8, "late": 6, "sum": 6, "scaled": 6, "rank": 6,
                                      "won": 6, "both": 6, "filled": 6})
        for e in ENGINES:
            fr = f.frame(long(**lanes), engine=e, bar="1D")
            y, k = pd.DataFrame(fr._labels, index=fr._index), pd.DataFrame(fr._known, index=fr._index)
            by = y["ret"].groupby(level=1)
            same(y["led"], by.shift(-2))
            same(y["late"], by.shift(3))
            np.testing.assert_allclose(y["sum"], by.transform(lambda s: s.rolling(3).sum()), atol=1e-14)
            same(y["scaled"], y["ret"] / long(**lanes)["up"].reindex(y.index))
            settled = k["ret"].groupby(level=0).transform("max")  # of every instrument there: B's rows stop, and may go on
            np.testing.assert_allclose(y["rank"], y["ret"].groupby(level=0).rank().where(np.isfinite(settled)))
            self.assertGreater(int((y["ret"].notna() & y["rank"].isna()).sum()), 5)
            same(y["won"], (y["ret"] > 0).astype(float).where(y["ret"].notna()))
            same(y["filled"], y["ret"])  # an unknown outcome is not 0
            self.assertTrue((k["ret"] <= k["ret"].groupby(level=1).transform("max")).all())
            np.testing.assert_array_equal(k["rank"], settled)
            want = k["ret"].groupby(level=1).transform(lambda v: v.rolling(3, min_periods=1).max())  # its window's
            np.testing.assert_array_equal(k["sum"][y["sum"].notna()], want[y["sum"].notna()])
            ok = np.isfinite(k["led"])
            np.testing.assert_array_equal(k["led"][ok], k["ret"].groupby(level=1).shift(-2)[ok])

    def test_nothing_after_known_at_matters_and_the_row_it_ends_on_does(self):
        df = rough(120, 8)
        df["down"] = df["down"].fillna(0.01)
        f = labelled(6)
        base = f.frame(df, bar="1D")
        rng, sharp = np.random.default_rng(0), 0
        for cut in range(20, 110, 3):
            now = (df.index[cut] + pd.Timedelta("1D")).value / 1000
            other = df.copy()
            m = rng.uniform(0.5, 2.0, len(df) - cut - 1)
            other.iloc[cut + 1:, :4] = other.iloc[cut + 1:, :4].to_numpy() * m[:, None]
            again = f.frame(other, bar="1D")
            done = base._known["ret"] <= now
            for name in f.labels:
                same(again._labels[name][done], base._labels[name][done])
            np.testing.assert_array_equal(again._known["ret"][done], base._known["ret"][done])
            touched = df.copy()
            touched.iloc[cut, :4] *= 1.3
            again = f.frame(touched, bar="1D")
            at = np.flatnonzero((base._known["ret"] == now) & np.isfinite(base._labels["ret"]))
            sharp += int((again._labels["ret"][at] != base._labels["ret"][at]).sum())
        self.assertGreater(sharp, 10)

    def test_the_bound_and_the_tighter_spans(self):
        ts = labelled(20).frame(rough(300, 4), bar="1D")
        span = (ts.t1["ret"] - ts.t0 - ts.bar) / pd.Timedelta("1D")
        self.assertLessEqual(span.max(), 21)
        self.assertLess(span.median(), 6)  # most end early, so fewer rows are purged than a fixed 21
        from weir.ml import PurgedKFold
        folds = list(PurgedKFold(5, 0).bind(ts).split())
        dropped = sum(len(ts.X) - len(a) - len(b) for a, b in folds)
        self.assertLess(dropped, 8 * 21 * 0.6)

    def test_adjusted_prices(self):
        """Through a 2-for-1 split, on adjusted prices, the outcome is the unsplit instrument's."""
        whole = rough(60, 6)
        whole["down"] = whole["down"].fillna(0.02)
        halves = whole.copy()
        halves.iloc[30:, :4] /= 2.0
        actions = pd.DataFrame({"effective": [whole.index[30]], "known_at": [whole.index[25]], "split": [2.0],
                                "cash": [0.0], "roll": [1.0]})

        @training_set
        def f(t: Time, open: Price, high: Price, low: Price, close: Price, up: Ratio, down: Ratio):
            tb = triple_barrier(adjusted(open), adjusted(high), adjusted(low), upper=up, lower=down, max_bars=5,
                                costs=Costs(commission_pct=0.1))
            return TrainingSet({"one": close / close}, tb._asdict())
        a = f.frame(halves, actions=actions, bar="1D")
        b = f.frame(whole, actions=actions.iloc[:0], bar="1D")
        np.testing.assert_allclose(a._labels["ret"], b._labels["ret"], atol=1e-12)
        same(a._labels["barrier"], b._labels["barrier"])

    def test_one_walk_per_call_and_the_same_labels_on_both_engines(self):
        ts, df = labelled(5, COSTS["percent"]), rough(80, 2)
        real = labels._walk
        with unittest.mock.patch.object(labels, "_walk", side_effect=real) as walk:
            frames = [ts.frame(df, engine=e, bar="1D") for e in ENGINES]
        self.assertEqual(walk.call_count, len(ENGINES))
        for name in ts.labels:
            same(frames[0]._labels[name], frames[-1]._labels[name])


class Refusals(unittest.TestCase):
    def call(self, **kw):
        args = {"upper": 0.02, "lower": 0.02, "max_bars": 5, **kw}

        def make():
            @training_set
            def f(t: Time, open: Price, high: Price, low: Price, close: Price):
                given = {k: v(open, close, t) if callable(v) else v for k, v in args.items()}
                prices = given.pop("prices", (open, high, low))
                return TrainingSet({"m": close / lag(close, 1)}, {"y": triple_barrier(*prices, **given).label})
        return make

    def test_labels_where_the_row_must_know(self):
        """§3.7: widths, the side and the prices themselves."""
        fwd = lambda o, c, t: 2 * abs(lead(c, 3) / c - 1)  # noqa: E731
        for kw in ({"upper": fwd}, {"lower": fwd}, {"side": lambda o, c, t: weir.sign(lead(c, 1) / c - 1)},
                   {"prices": lambda o, c, t: (lead(o, 1), lead(o, 1), lead(o, 1))}):
            with self.subTest(list(kw)):
                self.assertEqual(codes(self.call(**kw)), ["W0108"])
        self.assertIn("a barrier's width is computed from a label", str(error(self.call(upper=fwd))))

    def test_a_label_must_end(self):
        for n in (None, 0, -3, 2.5, True, "5D"):
            with self.subTest(n):
                self.assertEqual(codes(self.call(max_bars=n)), ["W0109"])
        self.assertEqual(codes(self.call(max_bars=lambda o, c, t: c / o)), ["W0109"])
        self.assertEqual(codes(self.call(prices=lambda o, c, t: (timeframe("1W", bar="1D").last(c),) * 3)), ["W0109"])

    def test_the_other_mistakes(self):
        for name, kw in {
                "width 0": {"upper": 0}, "a negative width": {"lower": -0.02}, "a price for a width": {"upper": lambda o, c, t: c},
                "a bool": {"upper": True}, "NaN": {"upper": float("nan")}, "a side of 2": {"side": 2},
                "a price for a side": {"side": lambda o, c, t: c}, "vertical": {"vertical": "none"},
                "half of the book": {"entry": "close"}, "two units": {"prices": lambda o, c, t: (o, c, o / c)},
                "costs": {"costs": 0.001}, "per order": {"costs": Costs(commission_per_order=1.0)},
                "a series cost": {"costs": lambda o, c, t: Costs(slippage=abs(o - c))},
                "ticks off a grid": {"costs": Costs(slippage_ticks=1)}, "negative": {"costs": Costs(slippage=-1.0)},
                "an amount on an adjusted price": {"prices": lambda o, c, t: (adjusted(c),) * 3,
                                                   "costs": Costs(slippage=0.01)}}.items():
            with self.subTest(name):
                self.assertEqual(codes(self.call(**kw)), ["W0405"])
        self.assertEqual(codes(self.call(costs=Costs(slippage_pct=-1.0))), ["W0245"])

    def test_it_never_reaches_a_live_program(self):
        """No ``lag`` makes one an ordinary value, and outside a training set it is W0101."""
        for k in (1, 6, 50):
            def make():
                @training_set
                def f(open: Price, high: Price, low: Price, close: Price):
                    tb = triple_barrier(open, high, low, upper=0.02, lower=0.02, max_bars=5)
                    return TrainingSet({"past": lag(tb.ret, k)}, {"y": tb.ret})
            e = error(make)
            self.assertEqual([d.code for d in e.diagnostics], ["W0108"])
            self.assertIn("never makes a triple-barrier label known", str(e))

        def in_signal():
            @signal
            def f(open: Price, high: Price, low: Price, close: Price):
                return triple_barrier(open, high, low, upper=0.02, lower=0.02, max_bars=5).ret
        self.assertEqual(codes(in_signal), ["W0101"])
        out = []

        @training_set
        def source(open: Price, high: Price, low: Price, close: Price):
            out.extend(triple_barrier(open, high, low, upper=0.02, lower=0.02, max_bars=5))
            return TrainingSet({"m": close / lag(close, 1)}, {"y": out[0]})
        for y in out:
            def thief():
                @signal
                def f(open: Price, high: Price, low: Price, close: Price):
                    return lag(rolling_mean(y, 3), 100)
            self.assertEqual(codes(thief), ["W0108"])

    def test_a_delisting_needs_a_close(self):
        @training_set
        def f(open: Price, high: Price, low: Price):
            tb = triple_barrier(open, high, low, upper=0.02, lower=0.02, max_bars=5)
            return TrainingSet({"m": open / lag(open, 1)}, {"y": tb.ret})
        a, b = (bars(n)[["open", "high", "low"]] for n in (40, 30))
        f.frame(a, bar="1D")
        with self.assertRaisesRegex(ValueError, "add an input `close: Price`"):
            f.frame(long(A=a, B=gone(b)), bar="1D")


if __name__ == "__main__":
    unittest.main()
