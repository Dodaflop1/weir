"""A live object's history loaded in parts (LUC-171): what each part's result says about its trades, against a single
backtest of the whole history.

``excursions()`` and ``costs()`` of a part read bars before it: a trade it entered on its first bar was decided, its stop
included, at the last close of the part before. They must give a single backtest's rows for every trade entered in the
part, wherever the history is cut.

A position held when a part begins was entered before it, and nothing says how: it is in neither ``trades`` nor
``open_trades``, and ``carried_in`` lists it. So every trade of the single backtest is in exactly one part's trades, or was
held across a cut: then it is in the ``open_trades`` of the part it began in and the ``carried_in`` of the later ones.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_split_trades as st  # noqa: E402
import weir  # noqa: E402
from test_broker_splits import pf_panel, pf_split, random_pf  # noqa: E402
from test_excursions import quiet, single_cases  # noqa: E402
from weir import (Bool, Capacity, Costs, Events, Orders, Price, Ratio, Time, Volume, lag, limit, rolling_mean,  # noqa: E402
                  units, where)

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
KEEP = ["side", "entry_price", "pnl", "fill_price", "mae", "mfe", "mae_pct", "mfe_pct", "stop_distance", "mae_r", "mfe_r"]


def day_bars(rows, **cols):
    """Open, high, low, close per day, and other columns."""
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], dtype=float,
                        index=pd.date_range("2024-01-01", periods=len(rows))).assign(**cols)


def second_part(s, df, k, engine, universe=None, **tables):
    live = s.live(engine=engine) if universe is None else s.live(engine=engine, universe=universe)
    quiet(live.warmup, df.iloc[:k], **tables)
    return quiet(live.warmup, df.iloc[k:])


def random_bars(seed, n=60):
    rng = np.random.default_rng(seed)
    c = 50.0 + np.cumsum(rng.integers(-3, 4, n))
    o = c + rng.integers(-1, 2, n)
    return day_bars(np.stack([o, np.maximum(o, c) + 1, np.minimum(o, c) - 1, c], axis=1))


class Excursions(unittest.TestCase):
    def test_bought_and_stopped_on_the_parts_first_bar(self):
        # the smallest case that raised: decided at the last close of part 1, filled and stopped on part 2's first bar
        df = day_bars([[10, 10, 10, 10], [10, 10, 10, 10], [10, 11, 8, 9], [10, 11, 10, 10]], e=[0., 1., 0., 0.], sl=9.)

        @weir.strategy(capital=1000.0, size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, e: Bool, sl: Price) -> Orders:
            return Orders(entry=where(e, 1.0, 0.0), stop=sl, exits_on_fill_bar=True)
        for engine in ENGINES:
            x = second_part(s, df, 2, engine).excursions(df.iloc[2:]).iloc[0]
            self.assertEqual((x["mae"], x["mfe"], x["stop_distance"], x["mae_r"], x["mfe_r"]), (9.0, 11.0, 1.0, -1.0, 1.0))

    def test_the_stop_of_a_trade_entered_on_the_parts_first_bar(self):
        # without fill-bar exits nothing raised, but the trade had no stop distance
        df = day_bars([[10, 10, 10, 10], [10, 10, 10, 10], [10, 11, 10, 10], [10, 11, 8, 9]], e=[0., 1., 0., 0.], sl=9.)

        @weir.strategy(capital=1000.0, size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price, e: Bool, sl: Price) -> Orders:
            return Orders(entry=where(e, 1.0, 0.0), stop=sl)
        for engine in ENGINES:
            x = second_part(s, df, 2, engine).excursions(df.iloc[2:]).iloc[0]
            self.assertEqual((x["stop_distance"], x["mae_r"]), (1.0, -1.0))

    def test_a_resting_order_from_before_the_part(self):
        # a limit placed three bars before it fills. Its R is the stop read at the last close before the fill, which
        # nothing holds when the part begins there: blank, unless the stop never changes
        df = day_bars([[10, 10, 10, 10]] * 3 + [[10, 10, 8, 9], [9, 9, 5, 5]], e=[1., 0., 0., 0., 0.],
                      sl=[7., 7., 6., 6., 6.])

        def make(given):
            @weir.strategy(capital=1000.0, size=units(1))
            def s(open: Price, high: Price, low: Price, close: Price, e: Bool, sl: Price) -> Orders:
                return Orders(entry=where(e, 1.0, 0.0), entry_type=limit(close - 2.0),
                              stop=sl if given else weir.from_entry(0.25))
            return s
        for given, want in ((False, [2.0] * 3), (True, [2.0, 2.0, np.nan])):
            s = make(given)
            self.assertEqual(quiet(s.backtest, df).excursions(df)["stop_distance"].tolist(), [2.0])
            for engine in ENGINES:
                got = [second_part(s, df, k, engine).excursions(df.iloc[k:])["stop_distance"].iloc[0] for k in (1, 2, 3)]
                np.testing.assert_array_equal(got, want)

    def test_every_entry_type_at_every_cut(self):
        # resting entries of each type, with and without expire=, and a stop that changes from bar to bar: the backtest's
        # stop distance, or a blank, never another one. Blank only for an entry that rested when the part began and
        # filled on its first bar; with expire= the broker counts its age, so one placed at the last close is known
        blank = first = known = 0
        for seed in range(6):
            df = random_bars(40 + seed, 45)
            df["go"], df["out"] = (np.random.default_rng(seed).random((2, len(df))) < .3).astype(float)
            for kind in ("market", "limit", "stop", "stop_limit"):
                for expire in (None, 4) if kind != "market" else (None,):
                    for keep in ({}, {"frozen": True}):
                        @weir.strategy(capital=1000.0, size=units(1))
                        def s(open: Price, high: Price, low: Price, close: Price, go: Bool,
                              out: Bool) -> Orders:
                            how = {"market": {}, "limit": {"entry_type": limit(close - 2.0)},
                                   "stop": {"entry_type": weir.stop(close + 2.0)},
                                   "stop_limit": {"entry_type": weir.stop_limit(close + 2.0, close + 3.0)}}[kind]
                            more = {"expire": expire} if expire else {}
                            return Orders(entry=where(go, 1.0, 0.0), exit=out, stop=rolling_mean(low, 3) - 5.0, **how,
                                          **more, **keep)
                        full = s.backtest(df).excursions(df)
                        engine = ENGINES[seed % len(ENGINES)]
                        for k in range(4, len(df), 1 if seed < 2 else 3):
                            got = second_part(s, df, k, engine).excursions(df.iloc[k:])
                            want = full[full["entry_bar"] >= k]
                            a, b = got["stop_distance"].to_numpy(), want["stop_distance"].to_numpy()
                            lost = np.isnan(a) & ~np.isnan(b)
                            msg = (seed, kind, expire, keep, k)
                            np.testing.assert_array_equal(a[~lost], b[~lost], err_msg=str(msg))
                            on_first = got["entry_bar"].to_numpy() == 0
                            self.assertTrue(on_first[lost].all(), msg)
                            if kind == "market" or keep:
                                self.assertFalse(lost.any(), msg)
                            blank += int(lost.sum())
                            first += int(on_first.sum())
                            known += int((on_first & ~lost).sum()) if expire and not keep else 0
        self.assertGreater(min(blank, first - blank, known), 10, (blank, first, known))

    def test_a_stop_entry_whose_age_is_not_counted(self):
        # the review's case: placed on bar 0, filled on bar 3, where the part begins. Its stop was read at bar 0 and the
        # backtest's R is bar 2's: not the 10.0 the waiting order holds
        df = day_bars([[100, 101, 99, 100], [101, 102, 100, 101], [102, 103, 101, 103], [104, 106, 103, 105],
                       [105, 106, 90, 91]], go=[1., 0., 0., 0., 0.])
        for how in (lambda c: weir.stop(c * 0 + 105.0), lambda c: weir.stop_limit(c * 0 + 105.0, c * 0 + 106.0)):
            @weir.strategy(capital=1000.0, size=units(1))
            def s(open: Price, high: Price, low: Price, close: Price, go: Bool) -> Orders:
                return Orders(entry=where(go, 1.0, 0.0), entry_type=how(close), stop=close - 5.0)
            self.assertEqual(s.backtest(df).excursions(df)["stop_distance"].tolist(), [7.0])
            for engine in ENGINES:
                x = second_part(s, df, 3, engine).excursions(df.iloc[3:]).iloc[0]
                self.assertTrue(np.isnan(x[["stop_distance", "mae_r", "mfe_r"]].to_numpy(dtype=float)).all())

    def test_a_stop_from_an_indicator_at_every_cut(self):
        # the stop's average needs the bars before the part: read from the part alone, it is another stop or none
        @weir.strategy(capital=1000.0, size=units(1))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > weir.lag(close, 1), 1.0, 0.0), stop=rolling_mean(low, 5) - 1.0,
                          exits_on_fill_bar=True)
        df = random_bars(1)
        full = s.backtest(df).excursions(df)
        self.assertGreater(len(full), 5)
        for engine in ENGINES:
            for k in range(1, len(df)):
                self.same_rows(second_part(s, df, k, engine).excursions(df.iloc[k:]), full[full["entry_bar"] >= k], (engine, k))

    def same_rows(self, got, want, msg):
        self.assertEqual(len(got), len(want), msg)
        for c in KEEP:
            np.testing.assert_array_equal(got[c].to_numpy(), want[c].to_numpy(), err_msg=f"{msg} {c}")

    def cases(self):
        for name, s, df, _ in single_cases()[::2]:
            yield name, s, df
        for label, s, df, tick, rng in st.Strategies().cases(free=False):
            if label[1] % 3 == 0 or label[1] >= 500:
                yield label, s, st.with_splits(df, rng, [2.0, 3.0, 1.0 / 3.0, 0.5, 1.5], tick)[0]

    def test_random_strategies(self):
        # limits, stops, trails, margin and liquidations, capacity, ticks, with and without splits, one and many instruments
        n = first = 0
        for i, (label, s, df) in enumerate(self.cases()):
            panel = df.index.nlevels == 2
            if panel:
                df = df.sort_index(level=0, sort_remaining=False, kind="stable")
                t = df.index.get_level_values(0)
                last = pd.Series(t).groupby(df.index.get_level_values(1).to_numpy()).transform("max").to_numpy()
                df = df.assign(_delist=((t == last) & (last < t.max())).astype(float))
            res = quiet(s.backtest, df)
            full, costs = quiet(res.excursions, df), quiet(res.costs)
            times = df.index.get_level_values(0) if panel else df.index
            rng = np.random.default_rng(i)
            entries = pd.Index(full["entry_time"]) if "entry_time" in full else df.index[full["entry_bar"]]
            cuts = list(pd.unique(entries))[:3] + list(times[rng.integers(1, len(df), 2)])
            for cut in cuts:
                k = int(np.searchsorted(times, cut))
                if k == 0:
                    continue
                universe = sorted(set(df.index.get_level_values(1))) if panel else None
                part = second_part(s, df, k, ENGINES[i % len(ENGINES)], universe)
                got = quiet(part.excursions, df.iloc[k:])
                want = full[np.asarray(entries >= cut)]
                if panel:  # trades entered together are in lane order too
                    got, want = (x.sort_values(["entry_time", "instrument"], kind="stable") for x in (got, want))
                self.same_rows(got, want, (label, cut))
                n += len(want)
                first += int(np.asarray(entries == cut).sum())
                own = [df.xs(name, level=1).index for name in costs["instrument"]] if panel else [df.index] * len(costs)
                c = costs[np.array([index[e] >= cut for index, e in zip(own, costs["entry_bar"])], dtype=bool)]
                paid = quiet(part.costs)["total"]  # by instrument in lane order, which is each run's own
                np.testing.assert_allclose(np.sort(paid), np.sort(c["total"]), rtol=1e-9, atol=1e-9, err_msg=str(label))
        self.assertGreater(n, 1000)
        self.assertGreater(first, 100)

    def test_events_queued_before_the_part(self):
        # the stop comes from a table given with part 1: part 2's excursions read it from the state part 1 left
        @weir.strategy(capital=1000.0, size=units(1), sleeves=2)
        def s(t: Time, open: Price, high: Price, low: Price, close: Price, e: Bool,
              risk: Events(d=Price, bar="1D")) -> Orders:
            return Orders(entry=where(e, 1.0, 0.0), stop=close - risk.d)
        one = day_bars([[10, 11, 9, 10]] * 6, e=[0., 0., 1., 0., 0., 0.])
        one["low"] = [9., 9., 9., 9., 6., 9.]
        df = pd.concat({"A": one, "B": one}).swaplevel().sort_index()
        df.index.names = ["timestamp", "instrument"]
        known = one.index[[0, 2]] + pd.Timedelta(hours=9)
        table = pd.DataFrame({"instrument": ["A", "B", "A", "B"], "known_at": known.repeat(2), "d": [3., 2., 2., 3.]})
        want = quiet(s.backtest, df, risk=table).excursions(df, risk=table)["stop_distance"].tolist()
        self.assertEqual(want, [2.0, 3.0])
        for engine in ENGINES:
            live = s.live(universe=["A", "B"], engine=engine)
            quiet(live.warmup, df.iloc[:6], risk=table)
            got = quiet(live.warmup, df.iloc[6:], risk=table.iloc[:0])
            self.assertEqual(got.excursions(df.iloc[6:], risk=table.iloc[:0])["stop_distance"].tolist(), want)

    def test_after_a_restart(self):
        # the state comes from a snapshot: the same table as without the restart
        @weir.strategy(capital=1000.0, size=units(1), costs=Costs(slippage=0.25))
        def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=where(close > weir.lag(close, 1), 1.0, 0.0), stop=rolling_mean(low, 5) - 1.0)
        df = random_bars(2)
        for engine in ENGINES:
            for k in range(1, len(df), 7):
                live = s.live(engine=engine)
                live.warmup(df.iloc[:k])
                again = weir.load_state(s, live.state_bytes(), engine=engine)
                a, b = (x.warmup(df.iloc[k:]).excursions(df.iloc[k:]) for x in (live, again))
                pd.testing.assert_frame_equal(a, b, check_exact=True)


def delisted(df):
    """The panel by time with its delisting flags, which a warmup reads from the data."""
    df = df.sort_index(level=0, sort_remaining=False, kind="stable")
    t = pd.Series(df.index.get_level_values(0))
    last = t.groupby(df.index.get_level_values(1).to_numpy()).transform("max")
    return df.assign(_delist=((t == last) & (last < t.max())).to_numpy(dtype=float))


def every_cut(s, df, engine):
    """(the first time of the second part, the first part's result, the second's) for every place to cut ``df``: the
    second part on the live object restored from its state there, in turn with the object itself carrying on."""
    panel = df.index.nlevels == 2
    times = df.index.get_level_values(0)
    kw = {"universe": sorted(set(df.index.get_level_values(1)))} if panel else {}
    starts = [int(np.searchsorted(times, t)) for t in times.unique()]
    for k in starts[1:]:
        live = s.live(engine=engine, **kw)
        one = quiet(live.warmup, df.iloc[:k])
        if k % 2:
            live = weir.load_state(s, live.state_bytes(), engine=engine, **kw,
                                   **({"instruments": live.instruments} if panel else {}))
        yield times[k], one, quiet(live.warmup, df.iloc[k:])


class CarriedIn(unittest.TestCase):
    def test_the_report(self):
        # the 50 sold in part 2 were bought in part 1: not a short opened by the sale
        px = [10., 10., 11., 12., 12., 12.]
        t = pd.date_range("2024-01-01", periods=6)
        df = pd.DataFrame(dict(open=px, close=px, w=[.5, 0, 0, 0, 0, 0], r=[1., 0, 0, 1, 0, 0]),
                          index=pd.MultiIndex.from_arrays([t, ["A"] * 6]))
        p = st.portfolio(splits=False)
        for engine in ENGINES:
            live = p.live(universe=["A"], engine=engine)
            one, two = live.warmup(df.iloc[:3]), live.warmup(df.iloc[3:])
            self.assertEqual((len(one.carried_in), one.open_trades["A"]["units"]), (0, 50.0))
            self.assertEqual((len(two.trades), two.open_trades, two.stats()["trades"]), (0, {}, 0))
            self.assertEqual(two.carried_in.values.tolist(), [["A", 50.0, t[4], 12.0, "rebalance"]])
            self.assertEqual(list(two.carried_in), ["instrument", "units", "exit_time", "exit_price", "reason"])
            self.assertEqual(two.fills["qty"].tolist(), [-50.0])
        self.assertEqual(len(p.backtest(df).carried_in), 0)

    def test_a_fill_that_turns_it_into_a_short(self):
        # +50 carried in, -100 at 10 with 1 of costs: the 50 sold short are a trade, with their half of the costs
        t = pd.date_range("2024-01-01", periods=5)
        df = pd.DataFrame(dict(open=10., close=10., w=[.5, 0, -.5, 0, 0], r=[1., 0, 1, 0, 0]),
                          index=pd.MultiIndex.from_arrays([t, ["A"] * 5]))
        p = st.portfolio(splits=False, long_only=False, costs=Costs(commission_per_order=1.0))
        for engine in ENGINES:
            live = p.live(universe=["A"], engine=engine)
            live.warmup(df.iloc[:2])
            two = live.warmup(df.iloc[2:])
            fill = two.fills.iloc[0]
            c, o = two.carried_in.iloc[0], two.open_trades["A"]
            self.assertEqual((c["exit_time"], c["exit_price"], c["reason"]), (t[3], 10.0, "rebalance"))
            self.assertEqual((o["entry_time"], o["side"], o["units"]), (t[3], -1, fill["qty"] + c["units"]))
            self.assertAlmostEqual(o["pnl"], -o["units"] * 10.0 + o["units"] / fill["qty"] * -1.0, places=12)

    def test_cash_in_lieu_on_the_first_bar(self):
        # 50 carried in, a 1-for-100 split on the part's first bar: all of it paid in cash, at the last close when the
        # bar has no open, which only the state holds
        t = pd.date_range("2024-01-01", periods=5)
        for first, paid in ((1000., 1000.), (np.nan, 1000.)):
            df = pd.DataFrame(dict(open=[10., 10, 10, first, 1000], close=[10., 10, 10, 1000, 1000],
                                   w=[.5, 0, 0, 0, 0], r=[1., 0, 0, 0, 0], lot=1., _split=[1, 1, 1, .01, 1]),
                              index=pd.MultiIndex.from_arrays([t, ["A"] * 5]))
            for engine in ENGINES:
                live = st.portfolio(lots=True).live(universe=["A"], engine=engine)
                live.warmup(df.iloc[:3])
                two = live.warmup(df.iloc[3:])
                self.assertEqual(two.carried_in.values.tolist(), [["A", 50.0, t[3], paid, "cash_in_lieu"]])
                self.assertEqual((len(two.trades), two.open_trades), (0, {}))

    def test_a_strategy(self):
        df = day_bars([[10, 10, 10, 10]] * 4 + [[12, 12, 12, 12]] * 3, e=[1., 0., 0., 0., 0., 0., 0.],
                      x=[0., 0., 0., 1., 0., 0., 0.])

        @weir.strategy(capital=1000.0, size=units(5))
        def s(open: Price, high: Price, low: Price, close: Price, e: Bool, x: Bool) -> Orders:
            return Orders(entry=where(e, -1.0, 0.0), exit=x)
        for engine in ENGINES:
            live = s.live(engine=engine)
            one, two, three = (live.warmup(part) for part in (df.iloc[:2], df.iloc[2:4], df.iloc[4:]))
            self.assertEqual((one.open_trade["qty"], len(one.carried_in)), (5.0, 0))
            self.assertEqual(two.carried_in["units"].tolist(), [-5.0])
            self.assertTrue(two.carried_in[["exit_bar", "exit_time", "exit_price"]].isna().all(axis=None))
            self.assertEqual((two.open_trade, len(two.trades), len(three.trades)), (None, 0, 0))
            self.assertEqual(three.carried_in.values.tolist(), [[-5.0, 0, df.index[4], 12.0, "exit"]])
            self.assertEqual(len(live.warmup(df.iloc[4:] + 0.0).carried_in), 0)

    def test_an_exit_that_began_before_the_part(self):
        # capacity: 10 units sold 5 a bar, at 10 and at 20. Part 2 has the second fill alone, and only knows it as a rest
        df = day_bars([[10, 10, 10, 10]] * 4 + [[20, 20, 20, 20]] * 2, e=[1., 0., 0., 0., 0., 0.],
                      x=[0., 0., 1., 0., 0., 0.], volume=[100., 100., 50., 50., 50., 50.])

        @weir.strategy(capital=1000.0, size=units(10), capacity=weir.Capacity(0.1))
        def s(open: Price, high: Price, low: Price, close: Price, volume: weir.Volume, e: Bool, x: Bool) -> Orders:
            return Orders(entry=where(e, 1.0, 0.0), exit=x)
        t = s.backtest(df).trades.iloc[0]
        self.assertEqual((t["reason"], t["exit_price"], t["exit_fills"]), ("exit", 15.0, 2))
        for engine in ENGINES:
            two = second_part(s, df, 4, engine)
            self.assertEqual(two.carried_in.values.tolist(), [[5.0, 0, df.index[4], 20.0, "rest"]])
            self.assertEqual(second_part(s, df, 3, engine).carried_in.values.tolist(),
                             [[10.0, 1, df.index[4], 15.0, "exit"]])

    def test_an_instrument_without_a_row_in_the_part(self):
        # still held, and still listed: for a panel strategy and a portfolio
        one = day_bars([[10, 10, 10, 10]] * 5, e=[1., 0., 0., 0., 0.], w=[.25, 0., 0., 0., 0.], r=[1., 0., 0., 0., 0.])
        df = pd.concat({"A": one, "B": one}).swaplevel().sort_index()
        part = df.iloc[6:].xs("A", level=1, drop_level=False)

        @weir.strategy(capital=1000.0, size=units(5), sleeves=2)
        def s(open: Price, high: Price, low: Price, close: Price, e: Bool) -> Orders:
            return Orders(entry=where(e, 1.0, 0.0))
        for prog, n in ((s, 5.0), (st.portfolio(splits=False), 25.0)):
            for engine in ENGINES:
                live = prog.live(universe=["A", "B"], engine=engine)
                live.warmup(df.iloc[:6])
                got = live.warmup(part)
                self.assertEqual(got.carried_in[["instrument", "units"]].values.tolist(), [["A", n], ["B", n]])
                self.assertTrue(got.carried_in["exit_time"].isna().all())
                self.assertEqual(got.open_trades, {})

    def check_portfolio(self, full, cut, one, two, msg) -> int:
        """The two parts against the single backtest; how many positions the cut crossed."""
        def key(x):
            return x.sort_values(["exit_time", "instrument", "entry_time"]).reset_index(drop=True)
        t = full.trades.astype({"entry_time": object, "exit_time": object})  # an empty table's are numbers
        for part, rows in ((one, t["exit_time"] < cut), (two, t["entry_time"] >= cut)):
            want = key(full.trades[rows.to_numpy(dtype=bool)])
            pd.testing.assert_frame_equal(key(part.trades), want, check_exact=True, check_dtype=False, obj=str(msg))
        self.assertEqual(two.open_trades, {n: e for n, e in full.open_trades.items() if e["entry_time"] >= cut}, msg)
        # those the cut crossed: open at the end of part 1, with the same entry; carried into part 2, with the same exit
        across = {r.instrument: (r.entry_time, (r.exit_time, r.exit_price, r.reason)) for r in t.itertuples()
                  if r.entry_time < cut <= r.exit_time}
        across.update({n: (e["entry_time"], None) for n, e in full.open_trades.items() if e["entry_time"] < cut})
        self.assertEqual({n: e["entry_time"] for n, e in one.open_trades.items()}, {n: v[0] for n, v in across.items()}, msg)
        got = {r.instrument: None if r.reason is None or r.reason != r.reason else (r.exit_time, r.exit_price, r.reason)
               for r in two.carried_in.itertuples()}
        self.assertEqual(got, {n: v[1] for n, v in across.items()}, msg)
        self.assertEqual(dict(zip(two.carried_in["instrument"], two.carried_in["units"])),
                         {n: e["units"] for n, e in one.open_trades.items()}, msg)
        return len(across)

    def test_portfolios_at_every_cut(self):
        n = in_lieu = 0
        for seed in range(8):
            split, ticked = seed % 4 != 3, seed % 2 == 1
            df, rng = pf_panel(5000 + seed, ticked)
            df = pf_split(df, rng, n=5, qs=(2.0, 3.0, .25, 1.0 / 3.0, .001)) if split else df.assign(_split=1.0)
            if ticked:
                df[["open", "close"]] = weir.round_to_tick(df[["open", "close"]], {"open": .01, "close": .01}).clip(
                    lower=.01)
            df, pf = delisted(df), random_pf(seed, lots=seed % 3 != 2, tick=.01 if ticked else None)
            full = quiet(pf.backtest, df)
            for engine in ENGINES:
                for cut, one, two in every_cut(pf, df, engine):
                    n += self.check_portfolio(full, cut, one, two, (seed, engine, cut))
                    in_lieu += int((two.carried_in["reason"] == "cash_in_lieu").sum())
        self.assertGreater(n, 500)
        self.assertGreater(in_lieu, 0)

    def test_in_many_parts(self):
        # each trade of the single backtest is in one part's trades, or was open when a part ended
        df, rng = pf_panel(5100)
        df, pf = delisted(pf_split(df, rng, n=4)), random_pf(4)
        full, times = quiet(pf.backtest, df).trades, df.index.get_level_values(0)
        for engine in ENGINES:
            for size in (1, 2, 7):
                live = pf.live(universe=sorted(set(df.index.get_level_values(1))), engine=engine)
                rows, ends = [], []
                days = times.unique()
                for a in range(0, len(days), size):
                    res = quiet(live.warmup, df[times.isin(days[a:a + size])])
                    rows.append(res.trades)
                    c = res.carried_in
                    ends += list(c[c["exit_time"].notna()][["instrument", "exit_time", "exit_price"]].itertuples(
                        index=False, name=None))
                rows = [r for r in rows if len(r)]
                got = sum((list(r[["instrument", "exit_time", "exit_price"]].itertuples(index=False, name=None))
                           for r in rows), []) + ends
                self.assertEqual(sorted(got), sorted(full[["instrument", "exit_time", "exit_price"]].itertuples(
                    index=False, name=None)))

    def strategies(self):
        for i, (name, s, df, _) in enumerate(single_cases()):
            if i % 6 == 0:
                yield name, s, df.iloc[:70]
        for label, s, df, tick, rng in st.Strategies().cases(free=False):
            df = df[df.index.get_level_values(0) <= df.index.get_level_values(0).unique().sort_values()[:70][-1]]
            if label[1] % 8 == 1 or label[1] in (500, 100, 103):
                yield label, s, st.with_splits(df, rng, [2.0, 3.0, 1.0 / 3.0, 0.5, 1.5], tick)[0]

    def test_strategies_at_every_cut(self):
        n = closed = 0
        for label, s, df in self.strategies():
            panel = df.index.nlevels == 2
            if panel:
                df = delisted(df)
            full = quiet(s.backtest, df)
            names = full.instruments if panel else [None]
            for engine in ENGINES:
                for cut, _, two in every_cut(s, df, engine):
                    table = two.carried_in
                    for name in names:
                        whole = full[name] if panel else full
                        k = int(np.searchsorted(whole.bars.index, cut))
                        held = float(whole.bars["position"].iloc[k - 1]) if k else 0.0
                        mine = table[table["instrument"] == name] if panel else table
                        self.assertEqual(mine["units"].tolist(), [held] if held else [], (label, cut, name))
                        t = whole.trades
                        if panel and name not in two.instruments:
                            continue
                        part = two[name] if panel else two
                        self.assertEqual(part.trades["pnl"].tolist(), t["pnl"][t["entry_bar"] >= k].tolist(), (label, cut))
                        if not held:
                            continue
                        n += 1
                        across = t[(t["entry_bar"] < k) & (t["exit_bar"] >= k)]
                        row = mine.iloc[0]
                        self.assertEqual(len(across) == 0, bool(pd.isna(row["exit_bar"])), (label, cut))
                        if len(across):
                            closed += 1
                            a = across.iloc[0]
                            self.assertEqual((row["exit_bar"], row["exit_time"]),
                                             (a["exit_bar"] - k, whole.bars.index[a["exit_bar"]]))
                            if a.get("exit_fills", 1) == 1:  # else part 1 may have some of its exits
                                self.assertEqual(row["exit_price"], a["exit_price"], (label, cut))
                                self.assertEqual(row["reason"], a["reason"], (label, cut))
        self.assertGreater(closed, 300)
        self.assertGreater(n, closed)


class Summaries(unittest.TestCase):
    """``res.margin`` and ``res.capacity`` of a part count that part only."""

    def test_financing(self):
        """A long held for 100 hours, paying 0.01 an hour per unit: each part's funding is what its equity lost."""
        @weir.strategy(size=units(100), capital=100_000, funding_pct=0.01, funding_every="1h", bar="1h", borrow_pct=5.0,
                       cash_pct=5.0, sleeves=2)
        def held(open: Price, high: Price, low: Price, close: Price, e: Ratio) -> Orders:
            return Orders(entry=e)
        n = 100
        df = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close")},
                          index=pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC"))
        long = pd.concat({"A": df.assign(e=1.0), "B": df.iloc[30:].assign(e=-1.0)}, names=["instrument", "time"])
        long = long.swaplevel().sort_index()
        times = long.index.get_level_values(0)
        whole = held.backtest(long)
        for engine in ENGINES:
            live = held.live(universe=["A", "B"], engine=engine)
            parts = [live.warmup(long[(times >= df.index[a]) & (times < df.index[a] + pd.Timedelta("25h"))])
                     for a in range(0, n, 25)]
            for key in ("funding", "borrow", "carry"):
                self.assertAlmostEqual(sum(p.margin[key] for p in parts), whole.margin[key], places=8)
            before = 100_000.0
            for p in parts:
                paid = sum(p.margin[k] for k in ("funding", "borrow", "carry"))
                self.assertAlmostEqual(before - p.equity.iloc[-1], paid, places=6)
                alone = sum(p[name].margin["funding"] for name in p.instruments)
                self.assertAlmostEqual(alone, p.margin["funding"], places=9)
                before = p.equity.iloc[-1]

    def test_an_exit_cut_at_a_parts_first_open(self):
        """The cap cuts the exit at the open to 60 units and leaves none for the close: not a bar without volume."""
        @weir.strategy(size=units(100), capital=100_000, capacity=Capacity(0.1))
        def cut(open: Price, high: Price, low: Price, close: Price, volume: Volume, e: Ratio, x: Ratio) -> Orders:
            return Orders(entry=e, exit=x == 1.0, exit_on_close=lag(x, 1) == 1.0)
        df = pd.DataFrame({k: 100.0 for k in ("open", "high", "low", "close")},
                          index=pd.date_range("2024-01-01", periods=6, tz="UTC"))
        df = df.assign(volume=[1000.0, 1000, 600, 500, 1000, 1000], e=[1.0, 0, 0, 0, 0, 0], x=[0.0, 0, 1, 0, 0, 0])
        self.assertEqual(cut.backtest(df).capacity["starved"], 0)
        for engine in ENGINES:
            live = cut.live(engine=engine)
            self.assertEqual([live.warmup(d).capacity["starved"] for d in (df.iloc[:3], df.iloc[3:])], [0, 0])


if __name__ == "__main__":
    unittest.main()
