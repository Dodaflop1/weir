"""A live object's history loaded in parts (LUC-171): what each part's result says about its trades, against a single
backtest of the whole history.

``excursions()`` and ``costs()`` of a part read bars before it: a trade it entered on its first bar was decided, its stop
included, at the last close of the part before. They must give a single backtest's rows for every trade entered in the
part, wherever the history is cut.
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
from test_excursions import quiet, single_cases  # noqa: E402
from weir import Bool, Costs, Events, Orders, Price, Ratio, Time, limit, rolling_mean, units, where  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
