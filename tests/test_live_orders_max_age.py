"""Live orders with ``Costs(max_age=n)`` against the simulated exchange of ``test_live_orders_exchange``.

While a cost is older than ``n`` bars, the backtest doesn't fill a limit, stop or stop-limit entry that rests (design
0039, D4), and it knows so at the close before: a bar's fills read the cost latched at the last close with prices, never
the bar's own. So the orders a step lists leave such an entry out, and an exchange that works them makes the backtest's
fills. The same exchange, the same random strategies, with one or two recorded costs that go missing, rows without
prices, sleeves and futures chains, on both engines, and from a state restored at any bar.
"""

import collections
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import Capacity, Costs, Orders, Price, Ratio, Time, Volume, contracts, limit, strategy, units  # noqa: E402

import test_live_orders_exchange as base  # noqa: E402
from test_futures import CME, US_H, us  # noqa: E402
from test_live_orders_exchange import ENGINES, NAN, TICK, Exchange, P, quiet  # noqa: E402

T0 = us("2026-09-01 00:00")


def recorded(rng, n, columns):
    """``columns`` cost columns in ticks (0 to 3), each with runs of rows where the feed is silent or wrong."""
    out = rng.integers(0, 4, (columns, n)) * TICK
    for row in out:
        i = int(rng.integers(5, 40))
        while i < n:
            k = int(rng.integers(1, 12))
            row[i:i + k] = [NAN, -TICK][int(rng.integers(0, 2))]
            i += k + int(rng.integers(1, 40))
    return out


class Latch:
    """What a runner can know of the costs at a close, from the documented rule alone: each column's last valid value,
    and the closes with prices since."""

    def __init__(self, columns):
        self.value, self.age = [NAN] * columns, [0] * columns

    def close(self, row):
        for j, x in enumerate(row):
            if 0.0 <= x < math.inf:
                self.value[j], self.age[j] = x, 0
            elif not math.isnan(self.value[j]):
                self.age[j] += 1

    def old(self, n):
        return max(self.age) > n


def costs(columns, n):
    one, two = (*columns, 0.0)[:2]
    return Costs(slippage=one, half_spread=two, commission_per_unit=2.5, max_age=n)


def with_costs(orders, given):
    orders.costs = given
    return orders


class Checks(unittest.TestCase):
    known = base.FuturesRuns.known

    def compare(self, venue, latch, *args):
        """``FuturesRuns.compare`` at the costs latched at the last close."""
        venue.slip = venue.roll_slip = 0.0 if any(map(math.isnan, latch.value)) else sum(latch.value)
        base.FuturesRuns.compare(self, venue, *args)

    def listed(self, step, latch, n, counts, where_):
        """An entry that rests is listed exactly while no cost is too old."""
        v = step.values
        rests = v["next_entry"] != 0.0 and not (math.isnan(v["entry_limit"]) and math.isnan(v["entry_stop"]))
        orders = step.intents + (step.roll["orders"]["both_open"] if getattr(step, "roll", None) else [])
        entries = [x for x in orders if x["reason"] == "entry" and x["type"] != "market"]
        if not rests or v.get("entry_blocked", 0.0) != 0.0:
            return
        old = latch.old(n)
        counts["held back" if old else "listed"] += 1
        if old:
            self.assertEqual(entries, [], where_)
        elif getattr(step, "contract", None) is None:
            self.assertEqual(len(entries), 1, where_)


class SingleInstrumentRuns(Checks):
    SEEDS = 120

    def run_one(self, seed, counts):
        rng = np.random.default_rng(83_000 + seed)
        n = 400
        c = 80_000 + np.cumsum(rng.integers(-1, 2, n) * rng.integers(0, int(rng.choice([20, 60, 200])), n))
        o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n) + rng.integers(-800, 800, n) * (rng.random(n) < .05)
        h, lo = np.maximum(o, c) + rng.integers(0, 6, n), np.minimum(o, c) - rng.integers(0, 6, n)
        rule, (qty, _, kw) = base.rules(rng), base.options(rng)
        kw.pop("costs")
        columns, age = int(rng.integers(1, 3)), int(rng.integers(1, 5))
        seen = recorded(rng, n, columns)
        blank = rng.random(n) < (0.0 if "account_rules" in kw else .06)

        @strategy(size=contracts(qty, point_value=20.0), **kw)
        def s(t: Time, open: P, high: P, low: P, close: P, a: P, b: P) -> Orders:
            return with_costs(rule(t, open, high, low, close), costs((a, b)[:columns], age))
        live, venue, prev = s.live(engine=ENGINES[seed % len(ENGINES)]), Exchange(float(qty), 0.0), None
        latch = Latch(columns)
        for i in range(n):
            bar = tuple(float(x[i]) * TICK for x in (o, h, lo, c)) if not blank[i] else (NAN,) * 4
            row = [float(x[i]) for x in seen]
            if i % 97 == 50:  # restarted from its state, on the other engine now and then
                live = weir.load_state(s, live.state_bytes(), engine=ENGINES[(seed + i) % len(ENGINES)])
            step = quiet(live.update, t=float(T0 + i * US_H), open=bar[0], high=bar[1], low=bar[2], close=bar[3],
                         a=row[0], b=row[-1])
            if blank[i]:
                self.assertEqual((step.values["position"], step.expected_fills), (venue.pos, []))
                counts["without prices"] += 1
            else:
                if prev is not None:
                    self.compare(venue, latch, prev, step, {None: bar}, (seed, i), counts)
                latch.close(row)
            self.listed(step, latch, age, counts, (seed, i))
            prev = step

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        for k, least in (("entry", 1500), ("held back", 800), ("listed", 3000), ("without prices", 1000),
                         ("reverse", 150), ("stop", 150), ("target", 250)):
            self.assertGreaterEqual(counts[k], least, (k, dict(counts)))
        for k, most in base.KNOWN.items():
            self.assertLessEqual(counts[k], most, (k, dict(counts)))

    def test_planted(self):
        """The exchange fills an entry that is listed while its cost is too old, and the backtest doesn't."""
        with mock.patch("weir.orders.too_old", lambda out, v, old: []), \
                mock.patch.object(Checks, "listed", lambda *a: None), self.assertRaises(AssertionError) as c:
            for seed in range(self.SEEDS):
                self.run_one(seed, collections.Counter())
        self.assertRegex(str(c.exception), r"exchange \[\('entry'.* != backtest \[\]")


class FuturesRuns(Checks):
    SEEDS = 60

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        for k, least in (("entry", 600), ("held back", 100), ("roll", 60), ("held back over a roll", 15)):
            self.assertGreaterEqual(counts[k], least, (k, dict(counts)))
        for k, most in base.KNOWN.items():
            self.assertLessEqual(counts[k], most, (k, dict(counts)))

    def run_one(self, seed, counts):
        """The chain gives a strategy no column of its own but its bars', so the recorded cost is worked out from the
        bar: a function of the volume, which says when it is missing."""
        rng = np.random.default_rng(91_000 + seed)
        chain, table = base.dense_chain(4 * seed + 2, rng, False)
        rule, (qty, _, kw) = base.rules(rng), base.options(rng)
        kw.pop("costs")
        age = int(rng.integers(1, 4))
        ticks = recorded(rng, len(chain), 1)[0]

        @strategy(futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=1), bar="1h", calendar=CME),
                  size=contracts(qty), **kw)
        def s(t: Time, open: P, high: P, low: P, close: P, volume: Volume) -> Orders:
            spread = weir.where(volume == -1.0, close, NAN)  # blank
            for k in range(4):
                spread = weir.where(volume == k + 1.0, (close + k * TICK) - close, spread)
            return with_costs(rule(t, open, high, low, close), costs((spread,), age))
        live = s.live(contracts=table, engine=ENGINES[seed % len(ENGINES)])
        venue, prev, latch = Exchange(float(qty), 0.0), None, Latch(1)
        for i in range(len(chain)):
            x = float(ticks[i])
            volume = 1.0 + x / TICK if 0.0 <= x < math.inf else 0.0
            bars = {chain.contracts[int(chain.k[j])]: {**{c: float(chain.values[c][j]) for c in wf.RAW},
                                                       "volume": volume}
                    for j in range(chain.starts[i], chain.starts[i + 1])}
            if i % 61 == 40:
                live = weir.load_state(s, live.state_bytes(), engine=ENGINES[(seed + i) % len(ENGINES)], contracts=table)
            step = quiet(live.update, float(chain.times[i]), bars=bars)
            if step is None:
                continue
            seen = {k: tuple(b[c] for c in ("open", "high", "low", "close")) for k, b in bars.items()}
            if prev is not None:
                self.compare(venue, latch, prev, step, seen, (seed, i), counts)
            if step.contract in bars:
                latch.close([x])
            before = counts["held back"]
            self.listed(step, latch, age, counts, (seed, i))
            counts["held back over a roll"] += counts["held back"] > before and step.roll is not None
            prev = step


def simple(kind="limit", sleeves=None, capacity=None, n=2):
    more = {} if sleeves is None else {"sleeves": sleeves}

    @strategy(size=units(1), capital=10_000.0, capacity=capacity, **more)
    def s(open: Price, high: Price, low: Price, close: Price, volume: Volume, go: Ratio, sp: Price) -> Orders:
        at = {"limit": limit(close - 1.0), "stop": weir.stop(close + 1.0), "market": "market",
              "stop_limit": weir.stop_limit(close + 1.0, close + 2.0)}[kind]
        return Orders(entry=go, entry_type=at, costs=Costs(half_spread=sp, max_age=n))
    return s


ROWS = 9
FRAME = pd.DataFrame({"open": 100.0, "high": [100.5] * 5 + [102.0] * 4, "low": [99.5] * 5 + [98.0] * 4, "close": 100.0,
                      "volume": 1000.0, "go": [0, 1.0] + [0.0] * 7,
                      "sp": [.01, .01, NAN, NAN, NAN, NAN, .01, .01, .01]})


def entries(step):
    return [(x["type"], x["price"]) for x in step.intents if x["reason"] == "entry"]


class ByHand(unittest.TestCase):
    """The cost is 3 bars old at row 4's close, 4 at row 5's, and new at row 6's. The level is reached on row 5."""

    def rows(self, i):
        return {k: float(FRAME[k][i]) for k in FRAME}

    def test_when_it_is_listed(self):
        for kind, at in (("limit", 99.0), ("stop", 101.0), ("stop_limit", 101.0)):
            for capacity in (None, Capacity(0.5)):
                s = simple(kind, capacity=capacity)
                fill = s.backtest(FRAME).bars["entry_price"]
                self.assertEqual(np.flatnonzero(fill.notna()).tolist(), [7])  # row 6's own cost is too late for row 6
                for engine in ENGINES:
                    live = s.live(engine=engine)
                    got = [entries(live.update(**self.rows(i))) for i in range(ROWS)]
                    self.assertEqual(got, [[]] + [[(kind, at)]] * 3 + [[]] * 2 + [[(kind, at)]] + [[]] * 2, (kind, engine))

    def test_restored_or_warmed_up_at_any_bar(self):
        s = simple()
        for first in ENGINES:
            for then in ENGINES:
                for at in range(1, ROWS):
                    live = s.live(engine=first)
                    if at % 2:
                        quiet(live.warmup, FRAME[:at])
                    else:
                        for i in range(at):
                            live.update(**self.rows(i))
                    live = weir.load_state(s, live.state_bytes(), engine=then)
                    for i in range(at, ROWS):
                        self.assertEqual(bool(entries(live.update(**self.rows(i)))), i in (1, 2, 3, 6), (at, i, then))

    def test_rows_without_prices_change_nothing(self):
        """Such a row's cost isn't read, valid or not, and it ages nothing."""
        for engine in ENGINES:
            live = simple().live(engine=engine)
            for i in range(ROWS):
                want = i in (1, 2, 3, 6)
                self.assertEqual(bool(entries(live.update(**self.rows(i)))), want)
                for sp in (NAN, 0.01):
                    self.assertEqual(bool(entries(live.update(**{**self.rows(i), "low": NAN, "sp": sp}))), want, i)

    def test_a_paper_runs_record_is_as_it_was(self):
        """It lists the entry on every bar it rests in the model, also while it waits, as a replay rebuilds it from the
        backtest's columns, which don't say how old a cost is."""
        from weir.orders import _step
        from weir.run.orders import StrategyOrders, order_id
        for kind in ("limit", "stop", "stop_limit"):
            for capacity in (None, Capacity(0.5)):
                s = simple(kind, capacity=capacity)
                live, runner, again = s.live(), StrategyOrders(7, "s"), StrategyOrders(7, "s")
                ids, fills = [], []
                for i in range(ROWS):
                    step = live.update(**self.rows(i))
                    orders, filled = runner.step(i, step, self.rows(i))
                    self.assertEqual(again.step(i, _step(s, step.values), self.rows(i)), (orders, filled))
                    ids += [x["id"] for x in orders]
                    fills += [x["id"] for x in filled]
                self.assertEqual(ids, [order_id(7, 1, "s", "entry", k) for k in range(6)])
                self.assertEqual(fills, ids[-1:])

    def test_a_market_entry_is_not_placed(self):
        for engine in ENGINES:
            for at, listed in ((3, True), (4, False)):
                live = simple("market").live(engine=engine)
                got = [bool(live.update(**{**self.rows(i), "go": float(i == at)}).intents) for i in range(ROWS)]
                self.assertEqual(got, [listed and i == at for i in range(ROWS)])

    def test_each_sleeve_by_its_own_cost(self):
        s = simple(sleeves=2)
        for engine in ENGINES:
            live = s.live(universe=["A", "B"], engine=engine)
            for i in range(ROWS):
                step = live.update(T0 + i * US_H, {"B": {**self.rows(i), "sp": 0.01}, "A": self.rows(i)})
                self.assertEqual(bool(entries(step["A"])), i in (1, 2, 3, 6), (engine, i))
                self.assertEqual(bool(entries(step["B"])), i in (1, 2, 3, 4), (engine, i))
                if i == 3:
                    live = weir.load_state(s, live.state_bytes(), engine=ENGINES[-1], universe=["A", "B"],
                                           instruments=list(live._lanes))


if __name__ == "__main__":
    unittest.main()
