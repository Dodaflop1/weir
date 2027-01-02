"""An entry that margin or a volume cap cuts goes down to whole lots again (design 0036, §18): in both engines, and in
the quantity a live order lists.

The rule is computed again here in exact fractions, from the request, the volume and the account's cash. Exits are never
rounded. Without `lot=`, or without a cut, nothing changes (the compatibility fixtures of the design's phases)."""

import math
import os
import sys
import unittest
import warnings
from fractions import Fraction as F
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import (Capacity, Costs, Margin, Orders, Price, Ratio, Volume, engine_py, from_entry, limit,  # noqa: E402
                  notional, percent_of_equity, units)
from weir.orders import Strategy  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
nan = math.nan


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


def down(q, lot) -> F:
    """``q`` toward zero to whole lots, a hair below a lot counting as it (0002's snap)."""
    lot = F(repr(float(lot)))
    n = F(q) / lot
    near = round(n)
    return lot * (near if abs(n - near) <= F(1, 10**9) * max(abs(n), 1) else math.trunc(n))


def strategy(size, lot, kind="market", policy="ignore", **kw):
    def rules(open: Price, high: Price, low: Price, close: Price, volume: Volume, lots: Volume, go: Ratio,
              out: Ratio) -> Orders:
        return Orders(entry=go, entry_type="market" if kind == "market" else limit(close * (1.0 + go * 0.004)), exit=out > 0.0,
                      stop=from_entry(-0.05), when_in_position=policy)
    return Strategy(rules, "lots", size=size, lot=lot, **kw)


def frame(rows):
    """(price, volume, lot, entry, exit) per bar."""
    p, v, lots, go, out = np.array(rows, dtype=float).T
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": v, "lots": lots, "go": go, "out": out})


def both(s, df):
    runs = [quiet(s.backtest, df, engine=e) for e in ENGINES]
    for r in runs[1:]:
        np.testing.assert_array_equal(r.bars.to_numpy(dtype=float), runs[0].bars.to_numpy(dtype=float))
    return runs[0]


class Hand(unittest.TestCase):
    def test_a_volume_cap(self):
        """10% of 1,234 shares is 123.4: one lot of 100. In lots of 1, 123. An input's lot is its value at the close that
        decides."""
        rows = [(7, 1234, 100, 1, 0), (7, 1234, 1, 0, 0), (7, 1234, 1, 0, 0)]
        for lot, want in ((100, 100.0), (1, 123.0), ("lots", 100.0), (0.5, 123.0), (None, 0.1 * 1234)):
            for at in ("fill", "decision"):
                b = both(strategy(units(500), lot, capacity=Capacity(0.1), size_at=at), frame(rows)).bars
                self.assertEqual(b["entry_qty"][1], want, (lot, at))

    def test_a_margin_cut(self):
        """$1,000 at 50% margin buys 285.7 shares at $7: 285, or 2 lots of 100."""
        rows = [(7, 1e9, 1, 1, 0), (7, 1e9, 1, 0, 0)]
        for lot, want in ((1, 285.0), (100, 200.0)):
            b = both(strategy(units(500), lot, margin=Margin(0.5, 0.25, 0.0), capital=1_000.0), frame(rows)).bars
            self.assertEqual(b["entry_qty"][1], want)

    def test_nothing_left(self):
        """A cap of 60 shares and lots of 100: no order, no fill, and the count of W0953."""
        df = frame([(7, 600, 100, 1, 0), (7, 600, 100, 0, 0), (7, 600, 100, 0, 0)])
        for lot in (100, "lots"):
            s = strategy(units(500), lot, capacity=Capacity(0.1))
            b = both(s, df).bars
            self.assertTrue(b["entry_qty"].isna().all())
            self.assertEqual(b["size_zero"].tolist(), [0.0, 1.0, 0.0])
            with self.assertWarnsRegex(weir.WeirWarning, "W0953: `lots` had 1 entry .* rounded to 0 lots"):
                s.backtest(df)
            for e in ENGINES:
                self.assertEqual(s.live(engine=e).update(**df.iloc[0]).intents, [])
        poor = strategy(units(500), 100, margin=Margin(0.5, 0.25, 0.0), capital=100.0)
        b = both(poor, df).bars
        self.assertTrue(b["entry_qty"].isna().all())
        self.assertEqual(b["size_zero"].tolist(), [0.0, 1.0, 0.0])

    def test_no_room_at_all_is_no_rounding(self):
        """A bar without volume fills nothing, with or without lots: not a size of 0 lots."""
        df = frame([(7, 0, 1, 1, 0), (7, 0, 1, 0, 0)])
        self.assertEqual(both(strategy(units(500), 1, capacity=Capacity(0.1)), df).bars["size_zero"].tolist(), [0.0, 0.0])

    def test_an_exit_is_never_rounded(self):
        """300 shares sold at 10% of 1,234 a bar: 123.4 of them first, in lots of 100 too."""
        df = frame([(7, 1e6, 100, 1, 0), (7, 1234, 100, 0, 1), (7, 1234, 100, 0, 0), (7, 1e6, 100, 0, 0)])
        b = both(strategy(units(300), 100, capacity=Capacity(0.1)), df).bars
        self.assertEqual(b["entry_qty"][1], 300.0)
        self.assertEqual(b["exit_qty"][2], -0.1 * 1234)
        self.assertAlmostEqual(b["position"][3], 300.0 - 2 * 123.4)

    def test_a_listed_reversal(self):
        """Long 100, the order to sell carries what closes and the whole lots after it: a budget of 250 is 100 and 100."""
        df = frame([(7, 1e6, 100, 1, 0), (7, 2_500, 100, -1, 0), (7, 1e6, 100, 0, 0)])
        for at in ("fill", "decision"):
            s = strategy(units(100), 100, policy="reverse", capacity=Capacity(0.1), size_at=at)
            live = s.live(engine=ENGINES[-1])
            for r in df.iloc[:2].to_dict("records"):
                step = live.update(**r)
            self.assertEqual(step.intents[0]["max_qty"], 200.0)
            self.assertEqual(live.update(**df.iloc[2]).values["position"], -100.0)
        small = df.assign(volume=[1e6, 1_500.0, 1e6])  # 150: the close, and nothing left for a new position
        live = s.live(engine=ENGINES[-1])
        for r in small.iloc[:2].to_dict("records"):
            step = live.update(**r)
        self.assertEqual((step.intents[0]["max_qty"], step.intents[0]["qty"]), (100.0, 0.0))
        self.assertEqual(live.update(**small.iloc[2]).values["position"], 0.0)


def draw(seed):
    rng = np.random.default_rng(seed)
    cap, margin = [(True, False), (False, True), (True, True)][seed % 3]
    kw = {"costs": Costs(commission_pct=0.03 * (seed % 2), slippage=0.01), "size_at": ["fill", "decision"][seed % 2],
          "capital": 20_000.0}
    if cap:
        kw["capacity"] = Capacity(0.1, impact=0.02)
    if margin:
        kw["margin"] = Margin(0.5, 0.2, 0.0)
    size = [units(700), notional(60_000.0), percent_of_equity(300)][int(rng.integers(3))]
    kind = ["market", "market", "limit"][int(rng.integers(3))]
    # an input's lot at the market only: which close a resting entry read its lot at isn't in the columns
    lot = [100, 1, 0.5, "lots"][int(rng.integers(4 if kind == "market" else 3))]
    policy = "reverse" if kind == "market" and rng.random() < 0.5 else "ignore"
    n = 200
    p = 40.0 + np.cumsum(rng.integers(-8, 9, n)) / 16.0
    o = p + rng.integers(-4, 5, n) / 16.0
    df = pd.DataFrame({"open": o, "high": np.maximum(o, p) + 0.125, "low": np.minimum(o, p) - 0.125, "close": p,
                       "volume": rng.choice([0.0, 300.0, 2_345.0, 6_789.0, 50_000.0], n),
                       "lots": rng.choice([100.0, 10.0, 1.0], n), "go": rng.choice([0.0, 0.0, 1.0, -1.0], n),
                       "out": rng.choice([0.0, 0.0, 0.0, 1.0], n)})
    df.loc[rng.random(n) < 0.03, ["open", "high", "low", "close"]] = nan
    return strategy(size, lot, kind, policy, **kw), df, lot, kind


class Random(unittest.TestCase):
    def test_every_entry_is_whole_lots_of_what_the_cut_left(self):
        capped = margined = none = 0
        for seed in range(90):
            s, df, lot, kind = draw(seed)
            b = both(s, df).bars
            with self.subTest(seed=seed):
                at = nan
                for i, v in enumerate(b.to_dict("records")):
                    q = v["entry_qty"]
                    if q == q:
                        self.assertAlmostEqual(float(down(q, at)), q, places=9)
                    if s.capacity is not None and kind == "market" and v["entry_req"] == v["entry_req"] and v["entry_req"]:
                        ref = b["open_volume"][i - 1]
                        sold = abs(v["exit_qty"]) if v["exit_reason"] == engine_py.REVERSE and v["exit_qty"] == v["exit_qty"] \
                            else 0.0
                        room = max(F(0.1) * F(ref if ref == ref else 0.0) - F(sold), F(0))
                        want = down(min(abs(F(v["entry_req"])), room), at)
                        self.assertAlmostEqual(abs(q) if q == q else 0.0, float(want), places=7, msg=i)
                        capped += 0 < want < abs(F(v["entry_req"]))
                        none += want == 0 and room > 0
                    elif s.margin is not None and s.capacity is None and v["margin_capped"] and q == q:
                        cash = b["cash"][i] + 0.0003 * (seed % 2) * abs(q) * v["entry_price"]
                        most = cash / (v["entry_price"] * (0.5 + 0.0003 * (seed % 2)))
                        self.assertAlmostEqual(abs(q), float(down(most, at)), places=6, msg=i)
                        margined += 1
                    if df["close"][i] == df["close"][i] and v["next_entry"]:
                        at = df["lots"][i] if lot == "lots" else lot
        self.assertGreater(capped, 100)
        self.assertGreater(margined, 50)
        self.assertGreater(none, 10)

    def test_the_listed_quantity_is_the_fill(self):
        """At the market the budget is known at the close, so the order says what fills: ``qty`` where the size is fixed
        there, else the most it can be, ``max_qty``, less what a reversal closes. No order, no fill."""
        listed = gone = turned = 0
        for seed in range(120):
            s, df, lot, kind = draw(seed)
            if s.capacity is None or s.margin is not None or kind != "market":
                continue
            live, prev = s.live(engine=ENGINES[seed % len(ENGINES)]), None
            for i, r in enumerate(df.to_dict("records")):
                step = quiet(live.update, **r)
                v = step.values
                if prev is not None and r["close"] == r["close"]:
                    order = next((x for x in prev.intents if x["reason"] == "entry"), None)
                    got = 0.0 if v["entry_qty"] != v["entry_qty"] else abs(v["entry_qty"])
                    if order is None:
                        self.assertEqual(got, 0.0, (seed, i))
                        gone += prev.values["next_entry"] != 0.0
                    else:
                        held = prev.values["position"]
                        close = abs(held) if held * order["side"] < 0.0 else 0.0
                        room = max(order["max_qty"] - close, 0.0)
                        want = order["qty"] if "qty" in order else min(abs(v["entry_req"]), room)
                        self.assertAlmostEqual(got, want, places=9, msg=(seed, i, order))
                        listed += got > 0.0
                        turned += close > 0.0
                if r["close"] == r["close"]:
                    prev = step
        self.assertGreater(listed, 300)
        self.assertGreater(gone, 20)
        self.assertGreater(turned, 100)

    def test_a_paper_run_and_its_replay(self):
        """The run's record lists the same orders as the replay, which rebuilds them from the backtest's columns."""
        from test_paper_run import Runs, day_files, unsynced, utc
        from weir.run import replay
        seen = 0
        runs = Runs("run_it")
        runs.setUp()
        self.addCleanup(runs.doCleanups)
        with unsynced():
            for seed in range(0, 60, 3):  # with a volume cap alone
                s, df, _, kind = draw(seed)
                if kind != "market":
                    continue
                run = runs.run_it(s, utc(df.set_axis(pd.date_range("2024-01-01", periods=len(df), freq="1h", tz="UTC"))))
                quiet(replay, run.run_dir, s)
                seen += sum(r["kind"] == "order" and "max_qty" in (r["more"] or "") for r in day_files(run.run_dir, "steps"))
        self.assertGreater(seen, 200)

    def test_planted(self):
        """The cut left as it was: caught."""
        with mock.patch.object(engine_py.Broker, "_cut_lots", lambda self, q, out: q), \
                mock.patch(f"{__name__}.ENGINES", ["python"]):
            for name in ("test_a_volume_cap", "test_a_margin_cut", "test_nothing_left"):
                with self.assertRaises(AssertionError):
                    Hand(name).debug()


if __name__ == "__main__":
    unittest.main()
