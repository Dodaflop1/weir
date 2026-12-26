"""Resting entries around a futures contract's expiry (design 0038, §14 point 8): from an expiry bar until the next
contract is held no entry fills, and a resting one stays as it is. A stop-limit's stop isn't triggered there either:
nothing can be bought, so the open beyond its limit says nothing about the next contract.

The model is a second broker for one kind of strategy (a resting entry, and an exit at the next open), written from the
designs on exact prices. It takes the chain's rows as given and says what is held and which levels wait after each."""

import math
import os
import sys
import unittest
from fractions import Fraction as F

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from test_futures import CME, nq, quiet, table  # noqa: E402
from test_futures_deadlines import MIN, dt, listed_bars  # noqa: E402
from weir import (Orders, Price, Ratio, Time, contracts, from_entry, limit, stop, stop_limit, strategy, where)  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402

ENGINES = ["python"] + (["rust"] if weir.engine() == "rust" else [])
N = int(os.environ.get("WEIR_RESTING_N", "120"))
FIRST = int(os.environ.get("WEIR_RESTING_FIRST", "0"))
P = Price(tick=0.25)
nan = math.nan
BARS = listed_bars(CME, 60 * MIN, dt.date(2026, 11, 2), dt.date(2026, 11, 24))
KINDS = {"stop_limit": 3, "stop": 1, "limit": 1}


def resting(futures, kind, far, room, **kw):
    """An entry whose side and whether there is one come from the volume, as the exit does."""
    @strategy(futures=futures, size=contracts(1), capital=1_000_000, **kw)
    def s(t: Time, open: P, high: P, low: P, close: P, volume: Ratio) -> Orders:
        side = where(volume % 24 == 0, 1.0, where(volume % 24 == 1, -1.0, 0.0))
        at = where(side < 0, close - far, close + far)
        cap = where(side < 0, at - room, at + room)
        back = where(side < 0, close + far, close - far)
        how = {"stop_limit": lambda: stop_limit(at, cap), "stop": lambda: stop(at), "limit": lambda: limit(back)}[kind]()
        return Orders(entry=side, entry_type=how, exit=volume % 3 == 0)
    return s


def on_grid(x, up):
    n = x * 4
    near = round(n)
    if abs(n - near) < F(1, 10 ** 6):
        return F(near, 4)
    return F(math.ceil(n) if up else math.floor(n), 4)


class Model:
    def __init__(self, kind, far, room):
        self.kind, self.far, self.room = kind, F(far), F(room)
        self.pos, self.leaving, self.dead = 0, False, False
        self.side, self.stop, self.limit = 0, None, None
        self.skipped = self.early = 0      # opens beyond the limit while dead; orders triggered before an expiry

    def move(self, r):
        """A roll's fill: the levels go to the new contract, a buy stop rounded up and a buy limit down, but a waiting
        stop-limit's limit as its stop."""
        if self.stop is not None:
            self.stop, up = on_grid(self.stop * r, self.side > 0), self.side > 0
        else:
            up = self.side < 0
        if self.limit is not None:
            self.limit = on_grid(self.limit * r, up)

    def fill(self, o, h, lo):
        """The price this bar fills the resting entry at, or None; worked out for a buy, a sell mirrored."""
        k = self.side
        o, h, lo = (o, h, lo) if k > 0 else (-o, -lo, -h)
        s, cap = (None if x is None else k * x for x in (self.stop, self.limit))
        got = None
        if s is not None and (cap is None or o <= cap):
            got = o if o >= s else (s if h >= s else None)
        elif cap is not None:
            self.stop = None     # opened beyond its limit: a limit from here on
            got = o if o <= cap else (cap if lo <= cap else None)
        return None if got is None else k * got

    def row(self, x):
        """One row; returns the entry's fill."""
        o, h, lo, c = (None if v != v else F(v) for v in (x.open, x.high, x.low, x.close))
        got = None
        priced = None not in (o, h, lo, c)
        if x._expire == 1.0:
            self.early += self.kind == "stop_limit" and self.side != 0 and self.stop is None
            self.pos, self.leaving, self.dead = 0, False, True
        elif x._expire == 2.0 or x._roll_old_open == x._roll_old_open:
            self.move(F(1) if x._roll != x._roll else F(x._roll))
            self.dead = False
            if self.leaving and not priced and o is not None:
                self.pos, self.leaving = 0, False
        if not priced:
            return None
        if self.side and not self.pos and not self.dead:
            got = self.fill(o, h, lo)
            if got is not None:
                self.pos, self.side, self.stop, self.limit = self.side, 0, None, None
        elif self.side and self.dead and self.stop is not None and self.limit is not None:
            self.skipped += (o > self.limit) if self.side > 0 else (o < self.limit)
        elif self.leaving and self.pos:
            self.pos = 0
        self.leaving = self.pos != 0 and x.volume % 3 == 0
        if x.volume % 24 in (0, 1):
            self.side = k = 1 if x.volume % 24 == 0 else -1
            self.stop = self.limit = None
            if self.kind == "limit":
                self.limit = c - k * self.far
            else:
                self.stop = c + k * self.far
                self.limit = self.stop + k * self.room if self.kind == "stop_limit" else None
        return got


class Case:
    def __init__(self, seed):
        rng = np.random.default_rng(5000 + seed)
        a = int(rng.integers(60, 110))
        cut = [BARS[a] + int(rng.choice([0, 30])) * MIN, BARS[a + int(rng.integers(90, 130))]]
        tb = table().iloc[1:4].reset_index(drop=True)
        tb["last_trade"] = [*cut, cut[1] + 200 * 1440 * MIN]
        tb["first_notice"] = nan
        if rng.random() < 0.6:     # a deadline that Z26 and H27 trade on after
            tb["first_notice"] = [*(float(x) for x in cut), nan]
            tb["last_trade"] += 2 * 1440 * MIN
        self.table = tb
        exit_before = int(rng.integers(0, 2))
        self.kind = str(rng.choice([k for k, n in KINDS.items() for _ in range(n)]))
        self.far, self.room = float(rng.choice([0.5, 2.0, 5.0])), float(rng.choice([0.0, 0.5, 2.0]))
        self.s = resting(nq(wf.Roll.volume(confirm=99, exit_before=exit_before)), self.kind, self.far, self.room)
        base = 4000 + np.cumsum(rng.integers(-6, 7, len(BARS)))
        rows = []
        for j, (name, last) in enumerate(zip(tb["contract"], tb["last_trade"])):
            gap = int(rng.integers(-60, 61)) * j
            quiet_from, quiet_to = ((cut[j - 1] - int(rng.integers(0, 30)) * 60 * MIN,
                                     cut[j - 1] + int(rng.integers(0, 40)) * 60 * MIN) if j and rng.random() < 0.8 else (0, 0))
            end = cut[j] if j < 2 else last
            for i, t in enumerate(BARS):
                if t >= last or quiet_from <= t < quiet_to or rng.random() < 0.03:
                    continue
                o, c = (int(base[i]) + gap + int(v) for v in rng.integers(-8, 9, 2))
                volume = float(rng.integers(1, 240))
                if abs(end - t) < 8 * 60 * MIN:   # wild around the expiry, with an entry waiting more often than not
                    jump = int(rng.integers(-60, 61)) if rng.random() < 0.7 else 0
                    o, c = o + jump, c + jump * int(rng.integers(0, 2))
                    volume = float(rng.choice([5.0, 25.0, 49.0, 24.0, 5.0, 5.0]))
                h, lo = max(o, c) + int(rng.integers(0, 6)), min(o, c) - int(rng.integers(0, 6))
                px = [v / 4 for v in (o, h, lo, c)]
                if rng.random() < 0.08:
                    for m in range(int(rng.integers(0, 2)), 4):
                        px[m] = nan if rng.random() < 0.7 else px[m]
                rows.append((t, name, *px, volume))
        df = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])
        df["t"] = pd.to_datetime(df["t"], unit="us", utc=True)
        self.chain = wf.Chain(df.sort_values("t", kind="stable").reset_index(drop=True), tb)

    def __repr__(self):
        return f"{self.kind} {self.far} {self.room} {self.s.futures.roll!r}"


def feed(s, chain, tb, engine, restore=lambda live, i: False):
    """The live steps on ``engine``, restored on the next engine whenever ``restore`` says so."""
    live, steps, e = s.live(contracts=tb, engine=engine), [], ENGINES.index(engine)
    for i in range(len(chain)):
        if i and restore(live, i):
            e = (e + 1) % len(ENGINES)
            live = weir.load_state(s, live.state_bytes(), contracts=tb, engine=ENGINES[e])
        steps.append(quiet(live.update, float(chain.times[i]), bars={chain.contracts[int(chain.k[j])]: {
            c: float(chain.values[c][j]) for c in wf.RAW} for j in range(chain.starts[i], chain.starts[i + 1])}))
    return [x for x in steps if x is not None], live


class AgainstTheModel(unittest.TestCase):
    def test_random_chains(self):
        seen = dict.fromkeys(("fills", "skipped", "early", "dead rows"), 0)
        for seed in range(FIRST, FIRST + N):
            case = Case(seed)
            with self.subTest(seed=seed, case=repr(case)):
                results = [quiet(case.s.backtest, case.chain, engine=e) for e in ENGINES]
                for other in results[1:]:
                    pd.testing.assert_frame_equal(results[0].bars, other.bars)
                bars = results[0].bars
                model, dead = Model(case.kind, case.far, case.room), []
                for i, x in enumerate(results[0].futures.frame.itertuples(index=False, name=None)):
                    x = pd.Series(x, index=results[0].futures.frame.columns)
                    got = model.row(x)
                    dead.append(model.dead)
                    b = bars.iloc[i]
                    want = (model.pos, got, model.side, model.limit, model.stop)
                    have = (b["position"], b["entry_price"], b["next_entry"], b["entry_limit"],
                            b["entry_stop"] if "entry_stop" in bars else nan)
                    self.assertEqual([None if v != v else v for v in have], list(want), (i, bars.index[i]))
                    seen["fills"] += got is not None
                seen["dead rows"] += sum(dead)
                seen["skipped"] += model.skipped
                seen["early"] += model.early
                if seed % 4 == 0:
                    for e in ENGINES:     # restored on each row without a contract to trade, and now and then
                        steps, live = feed(case.s, case.chain, case.table, e,
                                           lambda lv, i: i % 23 == 0 or (lv._gone is not None and i % 2 == 0))
                        for c in ("position", "entry_price", "entry_limit", "equity"):
                            np.testing.assert_array_equal(bars[c], [x.values[c] for x in steps], c)
        self.assertGreater(seen.pop("early"), N // 60, seen)
        self.assertGreater(min(seen.values()), N // 6, seen)


def flat(o, c=None):
    c = o if c is None else c
    return (o, max(o, c), min(o, c), c)


class Hand(unittest.TestCase):
    """Z26 trades its last bar at 09:00 on 5 November (its deadline is 10:00) and H27 has bars from 12:00 on: the row
    before the last, the last, two later rows of no contract to trade in the backtest, then H27's."""

    def setUp(self):
        self.table = table().iloc[1:3].reset_index(drop=True)
        day = pd.Timestamp("2026-11-05", tz="America/Chicago")
        self.at = lambda h: day + pd.Timedelta(hours=h)
        self.table["last_trade"] = [int(self.at(10).value // 1000), int(self.at(24 * 60).value // 1000)]
        self.table["first_notice"] = nan

    def chain(self, last, new, before=(1000.0, 1000.0)):
        """``last``: Z26's last bar; ``new``: H27's bars from 10:00 on. The entry is asked for at 07:00's close."""
        rows = [(self.at(h), "NQZ26", *flat(p), v) for h, p, v in ((6, before[0], 5.0), (7, before[0], 8.0), (8, before[1], 5.0))]
        rows.append((self.at(9), "NQZ26", *last, 5.0))
        rows += [(self.at(10 + i), "NQH27", *x, 5.0) for i, x in enumerate(new)]
        return wf.Chain(pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"]), self.table)

    def program(self, k=1.0, kind="stop_limit", **kw):
        """A buy (``k`` 1) stop at 1010 with the limit 1012, or its mirror about 1000, asked for where the volume is 8."""
        @strategy(futures=nq(wf.Roll.volume(exit_before=0)), size=contracts(1), capital=1_000_000, **kw)
        def s(t: Time, open: P, high: P, low: P, close: P, volume: Ratio) -> Orders:
            at, cap = 1000.0 + k * 10.0, 1000.0 + k * 12.0
            return Orders(entry=where(volume == 8, k, 0.0), entry_type=stop_limit(at, cap) if kind == "stop_limit" else stop(at),
                          stop=from_entry(-0.02), target=from_entry(0.02))
        return s

    def results(self, s, chain):
        """The backtest, the same on both engines, live, and live restored on the other engine before every row."""
        out = [quiet(s.backtest, chain, engine=e) for e in ENGINES]
        steps = []
        for e in ENGINES:
            for restore in (lambda lv, i: False, lambda lv, i: True):
                got, live = feed(s, chain, self.table, e, restore)
                steps.append(got)
                for c in ("position", "entry_price", "entry_stop", "entry_limit", "equity"):
                    np.testing.assert_array_equal(out[0].bars[c], [x.values[c] for x in got], c)
        for other in out[1:]:
            pd.testing.assert_frame_equal(out[0].bars, other.bars)
        for other in steps[1:]:
            self.assertEqual([x.intents for x in other], [x.intents for x in steps[0]])
        return out[0], steps[0]

    @staticmethod
    def mirror(k, bar):
        o, h, lo, c = bar
        return bar if k > 0 else tuple(2000.0 - v for v in (o, lo, h, c))

    def test_an_open_beyond_the_limit_at_the_expiry_doesnt_trigger_the_stop(self):
        """Z26's last bar opens at 1020, and H27 at 990: it never reaches 1010, so nothing is bought. A plain stop does
        the same."""
        for k in (1.0, -1.0):
            for last in (flat(1020.0), (1020.0, 1020.0, 1000.0, 1000.0)):
                for kind in ("stop_limit", "stop"):
                    for kw in ({}, {"bar": "1h", "account_rules": AccountRules(calendar=CME, daily_loss=DailyLoss(5_000.0))}):
                        with self.subTest(side=k, last=last, kind=kind, rules=bool(kw)):
                            new = [self.mirror(k, flat(x)) for x in (990.0, 990.0, 995.0, 990.0)]
                            chain = self.chain(self.mirror(k, last), new)
                            res, steps = self.results(self.program(k, kind, **kw), chain)
                            self.assertEqual(res.futures.frame["_expire"].iloc[3], 1.0)
                            self.assertTrue((res.bars["position"] == 0.0).all())
                            self.assertEqual(list(res.bars["entry_stop"].iloc[1:]), [1000.0 + 10 * k] * 7)
                            # live: nothing for the last bar, then the same order in the next contract
                            self.assertEqual(steps[2].intents, [])
                            for x in steps[4:]:
                                order, = x.intents
                                self.assertEqual((order["type"], order["price"], order["contract"]),
                                                 (kind, 1000.0 + 10 * k, "NQH27"))

    def test_the_next_contract_triggers_it(self):
        """H27's second bar opens at 1015, beyond the limit: a limit at 1012 from there on, filled when the bar comes
        back; the bracket is the fill's."""
        for k in (1.0, -1.0):
            new = [self.mirror(k, x) for x in (flat(990.0), flat(990.0), (1015.0, 1016.0, 1011.0, 1013.0), flat(990.0))]
            res, _ = self.results(self.program(k), self.chain(self.mirror(k, flat(1020.0)), new))
            self.assertEqual(res.bars["entry_price"].iloc[6], 1000.0 + 12 * k)
            self.assertEqual(list(res.trades["reason"]), ["stop"])

    def test_a_stop_triggered_before_the_expiry_stays_triggered(self):
        """§9.1: a stop-limit already triggered is a limit, and goes to the next contract as one. Z26 opened at 1013 the
        bar before its last."""
        for k in (1.0, -1.0):
            chain = self.chain(self.mirror(k, flat(1020.0)), [self.mirror(k, flat(x)) for x in (1013.0, 1013.0, 990.0)],
                               before=(1000.0, 1000.0 + 13 * k))
            res, steps = self.results(self.program(k), chain)
            self.assertTrue(math.isnan(res.bars["entry_stop"].iloc[2]))
            self.assertEqual(res.bars["entry_limit"].iloc[3], 1000.0 + 12 * k)
            self.assertEqual([(x["type"], x["price"]) for x in steps[4].intents], [("limit", 1000.0 + 12 * k)])
            self.assertEqual(res.bars["entry_price"].iloc[6], 1000.0 - 10 * k)

    def test_a_roll_row_without_all_its_prices(self):
        """H27's first row has an open beyond the limit and no close: a row without prices triggers nothing."""
        for k in (1.0, -1.0):
            new = [self.mirror(k, x) for x in (flat(990.0), (1020.0, nan, nan, nan), flat(990.0), flat(990.0))]
            res, _ = self.results(self.program(k), self.chain(self.mirror(k, flat(1020.0)), new))
            self.assertTrue((res.bars["position"] == 0.0).all())
            self.assertEqual(res.bars["entry_stop"].iloc[-1], 1000.0 + 10 * k)


if __name__ == "__main__":
    unittest.main()
