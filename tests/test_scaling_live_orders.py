"""Live orders of strategies that add to a position and close it in parts (design 0036, phase 5), against the simulated
exchange of ``test_live_orders_exchange``.

The exchange works only the orders a step lists, each exit reduce-only and for its listed quantity, and must make the
backtest's fills: over random futures runs with rolls, and on one instrument with recorded costs that go missing
(``Costs(max_age=)``). One thing a step can't list: the targets' quantities for the rest of a bar on which an add fills
(``intents``' docstring). The exchange then takes the backtest's position and goes on; the tests count the case.
"""

import collections
import math
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import Costs, Orders, Time, contracts, from_entry, leg, part, strategy, where  # noqa: E402
from weir.account_rules import AccountRules, DailyLoss  # noqa: E402

import test_live_orders_exchange as base  # noqa: E402
from test_futures import CME, US_H, us  # noqa: E402
from test_live_orders_exchange import ENGINES, NAN, TICK, Exchange, P, quiet  # noqa: E402
from test_live_orders_max_age import Latch, costs, recorded, with_costs  # noqa: E402

KNOWN = {**base.KNOWN, "targets after an add on its bar": 120, "a rule after a fill of the bar": 60}


class ScaledExchange(Exchange):
    """``Exchange`` with adds, exits of a quantity and several targets."""

    def _sell(self, kind, raw, contract, qty=math.inf):
        """An exit of at most ``qty`` units: reduce-only."""
        side = 1 if self.pos > 0 else -1
        q = min(qty, abs(self.pos))
        self.fills.append((kind, contract, raw - side * self.slip, -side * q))
        self.pos -= side * q
        if not self.pos:
            self.contract = None

    def _buy(self, order, raw, contract):
        self.fills.append((order["reason"], contract, raw + order["side"] * self.slip, order["side"] * self.qty))
        self.pos, self.contract = self.pos + order["side"] * self.qty, contract

    def _walk(self, points, held, add, contract, bar):
        """The held position's exits and a resting add along ``points``, in the order the path reaches them. At one place:
        the nearer of the stop and a rule's level, the targets from the nearest, the add; but a target before a rule's
        level alone (``Exchange._protect``)."""
        side = 1 if self.pos > 0 else -1
        work = self.work = [dict(x) for x in held if x["type"] != "market"]
        raw = self._rest(add, bar) if add is not None else NAN
        at, here, first = 0, points[0], True

        def passed(x, a, b):
            level = x["price"]
            if x is add:
                return raw == points[0] if a == b else min(a, b) <= raw <= max(a, b)
            down = x["type"] == "stop"
            now, then = (a - level) * side, (b - level) * side
            return (now <= 0 or then <= 0 and b != a) if down else (now >= 0 or then >= 0 and b != a)

        def rank(x):
            if x is add:
                return (3, 0, 0)
            if x["type"] == "limit":
                return (1, side * x["price"], 0)
            alone = x["reason"] == "account" and not any(y["reason"] == "stop" for y in reached)
            return (2 if alone else 0, -side * x["price"], x["reason"] == "account")
        while self.pos and at < len(points):
            a, b = here, points[at] if not first else here
            found = []
            for x in work + ([add] if add is not None and not math.isnan(raw) else []):
                if passed(x, a, b):
                    px = raw if x is add else a if passed(x, a, a) else x["price"]
                    found.append((abs(px - a), x, px))
            if not found:
                here, at, first = b, at + 1, False
                continue
            reached = [f[1] for f in found if f[0] == min(g[0] for g in found)]
            _, x, px = min((f for f in found if f[1] in reached), key=lambda f: rank(f[1]))
            if x is add:
                self._buy(x, px, contract)
                add, self.added = None, True
            else:
                self.after_add |= self.added and x["reason"] == "target"
                work.remove(x)
                self._sell(x["reason"], px, contract, x["qty"] if x["type"] == "limit" else math.inf)
            here = px

    def bar(self, step, bars, on_close):
        self.fills, self.added, self.after_add = [], False, False
        roll = getattr(step, "roll", None)
        opens = {k: b[0] for k, b in bars.items()}
        now = self.orders(step, roll, opens)
        entries = [x for x in now if x["reason"] in ("entry", "add")]
        legs = [x for x in now if x["reason"] == "roll"]
        held = [x for x in now if x["reason"] not in ("entry", "add", "roll")]
        assert len(entries) <= 1, now
        order = entries[0] if entries else None
        markets = [x for x in held if x["type"] == "market"]
        was, was_flat = self.contract, not self.pos
        if self.pos and was in opens or legs:
            whole = [x for x in markets if "qty" not in x or x["qty"] >= abs(self.pos)]
            if whole:
                self._sell(whole[0]["reason"], opens[was], was)
            for x in markets if not whole else ():
                self._sell(x["reason"], opens[was], was, x["qty"])
            if legs and self.pos:
                old, new = legs[0]["contract"], legs[-1].get("to", legs[-1]["contract"])
                self._walk([opens[old]], held, None, old, (opens[old],) * 4)
                if self.pos:
                    side = 1 if self.pos > 0 else -1
                    s_old = 0.0 if self.spread else self.roll_slip
                    self.fills += [("roll", old, opens[old] - side * s_old, -self.pos),
                                   ("roll", new, opens[new] + side * self.roll_slip, self.pos)]
                    self.contract = was = new
                    rule = next((x["price"] for x in held if x["reason"] == "account"), None)
                    sold = {x["leg"] for x in held if x.get("leg")} - {x["leg"] for x in self.work if x.get("leg")}
                    held = [{**x, "price": rule + opens[new] - opens[old]} if x.get("estimate") else x
                            for x in roll["orders"]["after_roll"]
                            if x.get("leg") not in sold]  # a target that filled in the old contract is done
            turn = order is not None and order["type"] == "market" and order["reason"] == "entry"
            if turn and self.pos and order["side"] * self.pos < 0:
                self._sell("reverse", opens[was], was)
            elif self.pos:
                resting = order if order is not None and order["reason"] == "add" else None
                if resting is not None and resting["type"] == "market":
                    self._buy(resting, opens[resting.get("contract", was)], was)
                    self.added, resting = True, None
                self._walk(self.path(*bars[was]), held, resting, was, bars[was])
            was_flat = not self.pos and (turn or bool(legs) and was != roll["to"])  # closed before the roll: an entry fills
        if was_flat and order is not None and order["reason"] == "entry" and not self.pos:
            contract = order.get("contract")
            raw = opens[contract] if order["type"] == "market" else self._rest(order, bars[contract])
            if not math.isnan(raw):
                self._buy(order, raw, contract)
        if self.pos and on_close and self.contract in bars:
            self._sell(on_close[0]["reason"], bars[self.contract][3], self.contract)
        return self.fills


def scaled(rng, rule):
    """The random strategy ``rule`` with adds, parts and target legs."""
    n, legs, some = int(rng.integers(1, 5)), int(rng.integers(1, 4)), bool(rng.integers(0, 2))
    far = sorted(.001 + .015 * rng.random() for _ in range(legs))

    def orders(t, open, high, low, close):
        out = rule(t, open, high, low, close)
        kw = {"pyramiding": n + (n == 1 and legs == 1)}
        if some and out.exit is not None:
            kw["exit"] = part(where(out.exit, 0.4, 0.0))
        if legs > 1:
            kw["target"] = [leg(from_entry(x), 0.4) for x in far[:-1]] + [leg(from_entry(far[-1]))]
        return out.replace(**kw)
    return orders


def options(rng, futures):
    qty, slip = int(rng.integers(4, 10)), int(rng.integers(0, 3))
    kw = {"capital": 2_000_000.0, "costs": Costs(slippage_ticks=slip, commission_per_unit=2.5)}
    if rng.random() < .3:
        kw.update(bar="1h", account_rules=AccountRules(
            calendar=CME, daily_loss=DailyLoss(float(rng.choice([9_000, 24_000])), basis=str(rng.choice(["equity", "realized"]))),
            flat_by=[None, "15:10"][int(rng.integers(0, 2))]))
    if not futures:
        kw["lot"] = 1
    return qty, slip * TICK, kw


class Checks(unittest.TestCase):
    def compare(self, venue, prev, step, seen, where_, counts):
        before = venue.pos
        got = [(k, c, px, q) for k, c, px, q in venue.bar(prev, seen, step.on_close) if q]
        want = [(f["kind"], f.get("contract"), f["price"], f.get("qty")) for f in step.expected_fills]
        kinds = [w[0] for w in want]
        for k in kinds:
            counts[k] += 1
        roll = getattr(prev, "roll", None)
        if "roll" in kinds:
            counts["a part, then the roll"] += kinds[0] == "exit"
            counts["the roll, then more"] += len(kinds) - kinds.index("roll") > 2
            counts["targets after the roll"] += "target" in kinds[kinds.index("roll"):]
            counts["an add at the roll"] += "add" in kinds
        counts["two targets"] += kinds.count("target") > 1
        same = len(got) == len(want) and all(
            (g[0] == w[0] or (w[0] == "expiry" and g[0] in ("exit", "reverse"))) and g[1] == w[1]
            and abs(g[2] - w[2]) < 1e-9 and abs(g[3] - w[3]) < 1e-9 for g, w in zip(got, want)
        ) and venue.pos == step.values["position"]
        if not same:
            why = self.known(venue, prev, step, roll, seen, kinds, before, got)
            self.assertIsNotNone(why, f"{where_}: exchange {got} != backtest {want}\n orders {prev.intents}\n roll "
                                      f"{roll}\n bars {seen}\n before {before}")
            counts[why] += 1
        venue.pos = step.values["position"]
        venue.contract = getattr(step, "contract", None) if venue.pos else None

    def known(self, venue, prev, step, roll, seen, kinds, before, got):
        if venue.after_add or ("add" in kinds and "target" in kinds[kinds.index("add"):]):
            return "targets after an add on its bar"
        why = base.FuturesRuns.known(self, prev, step, roll, seen, kinds, before, got)
        if why is None and len(kinds) + len(got) > 2 and ("account" in kinds or any(f[0] == "account" for f in got)):
            return "a rule after a fill of the bar"  # it moves with every fill, and the close lists where it was
        return why

    def bounds(self, counts, least):
        for k, n in least:
            self.assertGreaterEqual(counts[k], n, (k, dict(counts)))
        for k, most in KNOWN.items():
            self.assertLessEqual(counts[k], most, (k, dict(counts)))


class FuturesRuns(Checks):
    SEEDS = 200

    def run_one(self, seed, counts):
        rng = np.random.default_rng(131_000 + seed)
        chain, table = base.dense_chain(seed, rng, False)
        rule, (qty, slip, kw) = scaled(rng, base.rules(rng)), options(rng, True)
        roll_slip, fill = None, "legs"
        style = int(rng.integers(0, 3))
        if style:
            roll_slip, fill = .5, ("legs", "spread")[style - 1]
            kw.update(roll_costs=Costs(slippage_ticks=2), roll_fill=fill)

        @strategy(futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=1), bar="1h", calendar=CME),
                  size=contracts(qty), **kw)
        def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            return rule(t, open, high, low, close)
        live = s.live(contracts=table, engine=ENGINES[seed % len(ENGINES)])
        venue, prev = ScaledExchange(float(qty), slip, roll_slip, fill == "spread"), None
        for i in range(len(chain)):
            rows = range(chain.starts[i], chain.starts[i + 1])
            bars = {chain.contracts[int(chain.k[j])]: {c: float(chain.values[c][j]) for c in wf.RAW} for j in rows}
            step = quiet(live.update, float(chain.times[i]), bars=bars)
            if step is None:
                continue
            seen = {k: tuple(b[c] for c in ("open", "high", "low", "close")) for k, b in bars.items()}
            if prev is not None:
                self.compare(venue, prev, step, seen, (seed, i), counts)
            prev = step

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        self.bounds(counts, (("add", 1200), ("target", 1000), ("exit", 500), ("roll", 300), ("two targets", 50),
                             ("a part, then the roll", 5), ("targets after the roll", 5), ("an add at the roll", 5)))


class SingleInstrumentRuns(Checks):
    """With one or two recorded costs, each with runs of rows where the feed is silent or wrong."""
    SEEDS = 120

    def run_one(self, seed, counts):
        rng = np.random.default_rng(157_000 + seed)
        n = 400
        c = 80_000 + np.cumsum(rng.integers(-1, 2, n) * rng.integers(0, int(rng.choice([20, 60, 200])), n))
        o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n) + rng.integers(-800, 800, n) * (rng.random(n) < .05)
        h, lo = np.maximum(o, c) + rng.integers(0, 6, n), np.minimum(o, c) - rng.integers(0, 6, n)
        rule, (qty, _, kw) = scaled(rng, base.rules(rng)), options(rng, False)
        kw.pop("costs")
        columns, age = int(rng.integers(1, 3)), int(rng.integers(1, 5))
        cost = recorded(rng, n, columns)

        @strategy(size=contracts(qty, point_value=20.0), **kw)
        def s(t: Time, open: P, high: P, low: P, close: P, a: P, b: P) -> Orders:
            return with_costs(rule(t, open, high, low, close), costs((a, b)[:columns], age))
        live, venue, prev = s.live(engine=ENGINES[seed % len(ENGINES)]), ScaledExchange(float(qty), 0.0), None
        latch = Latch(columns)
        for i in range(n):
            bar = tuple(float(x[i]) * TICK for x in (o, h, lo, c))
            row = [float(x[i]) for x in cost]
            if i % 97 == 50:  # restarted from its state, on the other engine now and then
                live = weir.load_state(s, live.state_bytes(), engine=ENGINES[(seed + i) % len(ENGINES)])
            step = quiet(live.update, t=float(us("2026-09-01 00:00") + i * US_H), open=bar[0], high=bar[1], low=bar[2],
                         close=bar[3], a=row[0], b=row[-1])
            if prev is not None:
                venue.slip = 0.0 if any(map(math.isnan, latch.value)) else sum(latch.value)
                self.compare(venue, prev, step, {None: bar}, (seed, i), counts)
            latch.close(row)
            v = step.values
            rests = v["next_entry"] * v["position"] > 0.0 and not (math.isnan(v["entry_limit"]) and math.isnan(v["entry_stop"]))
            if rests and v.get("entry_blocked", 0.0) == 0.0:
                adds = [x for x in step.intents if x["reason"] in ("add", "entry") and x["type"] != "market"]
                self.assertEqual(len(adds), 0 if latch.old(age) else 1, (seed, i))
                counts["an add held back" if latch.old(age) else "an add listed"] += 1
            prev = step

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        self.bounds(counts, (("add", 1000), ("target", 500), ("exit", 300), ("two targets", 30),
                             ("an add held back", 200), ("an add listed", 500)))


if __name__ == "__main__":
    unittest.main()
