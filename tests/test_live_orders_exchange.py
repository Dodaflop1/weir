"""Live orders against a simulated exchange.

``Exchange`` is written from the documented rules (README, designs 0014, 0036, 0037 and 0038). It never sees the
strategy or the broker: only the orders a step lists (``intents``, ``roll["orders"]``, ``on_close`` and
``margin["level"]``), the size and costs a runner knows, and the next bar's prices per contract. Its fills (kind,
contract, price, quantity) must be the backtest's on every bar, over random futures runs (frequent rolls, spread rolls,
rolls without a factor, waiting rolls, expiries) and random single-instrument runs, on both engines.

What a step can't list, so that a fill needs information the runner doesn't get, is named in ``KNOWN``. The exchange
then takes the backtest's position and goes on; the tests count each case and bound it. Kept out of the draws, for the same
reason: ``Costs(max_age=)``, ``exits_on_fill_bar=True`` and sizes worked out at the fill (``percent_of_equity``,
``risk``, a margin or contract cut).

Inputs are exact across platforms: integer tick walks and ``lo + (hi - lo) * rng.random()``.
"""

import collections
import math
import os
import sys
import unittest
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
import weir.futures as wf  # noqa: E402
from weir import (Breakeven, Costs, Margin, Orders, Price, Time, contracts, from_entry, hour, strategy,  # noqa: E402
                  trail, where)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402

from test_futures import CME, US_H, grid, last_of, make_bars, us  # noqa: E402

P = Price(tick=0.25)
TICK = 0.25
ENGINES = ("rust", "python") if weir.engine() == "rust" else ("python",)
NAN = math.nan
isnan = math.isnan

KNOWN = {
    # the account rules and margin act from the fill; no order is listed for a position that isn't open yet
    "a rule on a new position's own bar": 180,
    # the account rules refuse the new position of a reversal (README, prop-firm rules, Live)
    "a reversal whose exit reaches a limit": 25,
    # after a gap in the data, flat_by closes a position at the open or refuses an entry (README, the same place)
    "a bar later than the next one": 30,
    # after a day's last bar the level listed is still that day's; the next bar has the new day's daily floor
    "the account level of a day that is over": 15,
    # the held contract has no bar where it expires: the backtest closes it at its last close
    "an expiry without an open": 15,
    # the account level in the new contract is an estimate, and no liquidation level is given
    "a rule after the roll": 15,
}  # with the most often each may happen in a test


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


class Exchange:
    """A venue and a simple runner: works the listed orders on one bar at a time."""

    def __init__(self, qty, slip, roll_slip=None, spread=False):
        self.qty, self.slip, self.roll_slip, self.spread = qty, slip, slip if roll_slip is None else roll_slip, spread
        self.pos, self.contract = 0.0, None

    # one fill, moved against the trader
    def _exit(self, kind, raw, contract):
        side = 1 if self.pos > 0 else -1
        self.fills.append((kind, contract, raw - side * self.slip, None))
        self.pos, self.contract = 0.0, None

    def _enter(self, side, raw, contract):
        self.fills.append(("entry", contract, raw + side * self.slip, side * self.qty))
        self.pos, self.contract = side * self.qty, contract

    @staticmethod
    def path(o, h, lo, c):
        """The open, the extreme nearer it (the low at a tie), the other one, the close."""
        return [o, h, lo, c] if h - o < o - lo else [o, lo, h, c]

    def _protect(self, points, stops, target, contract):
        """The position's stops (``(price, kind)``) and target along ``points``, the first one an open: a level the open
        is already through fills there; one reached later fills at its own price."""
        side = 1 if self.pos > 0 else -1
        # the nearest stop, the first listed at a tie
        stop, kind = max(stops, key=lambda s: side * s[0]) if stops else (NAN, None)
        through = (points[0] - target) * side >= 0
        # the open is through the target and only a rule's level: the target, an order of the trader's own, comes first
        rule_only = kind == "account" and not any((points[0] - x) * side <= 0 for x, k in stops if k != "account")
        if (points[0] - stop) * side <= 0 and not (through and rule_only):
            return self._exit(kind, points[0], contract)
        if through:
            return self._exit("target", points[0], contract)
        for a, b in zip(points, points[1:]):
            if (b - a) * side < 0 and (b - stop) * side <= 0:
                return self._exit(kind, stop, contract)
            if (b - a) * side > 0 and (b - target) * side >= 0:
                return self._exit("target", target, contract)

    def _levels(self, orders, liquidation):
        stops = [(x["price"], x["reason"]) for x in orders if x["type"] == "stop"]
        if not isnan(liquidation):
            stops.append((liquidation, "liquidation"))
        return stops, next((x["price"] for x in orders if x["type"] == "limit"), NAN)

    def _rest(self, order, bar):
        """The price a resting entry fills at on ``bar`` (NaN: it doesn't)."""
        o, h, lo, _ = bar
        side, price = order["side"], order["price"]
        best, worst = (lo, h) if side > 0 else (h, lo)
        kind = order["type"]
        if kind == "stop_limit" and (o - order["limit"]) * side > 0:  # opened past its limit: a limit from here on
            kind, price = "limit", order["limit"]
        if kind == "limit":
            return o if (o - price) * side <= 0 else price if (best - price) * side <= 0 else NAN
        return o if (o - price) * side >= 0 else price if (worst - price) * side >= 0 else NAN

    def orders(self, step, roll, opens):
        """The orders to work on this bar: the intents whose contract opens there, and the case of ``roll["orders"]``
        that holds."""
        now = [x for x in step.intents if x.get("contract") in opens]
        if roll is not None and roll["from"] in opens:
            now += roll["orders"]["both_open" if roll["to"] in opens else "only_old_open"]
        return now

    def bar(self, step, bars, on_close):
        """Works ``step``'s orders on the next bar, ``bars``: contract -> (open, high, low, close), absent without one.
        ``on_close``: that bar's own market-on-close orders. Returns the fills."""
        self.fills = []
        roll = getattr(step, "roll", None)
        opens = {k: b[0] for k, b in bars.items()}
        # the new contract's orders after the roll are for a position that isn't there yet
        after = roll["orders"]["after_roll"] if roll is not None else []
        now = self.orders(step, roll, opens)
        entries = [x for x in now if x["reason"] == "entry"]
        legs = [x for x in now if x["reason"] == "roll"]
        held = [x for x in now if x["reason"] not in ("entry", "roll")]
        markets = [x for x in held if x["type"] == "market"]
        levels = self._levels(held, step.margin["level"] if step.margin is not None else NAN)
        assert len(entries) <= 1 and len(markets) <= 1, now  # never two orders for one thing
        was = self.contract
        done = False  # an order for the open closed the position there: a resting entry waits for the next bar
        if legs:
            old, new = legs[0]["contract"], legs[-1].get("to", legs[-1]["contract"])
            self._protect([opens[old]], *levels, old)  # the old contract opened through a level: closed, not rolled
            if self.pos:
                side = 1 if self.pos > 0 else -1
                s_old, s_new = (0.0 if self.spread else self.roll_slip), self.roll_slip
                self.fills += [("roll", old, opens[old] - side * s_old, -self.pos),
                               ("roll", new, opens[new] + side * s_new, self.pos)]
                self.contract = new
                rule = next((x["price"] for x in held if x["reason"] == "account"), None)
                after = [{**x, "price": rule + opens[new] - opens[old]} if x.get("estimate") else x for x in after]
                self._protect(self.path(*bars[new]), *self._levels(after, NAN), new)
                done = True
        elif self.pos:
            turn = [x for x in entries if x["type"] == "market" and x["side"] * self.pos < 0]
            if was not in opens:
                done = True
            elif markets:
                self._exit(markets[0]["reason"], opens[was], was)
                done = not turn
            elif turn:
                self._exit("reverse", opens[was], was)
            else:
                self._protect(self.path(*bars[was]), *levels, was)
                done = True
        if not self.pos and not done and entries:
            order = entries[0]
            contract = order.get("contract")
            raw = opens[contract] if order["type"] == "market" else self._rest(order, bars[contract])
            if not isnan(raw):
                self._enter(order["side"], raw, contract)
        if self.pos and on_close and self.contract in bars:
            self._exit(on_close[0]["reason"], bars[self.contract][3], self.contract)
        return self.fills


# --- random strategies --------------------------------------------------------------------------------------------
def rules(rng):
    """The orders of a random strategy as a function of its inputs, every number taken from one bar alone."""
    def p(x):
        return rng.random() < x

    def u(a, b):
        return a + (b - a) * rng.random()
    kind = str(rng.choice(["market", "limit", "stop", "stop_limit"]))
    turn = kind == "market" and p(.5)
    stop = str(rng.choice(["none", "entry", "level", "trail", "trail_entry"]))
    target, even = str(rng.choice(["none", "entry", "level"])), stop != "none" and p(.4)
    every, leave, frozen = int(rng.integers(1, 5)), int(rng.integers(0, 7)), bool(p(.4))
    d, g = (u(.0005, .003), u(.0005, .003)) if p(.4) else (u(.002, .02), u(.002, .02))
    far = from_entry(g / 3) if p(.5) else None
    expire = int(rng.integers(1, 6)) if kind != "market" and p(.5) else None
    cancel, moc = kind != "market" and p(.3), p(.2)

    def orders(t, open, high, low, close):
        h, side = hour(t, "UTC"), where(close > open, 1.0, -1.0)
        kw = {}
        if stop != "none":
            kw["stop"] = {"entry": lambda: from_entry(-d), "level": lambda: close * (1.0 - side * d),
                          "trail": lambda: trail(close * d, activate=far),
                          "trail_entry": lambda: trail(from_entry(d), activate=far)}[stop]()
        if target != "none":
            kw["target"] = from_entry(g) if target == "entry" else close * (1.0 + side * g)
        if even:
            kw["breakeven"] = Breakeven(from_entry(d / 2), offset=from_entry(.0005))
        if kind == "limit":
            kw["entry_type"] = weir.limit(close * (1.0 - side * .002))
        elif kind == "stop":
            kw["entry_type"] = weir.stop(close * (1.0 + side * .002))
        elif kind == "stop_limit":
            kw["entry_type"] = weir.stop_limit(close * (1.0 + side * .002), close * (1.0 + side * .003))
        if expire is not None:
            kw["expire"] = expire
        if cancel:
            kw["cancel"] = h % 5 == 3
        if leave:
            kw["exit"] = h % 7 == leave
        if moc:
            kw["exit_on_close"] = h == 20
        return Orders(entry=where(h % every == 0, side, 0.0), when_in_position="reverse" if turn else "ignore",
                      frozen=frozen, **kw)
    return orders


def options(rng):
    """The size, costs, margin and account rules. Sizes never depend on the fill (see the module's docstring)."""
    qty, slip = int(rng.integers(1, 4)), int(rng.integers(0, 3))
    kw = {"capital": 2_000_000.0, "costs": Costs(slippage_ticks=slip, commission_per_unit=2.5)}
    if rng.random() < .3:
        kw.update(bar="1h", account_rules=AccountRules(
            calendar=CME, daily_loss=DailyLoss(float(rng.choice([3_000, 8_000]))), max_contracts=5,
            max_drawdown=MaxDrawdown(400_000.0), max_trades_per_day=[None, 3][int(rng.integers(0, 2))],
            flat_by=[None, "15:10"][int(rng.integers(0, 2))]))
    return qty, slip * TICK, kw


def dense_chain(seed, rng, daily):
    """Seven contracts, each the front one for two days (eight on daily bars), so that rolls are frequent; the last
    has no next one. Some bars missing, some opening gaps, and now and then a next contract that stops opening."""
    n, days = (6, 8) if daily else (7, 2)
    day, ends = pd.Timestamp("2026-09-01"), []
    while len(ends) < n:
        day += pd.Timedelta(days=days)
        while day.weekday() >= 5:
            day += pd.Timedelta(days=1)
        ends.append(day)
    names = [f"NQ{i:02d}" for i in range(n)]
    table = pd.DataFrame({"contract": names, "last_trade": [us(f"{x:%Y-%m-%d} 08:30") for x in ends],
                          "first_notice": NAN})
    times = grid("2026-08-31 00:00", f"{ends[-1]:%Y-%m-%d} 20:00", 24 * US_H if daily else US_H)
    df = make_bars(times, names, rng, carry=int(rng.choice([1100, -600, 0, 37])), step=int(rng.choice([20, 60, 200])),
                   last=last_of(table))
    gap = rng.random(len(df)) < float(rng.choice([0, .05, .3]))
    df.loc[gap, "open"] += rng.integers(-800, 800, int(gap.sum())) * TICK
    df["high"], df["low"] = df[["open", "high", "close"]].max(axis=1), df[["open", "low", "close"]].min(axis=1)
    keep = rng.random(len(df)) >= float(rng.choice([0, .03, .2]))
    if seed % 4 == 0 and not daily:
        # NQ03 has no bar once the roll into it is decided, until NQ02's last bar or past it
        end = pd.Timestamp(int(table["last_trade"][2]), unit="us", tz="UTC")
        until = end - pd.Timedelta(hours=2 if seed % 8 == 0 else 0)
        keep &= ~((df["contract"] == "NQ03") & (df["t"] >= end - pd.Timedelta(hours=24)) & (df["t"] < until)).to_numpy()
    if seed % 4 == 1:  # a next contract with no bar from before the roll's instant to the cutoff: a roll with no factor
        for k in range(1, n):
            cutoff = pd.Timestamp(us(f"{ends[k - 1] - pd.Timedelta(days=1):%Y-%m-%d} 16:00"), unit="us", tz="UTC")
            keep &= ~((df["contract"] == names[k]) & (df["t"] < cutoff) & (df["t"] >= cutoff - pd.Timedelta(hours=9))
                      ).to_numpy()
    return wf.Chain(df[keep].reset_index(drop=True), table), table


class FuturesRuns(unittest.TestCase):
    SEEDS = 240

    def run_one(self, seed, counts):
        rng = np.random.default_rng(31_000 + seed)
        daily = seed % 8 == 7
        chain, table = dense_chain(seed, rng, daily)
        rule, (qty, slip, kw) = rules(rng), options(rng)
        if daily:
            kw = {k: v for k, v in kw.items() if k not in ("bar", "account_rules")}
        roll_slip, fill = None, "legs"
        style = int(rng.integers(0, 3))
        if style:
            roll_slip, fill = .5, ("legs", "spread")[style - 1]
            kw.update(roll_costs=Costs(slippage_ticks=2), roll_fill=fill)
        if rng.random() < .3:
            kw["margin"] = Margin.per_contract(initial=20_000.0, maintenance=18_000.0)

        bar = "1D" if daily else "1h"

        @strategy(futures=wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=1), bar=bar, calendar=CME),
                  size=contracts(qty), **kw)
        def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
            return rule(t, open, high, low, close)
        live = s.live(contracts=table, engine=ENGINES[seed % len(ENGINES)])
        venue, prev = Exchange(float(qty), slip, roll_slip, fill == "spread"), None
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
        counts["runs"] += 1

    def compare(self, venue, prev, step, seen, where_, counts):
        before = venue.pos
        got = venue.bar(prev, seen, step.on_close)
        want = [(f["kind"], f.get("contract"), f["price"], f.get("qty")) for f in step.expected_fills]
        roll = getattr(prev, "roll", None)
        kinds = [w[0] for w in want]
        for k in kinds:
            counts[k] += 1
        if roll is not None and len(kinds) and kinds[0] == "roll":
            counts["no factor"] += isnan(roll["factor"])
            counts["spread"] += any(x["type"] == "calendar_spread" for x in roll["legs"])
            counts["exit after the roll"] += len(kinds) > 2 and kinds[2] in ("stop", "target")
            counts["on its last bar"] += any(x["reason"] == "expiry" for x in prev.intents + roll["orders"]["only_old_open"])
        if roll is not None and roll["carried"]:
            counts["waiting"] += 1
        if roll is not None and roll["to"] not in seen and roll["from"] in seen:
            counts["entered in the old one"] += "entry" in kinds
        # an exit or a reversal on a contract's last open is reported as its expiry
        same = len(got) == len(want) and all(
            (g[0] == w[0] or (w[0] == "expiry" and g[0] in ("exit", "reverse"))) and g[1] == w[1] and abs(g[2] - w[2]) < 1e-9 and (g[3] is None or g[3] == w[3]) for g, w in zip(got, want)
        ) and venue.pos == step.values["position"]
        if not same:
            why = self.known(prev, step, roll, seen, kinds, before, got)
            self.assertIsNotNone(why, f"{where_}: exchange {got} != backtest {want}\n orders {prev.intents}\n roll "
                                      f"{roll}\n bars {seen}")
            counts[why] += 1
        venue.pos, venue.contract = step.values["position"], getattr(step, "contract", None) if step.values[
            "position"] else None

    def known(self, prev, step, roll, seen, kinds, before, got):
        """Which of ``KNOWN`` explains a difference, from what happened on the bar."""
        ruled = {"account", "liquidation"} & set(kinds)
        if ruled and "entry" in kinds:
            return "a rule on a new position's own bar"
        if "roll" in kinds and (ruled or any(f[0] == "account" for f in got)):
            return "a rule after the roll"
        if prev.evaluation is not None and step.evaluation["day"] != prev.evaluation["day"] and (
                ruled or any(f[0] == "account" for f in got)):
            return "the account level of a day that is over"
        if kinds == ["reverse"]:
            return "a reversal whose exit reaches a limit"
        if (kinds[:1] == ["flat_time"] and step.values["flat_gap"] != 0.0) or (
                not kinds and step.values.get("rule_refused", 0.0) != 0.0):
            return "a bar later than the next one"
        if kinds[:1] == ["expiry"] and prev.contract not in seen:
            return "an expiry without an open"
        return None

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        for k, least in (("entry", 4000), ("reverse", 1000), ("exit", 1000), ("stop", 500), ("target", 700),
                         ("roll", 350), ("expiry", 45), ("close", 60), ("account", 60), ("flat_time", 50), ("spread", 45),
                         ("no factor", 15), ("on its last bar", 15), ("waiting", 120), ("exit after the roll", 8),
                         ("entered in the old one", 40)):
            self.assertGreaterEqual(counts[k], least, (k, dict(counts)))
        for k, most in KNOWN.items():
            self.assertLessEqual(counts[k], most, (k, dict(counts)))


class NaiveRunner(Exchange):
    """A program that doesn't know ``roll["orders"]``: it works ``intents`` alone."""

    def orders(self, step, roll, opens):
        return super().orders(step, None, opens)


class NaiveRuns(FuturesRuns):
    """What a program that reads ``intents`` alone does on a bar it starts level with the backtest, as the README's
    check of the position on every step makes sure. It may miss a roll or an entry; it trades nothing twice, never
    opens a position in the next contract, and keeps its stop in the old one."""
    SEEDS = 60

    def compare(self, venue, prev, step, seen, where_, counts):
        roll = prev.roll
        if roll is not None:
            naive = NaiveRunner(venue.qty, venue.slip)
            naive.pos, naive.contract = venue.pos, venue.contract
            for x in prev.intents:
                self.assertNotEqual(x["reason"], "roll", where_)
                self.assertIsNotNone(x.get("price", 0.0), where_)
            if venue.pos:
                self.assertEqual({x["contract"] for x in prev.intents}, {venue.contract}, where_)
                close = [x for x in prev.intents if x["type"] == "market"]
                stops = {x["reason"]: x["price"] for x in prev.intents if x["type"] == "stop"}
                if not close and not isnan(prev.values["stop"]):
                    self.assertEqual(stops["stop"], prev.values["stop"], where_)
            fills = naive.bar(prev, seen, step.on_close if venue.contract in seen else [])
            closed = [f for f in fills if f[0] != "entry"]
            self.assertLessEqual(len(closed), 1 + len(fills) - len(closed), (where_, fills))
            self.assertLessEqual(len(fills) - len(closed), 1, (where_, fills))
            self.assertLessEqual(abs(naive.pos), venue.qty, (where_, fills))
            if venue.pos:
                self.assertIn((naive.pos, naive.contract), ((venue.pos, venue.contract), (0.0, None)), (where_, fills))
            counts["checked"] += 1
            counts["kept what the backtest rolled"] += bool(naive.pos) and step.contract != naive.contract
        super().compare(venue, prev, step, seen, where_, counts)

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            self.run_one(seed, counts)
        self.assertGreaterEqual(counts["checked"], 500, dict(counts))
        self.assertGreaterEqual(counts["kept what the backtest rolled"], 50, dict(counts))


class SingleInstrumentRuns(unittest.TestCase):
    """The same exchange on strategies without futures."""
    SEEDS = 120
    compare, known = FuturesRuns.compare, FuturesRuns.known

    def test_the_orders_give_the_backtests_fills(self):
        counts = collections.Counter()
        for seed in range(self.SEEDS):
            rng = np.random.default_rng(57_000 + seed)
            n, lag = 400, US_H
            c = 80_000 + np.cumsum(rng.integers(-1, 2, n) * rng.integers(0, int(rng.choice([20, 60, 200])), n))
            o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n) + rng.integers(-800, 800, n) * (rng.random(n) < .05)
            h, lo = np.maximum(o, c) + rng.integers(0, 6, n), np.minimum(o, c) - rng.integers(0, 6, n)
            times = us("2026-09-01 00:00") + np.arange(n) * lag
            rule, (qty, slip, kw) = rules(rng), options(rng)

            @strategy(size=contracts(qty, point_value=20.0), **kw)
            def s(t: Time, open: P, high: P, low: P, close: P) -> Orders:
                return rule(t, open, high, low, close)
            live, venue, prev = s.live(engine=ENGINES[seed % len(ENGINES)]), Exchange(float(qty), slip), None
            for i in range(n):
                bar = tuple(float(x[i]) * TICK for x in (o, h, lo, c))
                step = quiet(live.update, t=float(times[i]), open=bar[0], high=bar[1], low=bar[2], close=bar[3])
                if prev is not None:
                    self.compare(venue, prev, step, {None: bar}, (seed, i), counts)
                prev = step
        for k, least in (("entry", 2500), ("reverse", 400), ("exit", 1000), ("stop", 300), ("target", 500),
                         ("close", 40), ("account", 30)):
            self.assertGreaterEqual(counts[k], least, (k, dict(counts)))
        for k, most in KNOWN.items():
            self.assertLessEqual(counts[k], most, (k, dict(counts)))


if __name__ == "__main__":
    unittest.main()
