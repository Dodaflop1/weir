"""A simulated exchange (design 0034, D16): both roles of the contract in one process, on bars of the past.

It fills from the bars by TradingView's rules, written here again without a line of the engine's, so with every fault
off its fills are the backtest's, but for what a volume cap or margin takes from an order inside its bar. With faults it misbehaves the way a real venue does, always the same way for one
seed. It has a clock of its own and never waits: time passes only while the runner polls.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import heapq
import math
import random
import threading
from collections import Counter
from dataclasses import dataclass, replace
from decimal import Decimal

from .. import durations
from .contract import (Account, Capabilities, Execution, InstrumentInfo, Notice, Order, OrderState, OrderUpdate)
from .paper import decimal_text
from .sources import Bar, CsvBars

CLOSE, BAR, OPEN, LATER = range(4)  # what happens first at one instant: a bar ends, it is told, the next one opens
ZERO = Decimal(0)


class SimCrash(BaseException):
    """The runner's process "dies" here (``Faults.crash``). Not an ``Exception``, so that nothing handles it."""


@dataclass(frozen=True)
class Faults:
    """How a ``SimExchange`` misbehaves. Everything is off by default. The numbers from 0 to 1 are chances: of each
    order, report or bar.

    * Orders: ``latency`` (an order's way there), ``partial`` (filled in two or three pieces, up to bars apart),
      ``reject``, ``cancel`` (the venue ends an order by itself).
    * Reports: ``positions_lag`` (how long ``positions`` is without an execution), ``report_latency``, ``duplicate``
      (told twice), ``reorder`` (told after later ones).
    * Bars: ``late`` (after the next one), ``repeat``, ``missing`` (the venue traded, and the bar never comes),
      ``revised`` (told again with another close).
    * The connection: ``disconnect`` (a chance per bar) for ``disconnect_for``; ``hang`` names a call that never gives
      back (``"submit"``); ``crash`` ends the runner at that call, counted from 1. ``clock_skew_ms``: how far ahead
      the runner's clock is."""
    seed: int = 0
    latency: str = "0s"
    report_latency: str = "0s"
    partial: float = 0.0
    reject: float = 0.0
    cancel: float = 0.0
    duplicate: float = 0.0
    reorder: float = 0.0
    late: float = 0.0
    repeat: float = 0.0
    missing: float = 0.0
    revised: float = 0.0
    disconnect: float = 0.0
    disconnect_for: str = "1min"
    hang: str | None = None
    crash: int | None = None
    clock_skew_ms: float = 0.0
    positions_lag: str = "0s"


class _Resting:
    """An order at the exchange."""
    __slots__ = ("order", "left", "price", "limit", "triggered", "slices", "after", "ends")

    def __init__(self, order: Order):
        self.order, self.left = order, Decimal(order.qty)
        self.price = None if order.price is None else float(order.price)
        self.limit = None if order.limit is None else float(order.limit)
        self.triggered = order.type == "market"  # it takes the price there is
        self.slices: list = []  # the pieces it fills in, when not in one
        self.after = 0          # the point of its instrument's path it can fill from
        self.ends = False       # the venue will cancel it

    @property
    def sign(self) -> int:
        return 1 if self.order.side == "buy" else -1

    def reached(self, price: float) -> bool:
        """Whether the order can fill at ``price``. A stop-limit whose stop is reached is a limit from there on."""
        typ = self.order.type
        if typ == "stop_limit" and not self.triggered:
            if self.sign * price < self.sign * self.price:
                return False
            self.triggered = True
        if typ == "limit" or typ == "stop_limit":
            level = self.price if typ == "limit" else self.limit
            return self.sign * price <= self.sign * level
        return self.triggered or self.sign * price >= self.sign * self.price

    def level(self) -> float:
        """The price that would fill it next."""
        typ = self.order.type
        if typ == "stop_limit" and self.triggered:
            return self.limit
        return self.price


class SimExchange:
    """A simulated exchange over the bars of a file or a frame, for tests and rehearsals: a ``BarSource`` and a
    ``Broker`` in one. Give the same object as both, ``Runner(strategy, bars=sim, broker=sim, ...)``.

    ``data``, ``time`` and ``tz`` are ``CsvBars``'s, and ``bar`` and ``calendar`` the run's. ``slippage`` moves every
    fill against the trader, per unit; ``commission_pct`` is charged on its value. ``capital`` is the account's cash
    at the start. ``faults`` says how it misbehaves (``Faults``), and ``planted`` counts what it did.
    ``capabilities`` and ``info`` (``{instrument: InstrumentInfo}``) say what it accepts.

    An order that reaches it between two bars fills at the next one's open; inside a bar, at the last price of the
    bar's path: open, the extreme nearer the open, the other one, close, at even times. ``received`` is every order it
    was sent, ``executed`` every ``Execution`` it made, and ``pass_time("1h")`` lets time pass with nobody listening, as
    while a runner is down. It outlives the runner: a new one on the same object finds its orders and positions there.

    **It is kinder than a real venue,** also with every fault on. Any quantity fills at any price of the path, with no
    queue: a limit order as soon as its price is touched, a stop exactly at its level unless the price jumps past it.
    There is no spread, and no slippage unless you give it. It never refuses for lack of margin, liquidates, halts
    trading, limits how often it is called or checks ticks, lots and smallest orders. It charges no funding, borrow or
    interest. Its list of open orders is always right, and a late report always comes in the end.

    ``instruments`` and ``inputs`` name what its bars are of. The attribute ``connected`` and ``clock()`` are private."""

    name = "sim"
    secrets: tuple = ()

    def __init__(self, data, *, bar, faults: Faults | None = None, slippage: float = 0.0, commission_pct: float = 0.0,
                 capital: float = 100_000.0, calendar=None, time: str | None = None, tz: str | None = None,
                 capabilities: Capabilities | None = None, info: dict | None = None):
        from .expected import Grid
        self.faults = Faults() if faults is None else faults
        self.capabilities = Capabilities(dead_man=True) if capabilities is None else capabilities
        self.received: list = []
        self.planted: Counter = Counter()
        self._info = dict(info or {})
        self._slippage, self._commission, self._cash = float(slippage), float(commission_pct) / 100, float(capital)
        self._bar_us = durations.parse(bar)
        self._latency = durations.parse(self.faults.latency, zero=True)
        self._report_latency = durations.parse(self.faults.report_latency, zero=True)
        self._lag = durations.parse(self.faults.positions_lag, zero=True)
        self._away = durations.parse(self.faults.disconnect_for)
        self._skew = int(self.faults.clock_skew_ms * 1000)
        self._random = random.Random(self.faults.seed)
        self.connected = True
        self._calls = self._count = 0
        source = data if isinstance(data, CsvBars) else CsvBars(data, time=time, tz=tz)
        if source.instrument is None:
            raise ValueError("a simulated exchange needs an `instrument` column in its bars")
        if calendar is not None:
            source.grid = Grid(calendar, self._bar_us)
        self._read(source)
        self._orders: dict = {}      # id -> _Resting
        self._ids: set = set()
        self._units: dict = {}       # instrument -> Decimal
        self._reports: list = []     # every execution and outcome so far
        self._told_at: dict = {}     # order id -> when the last of its executions is told
        self._out: list = []         # what the next poll gives
        self._told: set = set()      # the bars given, by poll or history: (instrument, index)
        self._point: dict = {i: 0 for i in self.instruments}  # the points of each path so far
        self._price: dict = {}       # instrument -> the price now
        self._trading: set = set()   # the instruments inside a bar
        self._ttl = None

    # --- the bars ------------------------------------------------------------------------
    def _read(self, source) -> None:
        skip = {"instrument", "arrived", source.time}
        names = [c for c in source._cols if c not in skip]
        columns = source.columns([(c, False) for c in names])
        ends = source._ends(self._bar_us)
        self.inputs = names  # what its bars carry
        self.instruments = source.instruments
        self._bars: dict = {i: [] for i in self.instruments}
        for r in sorted(range(len(source)), key=lambda r: int(source.t[r])):
            self._bars[source.instrument[r]].append(
                (int(source.t[r]), int(ends[r]), {c: float(columns[c][r]) for c in names}))
        self._queue, self._seq = [], 0
        for inst, bars in self._bars.items():
            for i, (t, end, v) in enumerate(bars):
                o, h, low, c = (v[k] for k in ("open", "high", "low", "close"))
                if not math.isnan(o + h + low + c):
                    first, second = (h, low) if h - o < o - low else (low, h)
                    third = (end - t) // 3
                    self._at(t, OPEN, ("price", inst, o, "open"))
                    self._at(t + third, LATER, ("price", inst, first, ""))
                    self._at(t + 2 * third, LATER, ("price", inst, second, ""))
                    self._at(end, CLOSE, ("price", inst, c, "close"))
                self._at(end, BAR, ("bar", inst, i))
        self.now = min((b[0][0] for b in self._bars.values() if b), default=0)
        for inst, bars in self._bars.items():
            for i in range(len(bars)):
                self._plan(inst, i)

    def _at(self, when: int, phase: int, what: tuple) -> None:
        heapq.heappush(self._queue, (when, phase, self._seq, what))
        self._seq += 1

    def _chance(self, name: str) -> bool:
        p = getattr(self.faults, name)
        if p <= 0.0 or self._random.random() >= p:
            return False
        self.planted[name] += 1
        return True

    def _plan(self, inst, i) -> None:
        """This bar's faults, drawn once."""
        t, end, _ = self._bars[inst][i]
        plan = self.__dict__.setdefault("_plans", {})
        plan[inst, i] = next((f for f in ("missing", "late", "repeat", "revised") if self._chance(f)), "")
        if self._chance("disconnect"):
            at = t + (end - t) // 2
            self._at(at, LATER, ("drop",))
            self._at(at + self._away, LATER, ("back",))

    def _bar(self, inst, i, close=None) -> Bar:
        t, _, v = self._bars[inst][i]
        return Bar(inst, t, dict(v) if close is None else {**v, "close": close})

    def _tell_bar(self, inst, i) -> None:
        what = self._plans[inst, i]
        end = self._bars[inst][i][1]
        if what == "missing":
            return
        if what == "late" and i + 1 < len(self._bars[inst]):
            self._at(self._bars[inst][i + 1][1], LATER, ("told", self._bar(inst, i)))
            return
        self._told.add((inst, i))
        self._out.append(self._bar(inst, i))
        if what == "repeat":
            self._at(end + self._bar_us // 2, LATER, ("told", self._bar(inst, i)))
        elif what == "revised":
            self._at(end + self._bar_us // 2, LATER, ("told", self._bar(inst, i, self._bars[inst][i][2]["low"])))

    @property
    def executed(self) -> list:
        return [x for x in self._reports if isinstance(x, Execution)]

    @property
    def ended(self) -> bool:
        """Whether every bar has been told and nothing more will happen."""
        return not self._out and all(what[0] == "ttl" for *_, what in self._queue)

    # --- time ----------------------------------------------------------------------------
    def clock(self) -> int:
        return self.now + self._skew

    def _call(self, name: str, reach: bool = True) -> None:
        self._calls += 1
        if self.faults.crash == self._calls:
            raise SimCrash(name)
        if self.faults.hang == name:
            threading.Event().wait()
        if reach and not self.connected:
            raise ConnectionError("the simulated exchange is disconnected")

    def poll(self, timeout: float = 0.0) -> list:
        self._call("poll", reach=False)
        until = self.now + max(0.0, timeout) * 1e6
        while not self._ready() and self._queue and self._queue[0][0] <= until:
            self._next()
        if not self._ready():
            if self._queue or until < math.inf:
                self.now = max(self.now, int(until)) if until < math.inf else self.now
            return []
        out, self._out = self._out, []
        return out

    def _ready(self) -> bool:
        return bool(self._out) and (self.connected or isinstance(self._out[-1], Notice))

    def _next(self) -> None:
        """The next thing that happens, with all others of its kind at that instant."""
        when, phase = self._queue[0][:2]
        self.now = max(self.now, when)
        while self._queue and self._queue[0][:2] == (when, phase):
            what = heapq.heappop(self._queue)[3]
            getattr(self, "_on_" + what[0])(*what[1:])
            if what[0] in ("drop", "back"):
                break

    def pass_time(self, length) -> None:
        """Let ``length`` (``"1h"``) pass with nobody listening."""
        until = self.now + durations.parse(length)
        while self._queue and self._queue[0][0] <= until:
            self._next()
        self.now, self._out = until, []

    def _on_bar(self, inst, i) -> None:
        self._tell_bar(inst, i)

    def _on_told(self, x) -> None:
        self._out.append(x)

    def _on_drop(self) -> None:
        if not self.connected:
            return
        self.connected = False
        self._out.append(Notice("disconnected", self.now))

    def _on_back(self) -> None:
        self.connected = True
        self._out = [x for x in self._out if not isinstance(x, (Execution, OrderUpdate))]
        self._out += [Notice("reconnected", self.now), *self._reports]

    def _on_ttl(self) -> None:
        if self._ttl > self.now:  # renewed since
            self._at(self._ttl, LATER, ("ttl",))
            return
        self._ttl = None
        self._cancel_entries()

    # --- the broker's calls ------------------------------------------------------------------
    def connect(self, secrets: dict, endpoint: str) -> None:
        self._call("connect", reach=False)
        if endpoint != "paper":
            raise ValueError("a simulated exchange has no real money")
        self.connected = True
        self._out = [x for x in self._out if isinstance(x, Bar)] + list(self._reports)

    def subscribe(self, instruments, bar) -> None:
        unknown = [i for i in instruments if i not in self._bars]
        if unknown:
            raise ValueError(f"the simulated exchange has no {unknown[0]!r}")
        if durations.parse(bar) != self._bar_us:
            raise ValueError("the simulated exchange has bars of another length")

    def history(self, instrument: str, start_us: int, end_us: int, bar: str) -> list:
        self._call("history")
        out = []
        for i, (t, end, _) in enumerate(self._bars[instrument]):
            if start_us <= t < end_us and end <= self.now and self._plans[instrument, i] != "missing":
                out.append(self._bar(instrument, i))
        return out

    def instrument(self, name: str) -> InstrumentInfo:
        self._call("instrument")
        return self._info.get(name, InstrumentInfo(name))

    def submit(self, order: Order) -> None:
        self._call("submit")
        if order.id in self._ids:
            return
        self._ids.add(order.id)
        self.received.append(order)
        o = _Resting(order)
        o.ends = self._chance("cancel")
        if self._chance("reject"):
            self._end(o, "reject", "refused by a planted fault")
        elif self._latency:
            self._at(self.now + self._latency, LATER, ("arrive", o))
        else:
            self._on_arrive(o)

    def _on_arrive(self, o) -> None:
        order, caps = o.order, self.capabilities
        why = None
        if order.type not in caps.order_types or order.tif not in caps.tifs:
            why = f"a {order.type} order ({order.tif}) isn't accepted"
        elif order.reduce_only and not caps.reduce_only or order.link and not (caps.linked or caps.attached_brackets):
            why = "reduce-only and linked orders aren't accepted"
        elif order.reduce_only and self._units.get(order.instrument, ZERO) * o.sign >= 0:
            why = "reduce-only, and there is nothing to reduce"
        elif not caps.fractional and o.left != o.left.to_integral_value():
            why = "not a whole quantity"
        if why:
            self._end(o, "reject", why)
            return
        self._orders[order.id] = o
        o.slices = self._pieces(o)
        o.after = self._point[order.instrument]
        self._match(order.instrument, None)

    def _pieces(self, o) -> list:
        """What fills of an order before its last piece."""
        if o.left <= 1 or not self._chance("partial"):
            return []
        half = o.left // 2 if o.left == o.left.to_integral_value() else o.left / 2
        more = half // 2 if half == half.to_integral_value() and half > 3 else None
        return [half] if more is None or self._random.random() < 0.5 else [half, more]

    def _pause(self) -> int:
        """How many points of the path, four to a bar, until an order's next piece."""
        return self._random.randint(1, 6)

    def cancel(self, order_id: str) -> None:
        self._call("cancel")
        if self._latency:
            self._at(self.now + self._latency, LATER, ("cancel", order_id))
        else:
            self._on_cancel(order_id)

    def _on_cancel(self, order_id, note="") -> None:
        o = self._orders.pop(order_id, None)
        if o is not None:
            self._end(o, "cancel", note)

    def amend(self, order_id: str, *, qty: str | None = None, price: str | None = None) -> None:
        self._call("amend")
        o = self._orders.get(order_id)
        if o is None:
            return
        if qty is not None:
            o.left, o.slices = Decimal(qty), []
        if price is not None:
            o.price = float(price)
        self._match(o.order.instrument, None)

    def _cancel_entries(self) -> None:
        for i in [i for i, o in self._orders.items() if not o.order.reduce_only]:
            self._on_cancel(i)

    def open_orders(self) -> list:
        self._call("open_orders")
        waiting = [w[1] for *_, w in self._queue if w[0] == "arrive"]
        return [OrderState(o.order if o.price is None else replace(o.order, price=decimal_text(o.price)),
                           format(o.left, "f"))
                for o in [*self._orders.values(), *waiting]]

    def positions(self) -> dict:
        self._call("positions")
        out = dict(self._units)
        for x in self._reports if self._lag else ():
            if isinstance(x, Execution) and x.time_us > self.now - self._lag:
                out[x.instrument] -= Decimal(x.qty) * (1 if x.side == "buy" else -1)
        return {i: q for i, q in out.items() if q}

    def account(self) -> Account:
        self._call("account")
        held = math.fsum(float(q) * self._price[i] for i, q in self._units.items() if q)
        return Account(repr(self._cash + held), repr(self._cash))

    def time(self) -> int:
        self._call("time")
        return self.now

    def heartbeat(self, ttl_s: float) -> None:
        self._call("heartbeat")
        if self._ttl is None:
            self._at(self.now + int(ttl_s * 1e6), LATER, ("ttl",))
        self._ttl = self.now + int(ttl_s * 1e6)

    def close(self) -> None:
        pass

    # --- the matching ------------------------------------------------------------------------
    def _on_price(self, inst, price, kind) -> None:
        self._point[inst] += 1
        if kind == "open":
            self._trading.add(inst)
            self._price[inst] = price
        self._match(inst, price)
        self._price[inst] = price
        if kind == "close":
            self._trading.discard(inst)
        for i in [i for i, o in self._orders.items() if o.ends and o.order.instrument == inst]:
            self._on_cancel(i, "cancelled by the venue")

    def _match(self, inst, to) -> None:
        """Fill what the price reaches on its way to ``to``, in the order it gets there; None: where it is now."""
        if inst not in self._trading:
            return
        at = self._price[inst]
        to = at if to is None else to
        while True:
            mine = [o for o in self._orders.values() if o.order.instrument == inst and o.after <= self._point[inst]]
            here = [o for o in mine if o.reached(at)]
            if here:  # market orders first, then stops, then limits
                rank = {"market": 0, "stop": 1}
                o = min(here, key=lambda o: rank.get(o.order.type, 2))
            else:
                low, high = min(at, to), max(at, to)
                ahead = [(abs(o.level() - at), o.order.type != "stop", n, o) for n, o in enumerate(mine)
                         if low <= o.level() <= high]
                hit = None
                for _, _, _, x in sorted(ahead, key=lambda x: x[:3]):
                    if x.order.type == "stop_limit" and not x.triggered or x.reached(x.level()) and x.reached(to):
                        hit = x
                        break
                if hit is None:
                    return
                at = hit.level()
                if not hit.reached(at):
                    continue  # its stop is passed: a limit from here on
                o = hit
            self._fill(o, at)

    def _fill(self, o, raw: float) -> None:
        inst, sign = o.order.instrument, o.sign
        held = self._units.get(inst, ZERO)
        q = o.slices.pop(0) if o.slices else o.left
        if o.order.reduce_only:
            q = min(q, -held * sign)
            if q <= 0:
                self._on_cancel(o.order.id, "nothing left to reduce")
                return
        price = raw + sign * self._slippage
        o.left -= q
        if o.order.type == "stop":
            o.triggered = True
        o.after = self._point[inst] + (self._pause() if o.left else 0)  # a next piece comes later, perhaps bars later
        self._units[inst] = held + sign * q
        fee = self._commission * abs(price) * float(q)
        self._cash -= sign * float(q) * price + fee
        self._count += 1
        self._report(Execution(o.order.id, f"x{self._count}", inst, self.now, o.order.side, format(q, "f"),
                               decimal_text(price), decimal_text(fee) if self._commission else None))
        if o.left <= 0:
            self._orders.pop(o.order.id, None)
        if o.order.link:
            for i in [i for i, x in self._orders.items() if x is not o and x.order.link == o.order.link]:
                self._on_cancel(i, "linked to one that filled")

    def _end(self, o, kind, note="") -> None:
        self._report(OrderUpdate(o.order.id, kind, o.order.instrument, self.now, note))

    def _report(self, x) -> None:
        self._reports.append(x)
        wait = self._report_latency
        if self._chance("reorder"):
            wait += self._random.randint(1, max(1, self._bar_us // 2))
        if isinstance(x, OrderUpdate):  # an end is told after the executions before it (the contract)
            wait = max(wait, self._told_at.get(x.order_id, 0) - self.now)
        else:
            self._told_at[x.order_id] = max(self._told_at.get(x.order_id, 0), self.now + wait)
        if wait:
            self._at(self.now + wait, LATER, ("told", x))
        else:
            self._out.append(x)
        if self._chance("duplicate"):
            self._at(self.now + wait + self._random.randint(1, self._bar_us), LATER, ("told", x))
