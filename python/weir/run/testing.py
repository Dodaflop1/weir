"""The conformance kit (design 0034, D6 and D16): what every connector must pass before a run may trust it.

A connector translates and transports, and decides nothing. ``conformance(make)`` checks that against a venue that is
a fake: never against a real one. ``make`` builds a fresh connector on a fresh fake and gives a ``Rig``.

    from weir.run.testing import Rig, conformance
    conformance(lambda: Rig(broker=MyBroker(url=fake.url), received=fake.orders, executed=fake.executions))
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Callable

from .contract import (CALL_TIMEOUT_S, POSITIONS_LAG_S, Bar, BarSource, Broker, Capabilities, Execution, Notice, Order,
                       OrderUpdate)
from .secrets import Secret, spellings

SLACK_US = 2_000_000  # how far apart the clocks may be: `clock_tolerance`'s default

__all__ = ["Rig", "conformance"]


@dataclass
class Rig:
    """A connector on its fake venue. ``received()`` gives every ``Order`` the fake was sent, and ``executed()`` every
    ``Execution`` it made, both as the fake itself saw them. ``instrument``, ``qty`` and ``price`` are what to trade;
    ``secrets`` the values to connect with, which must turn up nowhere. ``patience`` is how long, in the connector's
    time, a market order may take to fill. ``bar`` is the length of the bars, for a connector that has them. ``cut()``
    makes the fake unreachable and ``mend()`` brings it back; without them that rule isn't checked, and the list says so."""
    broker: object
    received: Callable
    executed: Callable
    instrument: str = "A"
    qty: str = "3"
    price: str = "1.25"
    secrets: dict = field(default_factory=dict)
    patience: float = 5.0
    bar: str = "1min"
    cut: Callable | None = None
    mend: Callable | None = None


class _Seen(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.text: list = []
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        self.text.append(self.format(record))


class _Timed:
    """The connector, each call timed and what it gives remembered."""

    def __init__(self, broker, seen):
        self._broker, self._seen = broker, seen
        self._ended, self._made = set(), set()  # order ids whose end was told, executions told

    def __getattr__(self, name):
        x = getattr(self._broker, name)
        if not callable(x):
            return x

        def timed(*args, **kwargs):
            start = time.monotonic()
            try:
                out = x(*args, **kwargs)
            except Exception as e:
                self._seen.append(f"{type(e).__name__}: {e!r} {e}")
                raise
            finally:
                took = time.monotonic() - start
                assert took < CALL_TIMEOUT_S, f"{name}() took {took:.1f} s: every call ends within {CALL_TIMEOUT_S:g} s"
            self._seen.append(repr(out))
            for e in out if name == "poll" else ():
                if isinstance(e, OrderUpdate):
                    self._ended.add(e.order_id)
                elif isinstance(e, Execution):
                    assert e.order_id not in self._ended or e.exec_id in self._made, (
                        f"the execution {e.exec_id} was told after the end of its order: an order's end comes last")
                    self._made.add(e.exec_id)
            return out
        return timed


def conformance(make: Callable) -> list:
    """Run every check, each on a rig of its own from ``make()``. Gives their names; raises ``AssertionError`` with the
    rule that was broken."""
    done = []
    for check in (_contract, _once, _untouched, _executions, _unknown, _cancels, _outcomes, _capabilities, _bars,
                  _account, _reduces, _lost):
        rig = make()
        seen, log = [], _Seen()
        root, level = logging.getLogger(), logging.getLogger().level
        root.addHandler(log)
        root.setLevel(logging.DEBUG)
        broker = _Timed(rig.broker, seen)
        try:
            broker.connect({k: Secret(v) for k, v in rig.secrets.items()}, "paper")
            check(rig, broker)
            broker.close()
        finally:
            root.removeHandler(log)
            root.setLevel(level)
        told = "\n".join([*seen, *log.text, repr(rig.broker), repr(vars(rig.broker))])
        for name, value in rig.secrets.items():
            assert not any(x in told for x in spellings(value)), f"the secret {name!r} shows in what the connector says, logs or raises"
        said = check.__doc__.partition(".")[0]
        done.append(f"NOT CHECKED, for the rig has no `cut` and `mend`: {said}" if check is _lost and None in (
            rig.cut, rig.mend) else said)
    return done


def _order(rig, n=0, **kw) -> Order:
    return Order(**{"id": f"w0000000000000.{n}", "instrument": rig.instrument, "side": "buy", "qty": rig.qty, **kw})


def _events(rig, broker, enough) -> list:
    """What ``poll`` gives until ``enough(events)``, or until the rig's patience is over."""
    out, start, real = [], broker.time(), time.monotonic()
    while not enough(out) and broker.time() - start < rig.patience * 1e6:
        assert time.monotonic() - real < rig.patience + CALL_TIMEOUT_S, "the connector's time() stands still"
        out += [x for x in broker.poll(0.2) if not isinstance(x, Bar)]
    return out


def _again(rig, broker) -> None:
    broker.connect({k: Secret(v) for k, v in rig.secrets.items()}, "paper")


def _filled(rig, broker, order) -> bool:
    """Send a market order and wait for all of it. False on a fake that fills nothing."""
    broker.submit(order)
    _events(rig, broker, lambda got: sum(Decimal(x.qty) for x in got if isinstance(x, Execution) and x.order_id
                                         == order.id) >= Decimal(order.qty))
    return any(x.order_id == order.id for x in rig.executed())


def _contract(rig, broker) -> None:
    """The connector has every method, and says what the venue can do."""
    assert isinstance(rig.broker, Broker), "the connector lacks a method or an attribute of `weir.run.Broker`"
    caps = broker.capabilities
    assert isinstance(caps, Capabilities), "`capabilities` is a `Capabilities`"
    assert set(caps.order_types) <= {"market", "limit", "stop", "stop_limit"} and "market" in caps.order_types
    assert set(caps.tifs) <= {"day", "opg", "gtc"} and caps.tifs
    assert broker.instrument(rig.instrument).name == rig.instrument, "`instrument(name)` is about another one"
    assert set(rig.secrets) == set(broker.secrets), "the rig gives the secrets the connector names"


def _once(rig, broker) -> None:
    """An order sent twice under one id is one order."""
    order = _order(rig)
    broker.submit(order)
    broker.submit(order)
    _events(rig, broker, lambda got: any(isinstance(x, Execution) for x in got))
    broker.submit(order)
    _again(rig, broker)
    broker.submit(order)
    assert [o.id for o in rig.received()] == [order.id], "`submit` must do nothing for an id the venue already has"


def _untouched(rig, broker) -> None:
    """Quantities, prices, sides and types reach the venue as they were given."""
    sent, types = [], broker.capabilities.order_types
    for n, (typ, side, qty, price) in enumerate([
            ("market", "buy", rig.qty, None), ("market", "sell", rig.qty, None), ("limit", "buy", rig.qty, rig.price),
            ("limit", "sell", rig.qty + ".0", rig.price + "0"), ("stop", "buy", rig.qty, rig.price)]):
        if typ in types:
            sent.append(_order(rig, n, type=typ, side=side, qty=qty, price=price,
                               tif=broker.capabilities.tifs[0] if typ == "market" else "gtc"))
            broker.submit(sent[-1])
    caps = broker.capabilities
    more = []
    if "stop_limit" in types:
        more.append({"type": "stop_limit", "price": rig.price, "limit": rig.price + "1"})
    if caps.reduce_only and "stop" in types:
        more.append({"type": "stop", "side": "sell", "price": "0.01", "reduce_only": True,
                     "link": "w0000000000000" if caps.linked else None})
    for n, kw in enumerate(more, 5):
        sent.append(_order(rig, n, tif="gtc", **kw))
        broker.submit(sent[-1])
    got = {o.id: o for o in rig.received()}
    for o in sent:
        assert o.id in got, f"the order {o} never reached the venue"
        for what in ("instrument", "side", "type", "qty", "price", "limit", "tif", "reduce_only", "link"):
            a, b = getattr(o, what), getattr(got[o.id], what)
            assert a == b, f"the {what} {a!r} reached the venue as {b!r}: a connector changes nothing"


def _executions(rig, broker) -> None:
    """Every execution is told, whole, with the venue's own words, and again after a new connection."""
    before = broker.time()
    broker.submit(_order(rig))

    def whole(got):
        return sum(Decimal(x.qty) for x in got if isinstance(x, Execution)) >= Decimal(rig.qty)
    got = [x for x in _events(rig, broker, whole) if isinstance(x, Execution)]
    want = {x.exec_id: x for x in rig.executed()}
    assert {x.exec_id: x for x in got} == want, "`poll` gives each execution as the venue made it, none left out"
    if want:
        for x in want.values():
            assert before - SLACK_US <= x.time_us <= broker.time() + SLACK_US, (
                "the connector's time() isn't the venue's: an execution was made before it was ordered, or later than now")
        _again(rig, broker)
        again = [x for x in _events(rig, broker, whole) if isinstance(x, Execution)]
        assert all(want.get(x.exec_id) == x for x in again), "an execution told again must be the same, id included"
        assert {x.exec_id for x in again} == set(want), (
            "after `connect` the executions are told again: a run that died may have missed them")


def _unknown(rig, broker) -> None:
    """Cancelling or changing an order that isn't there does nothing."""
    broker.cancel("w1111111111111.0")
    if broker.capabilities.amend:
        broker.amend("w1111111111111.0", qty="1", price=None)
    assert not rig.received()


def _resting(rig, broker, n, **kw) -> Order | None:
    """An order that rests: a buy limit far below any price."""
    if "limit" not in broker.capabilities.order_types:
        return None
    order = _order(rig, n, type="limit", price="0.01", tif="gtc", **kw)
    broker.submit(order)
    return order


def _cancels(rig, broker) -> None:
    """A resting order is listed until it is cancelled."""
    order = _resting(rig, broker, 0)
    listed = {s.order.id: s for s in broker.open_orders()}
    if order is None or not listed:  # a venue without resting orders, or paper
        return
    assert Decimal(listed[order.id].left) == Decimal(order.qty), "`left` is what is still to fill"
    if broker.capabilities.amend:
        broker.amend(order.id, qty="2", price=None)
        assert Decimal({s.order.id: s for s in broker.open_orders()}[order.id].left) == 2
        broker.amend(order.id, qty=None, price="0.02")
        now = {s.order.id: s for s in broker.open_orders()}[order.id]
        assert Decimal(now.order.price) == Decimal("0.02"), "`amend` with a `price` changes the order's price"
        assert Decimal(now.left) == 2, "`amend` without a `qty` leaves the quantity"
    broker.cancel(order.id)
    broker.cancel(order.id)
    got = _events(rig, broker, lambda got: any(isinstance(x, OrderUpdate) for x in got))
    assert [(x.kind, x.order_id) for x in got if isinstance(x, OrderUpdate)] == [("cancel", order.id)], (
        "a cancelled order's end is told once")
    assert not broker.open_orders()


def _outcomes(rig, broker) -> None:
    """Every order's end is told when all are cancelled."""
    orders = [o for o in (_resting(rig, broker, n) for n in range(3)) if o is not None]
    if not orders or not broker.open_orders():
        return
    for o in orders:
        broker.cancel(o.id)
    got = _events(rig, broker, lambda got: len(got) >= len(orders))
    assert {x.order_id for x in got if isinstance(x, OrderUpdate)} == {o.id for o in orders}
    assert not broker.open_orders()


def _capabilities(rig, broker) -> None:
    """The venue takes the orders the capabilities name."""
    caps = broker.capabilities
    for n, typ in enumerate(caps.order_types):
        broker.submit(_order(rig, n, type=typ, tif=caps.tifs[0] if typ == "market" else "gtc",
                             price=None if typ == "market" else "0.01" if typ == "limit" else "100000000",
                             limit="100000001" if typ == "stop_limit" else None))
    refused = [x for x in broker.poll(0.0) if isinstance(x, OrderUpdate) and x.kind == "reject"]
    assert not refused, f"the venue refused {refused[0].order_id}, of a kind its capabilities name" if refused else ""


def _bars(rig, broker) -> None:
    """Bars are told once they have closed, and the history has the same ones."""
    if not isinstance(rig.broker, BarSource):
        return
    from .. import durations
    length = durations.parse(rig.bar)
    broker.subscribe([rig.instrument], rig.bar)
    start, bars = broker.time(), []
    while len(bars) < 3 and broker.time() - start < rig.patience * 1e6:
        for b in broker.poll(0.2):
            if isinstance(b, Bar):
                assert b.t_us + length <= broker.time(), f"{b} was told before it closed"
                bars.append(b)
    assert bars, "no bar came: the fake must give some"
    if bars:
        told = list(broker.history(rig.instrument, bars[0].t_us, broker.time() + 10 * length, rig.bar))
        for b in told:
            assert b.t_us + length <= broker.time(), f"the history has a bar that hasn't closed: {b}"
        known = {b.t_us: b for b in told}
        for b in bars:
            assert known.get(b.t_us) == replace(b), f"the history has another bar than the one told: {b}"


def _account(rig, broker) -> None:
    """The account's equity is a number, and positions have their sign."""
    account = broker.account()
    for what in ("equity", "cash"):
        x = getattr(account, what)
        assert isinstance(x, str) and Decimal(x).is_finite(), f"the account's {what} is {x!r}, which isn't a number"
    if not _filled(rig, broker, _order(rig)):
        return
    _holds(rig, broker, Decimal(rig.qty))
    if broker.capabilities.short:
        _filled(rig, broker, _order(rig, 1, side="sell", qty=str(2 * Decimal(rig.qty))))
        _holds(rig, broker, -Decimal(rig.qty))


def _holds(rig, broker, want) -> None:
    start = broker.time()
    while True:
        got = {i: Decimal(q) for i, q in broker.positions().items() if q}
        if got == ({rig.instrument: want} if want else {}) or broker.time() - start > POSITIONS_LAG_S * 1e6:
            break
        broker.poll(0.2)
    assert got == ({rig.instrument: want} if want else {}), (
        f"`positions` gives {got} after {POSITIONS_LAG_S:g} s, and the executions add up to {want} of {rig.instrument}")


def _reduces(rig, broker) -> None:
    """A reduce-only order opens nothing, also when the position turns or is gone."""
    caps = broker.capabilities
    if not caps.reduce_only or not _filled(rig, broker, _order(rig)):
        return
    stop = None
    if "stop" in caps.order_types:
        stop = _order(rig, 1, type="stop", side="sell", price="0.01", tif="gtc", reduce_only=True)
        broker.submit(stop)
    q = Decimal(rig.qty)
    if caps.short:  # as the run turns a position: one order closes it, the next opens the other side; the stop stays
        broker.submit(_order(rig, 2, side="sell", reduce_only=True))
        _filled(rig, broker, _order(rig, 3, side="sell"))
        _holds(rig, broker, -q)
        _filled(rig, broker, _order(rig, 4, side="buy", qty=str(2 * q)))
        _holds(rig, broker, q)
    if stop is not None:
        broker.cancel(stop.id)
    broker.submit(_order(rig, 5, side="sell", qty=str(2 * q), reduce_only=True))
    _events(rig, broker, lambda got: sum(isinstance(x, (Execution, OrderUpdate)) and x.order_id.endswith(".5")
                                         for x in got) >= 2)
    _holds(rig, broker, Decimal(0))


def _lost(rig, broker) -> None:
    """A venue that can't be reached is an error, never an empty answer."""
    if rig.cut is None or rig.mend is None:
        return
    order = _order(rig)
    rig.cut()
    for name, args in (("submit", (order,)), ("cancel", (order.id,)), ("open_orders", ()), ("positions", ()),
                       ("account", ())):
        try:
            getattr(broker, name)(*args)
        except (ConnectionError, TimeoutError):
            continue
        raise AssertionError(f"{name}() must raise `ConnectionError` or `TimeoutError` while the venue is out of reach")
    try:
        got = broker.poll(0.0)
        assert any(isinstance(x, Notice) and x.kind == "disconnected" for x in got), (
            "poll() must raise `ConnectionError` or `TimeoutError`, or give a `disconnected` notice, while the venue is "
            "out of reach")
    except (ConnectionError, TimeoutError):
        pass
    rig.mend()
    _again(rig, broker)
    broker.submit(order)
    assert [o.id for o in rig.received()] == [order.id], "an order that failed can be sent again, and is one order"
