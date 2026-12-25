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

from .contract import (CALL_TIMEOUT_S, Bar, BarSource, Broker, Capabilities, Execution, Order, OrderUpdate)
from .secrets import Secret

__all__ = ["Rig", "conformance"]


@dataclass
class Rig:
    """A connector on its fake venue. ``received()`` gives every ``Order`` the fake was sent, and ``executed()`` every
    ``Execution`` it made, both as the fake itself saw them. ``instrument``, ``qty`` and ``price`` are what to trade;
    ``secrets`` the values to connect with, which must turn up nowhere. ``patience`` is how long, in the connector's
    time, a market order may take to fill. ``bar`` is the length of the bars, for a connector that has them."""
    broker: object
    received: Callable
    executed: Callable
    instrument: str = "A"
    qty: str = "3"
    price: str = "1.25"
    secrets: dict = field(default_factory=dict)
    patience: float = 5.0
    bar: str = "1min"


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
            return out
        return timed


def conformance(make: Callable) -> list:
    """Run every check, each on a rig of its own from ``make()``. Gives their names; raises ``AssertionError`` with the
    rule that was broken."""
    done = []
    for check in (_contract, _once, _untouched, _executions, _unknown, _cancels, _outcomes, _capabilities, _bars):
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
            assert value not in told, f"the secret {name!r} shows in what the connector says, logs or raises"
        done.append(check.__doc__.partition(".")[0])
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
    got = {o.id: o for o in rig.received()}
    for o in sent:
        assert o.id in got, f"the order {o} never reached the venue"
        for what in ("instrument", "side", "type", "qty", "price", "tif", "reduce_only"):
            a, b = getattr(o, what), getattr(got[o.id], what)
            assert a == b, f"the {what} {a!r} reached the venue as {b!r}: a connector changes nothing"


def _executions(rig, broker) -> None:
    """Every execution is told, whole, with the venue's own words, and again after a new connection."""
    broker.submit(_order(rig))

    def whole(got):
        return sum(Decimal(x.qty) for x in got if isinstance(x, Execution)) >= Decimal(rig.qty)
    got = [x for x in _events(rig, broker, whole) if isinstance(x, Execution)]
    want = {x.exec_id: x for x in rig.executed()}
    assert {x.exec_id: x for x in got} == want, "`poll` gives each execution as the venue made it, none left out"
    if want:
        broker.connect({k: Secret(v) for k, v in rig.secrets.items()}, "paper")
        again = [x for x in broker.poll(0.0) if isinstance(x, Execution)]
        assert all(want.get(x.exec_id) == x for x in again), "an execution told again must be the same, id included"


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
    broker.cancel_all()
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
    if bars:
        known = {b.t_us: b for b in broker.history(rig.instrument, bars[0].t_us, broker.time(), rig.bar)}
        for b in bars:
            assert known.get(b.t_us) == replace(b), f"the history has another bar than the one told: {b}"
