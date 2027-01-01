"""The connector contract (design 0034, §4.2): bars in, orders out, fills back.

A venue is plugged into a run by an object with one or both of two roles, a ``BarSource`` and a ``Broker``. Neither
decides anything (D6): it doesn't change a quantity, a price or a type, doesn't send an order again under another id,
doesn't drop, merge or reorder what the venue says, and never gives a bar that hasn't closed.
``weir.run.testing.conformance`` checks a connector against these rules.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Iterable, Protocol, runtime_checkable

from .secrets import Secret
from .sources import Bar

POSITIONS_LAG_S = 5.0  # how long after an execution `positions` may still be without it
CALL_TIMEOUT_S = 10.0  # every call of a connector gives back, or raises, within this


@dataclass(frozen=True)
class Order:
    """An order as it goes to the venue. ``qty``, ``price`` and ``limit`` are decimal text, to be passed on untouched.

    ``type`` is ``"market"``, ``"limit"`` (at ``price``), ``"stop"`` (at ``price``) or ``"stop_limit"`` (the stop at
    ``price``, the limit at ``limit``). ``tif`` is ``"day"``, ``"opg"`` (the next session's open) or ``"gtc"``.
    ``reduce_only``: it may make a position smaller, never open or flip one. ``link`` names a group in which a fill of
    one order cancels the others at the venue. ``reason`` is Weir's word for the order, and says nothing to a venue."""
    id: str
    instrument: str
    side: str
    qty: str
    type: str = "market"
    price: str | None = None
    tif: str = "day"
    reduce_only: bool = False
    link: str | None = None
    reason: str = ""
    limit: str | None = None


@dataclass(frozen=True)
class Capabilities:
    """What a venue can express. The runner refuses, before a run starts, a strategy that needs more.

    ``linked``: orders where a fill of one cancels the others. ``attached_brackets``: a stop and a target attached to
    the trade itself, which the connector uses for a linked pair. ``amend``: a working order's quantity and price can
    be changed under the same id. ``dead_man``: the venue cancels resting entries when ``heartbeat`` stops coming."""
    order_types: tuple = ("market", "limit", "stop", "stop_limit")
    tifs: tuple = ("day", "opg", "gtc")
    reduce_only: bool = True
    linked: bool = True
    attached_brackets: bool = False
    amend: bool = True
    short: bool = True
    fractional: bool = True
    dead_man: bool = False
    max_id_len: int = 36


@dataclass(frozen=True)
class InstrumentInfo:
    """An instrument's rules at the venue, as decimal text; None where it has none."""
    name: str
    tick: str | None = None
    lot: str | None = None
    min_notional: str | None = None
    shortable: bool = True


@dataclass(frozen=True)
class Execution:
    """One execution, exactly as the venue reports it: a row of design 0031's record. ``exec_id`` is the venue's own,
    and is the same each time the execution is reported."""
    order_id: str
    exec_id: str
    instrument: str
    time_us: int
    side: str
    qty: str
    price: str
    commission: str | None = None
    currency: str = ""


@dataclass(frozen=True)
class OrderUpdate:
    """An order's end without a fill, or before all of it filled. ``kind``: ``cancel``, ``reject`` or ``expire``. It is
    told after every execution of the order: the run takes it as the last word on what filled."""
    order_id: str
    kind: str
    instrument: str
    time_us: int
    note: str = ""


@dataclass(frozen=True)
class Charge:
    """Money the venue charged that isn't an execution's: ``commission``, ``funding``, ``borrow``, ``interest`` or
    ``fee``. A positive ``amount`` is a cost."""
    kind: str
    time_us: int
    amount: str
    instrument: str = ""
    currency: str = ""


@dataclass(frozen=True)
class Notice:
    """What the venue says that isn't an order's fate. ``kind`` is ``disconnected``, ``reconnected`` or a word of the
    connector's own."""
    kind: str
    time_us: int
    detail: str = ""


@dataclass(frozen=True)
class OrderState:
    """An order working at the venue: the order, at the price it has now, and the quantity still to fill."""
    order: Order
    left: str


@dataclass(frozen=True)
class Account:
    """The account as the venue reports it."""
    equity: str
    cash: str
    currency: str = ""


@runtime_checkable
class BarSource(Protocol):
    """Where bars come from. ``poll`` gives the bars that closed since the last call, in any order across instruments,
    waiting up to ``timeout`` seconds for one. ``history`` gives the closed bars of an instrument that start from
    ``start_us`` up to, and not including, ``end_us``. A price that is missing stays missing: nothing is filled in,
    resampled or adjusted."""
    name: str

    def subscribe(self, instruments: list[str], bar: str) -> None: ...
    def poll(self, timeout: float) -> list[Bar]: ...
    def history(self, instrument: str, start_us: int, end_us: int, bar: str) -> Iterable[Bar]: ...
    def close(self) -> None: ...


@runtime_checkable
class Broker(Protocol):
    """Where orders go. Every call gives back or raises within ``CALL_TIMEOUT_S`` (10 seconds). One that can't reach
    the venue raises ``ConnectionError`` or ``TimeoutError``, and the runner tries again; any other error stops the run.

    ``submit`` does nothing for an id the venue already has, whatever became of that order. ``cancel`` and ``amend`` do
    nothing for an order that isn't working any more, and ``amend`` nothing for one the venue hasn't accepted yet: the
    run looks at ``open_orders`` right after, and sends another order if nothing changed. So ``open_orders`` has an
    order once ``submit`` gave back, and what ``amend`` changed once that did. ``amend``'s ``qty`` is what is still to
    fill, never the whole order with what has filled already; None leaves it as it is. ``positions`` has every
    execution within ``POSITIONS_LAG_S`` (5 seconds). After ``connect``, and after a ``reconnected`` notice, ``poll`` reports the executions and outcomes again, also those it
    gave before, since the runner may have died before it wrote them down; it drops the ones it has. ``positions`` is
    signed, and it and ``open_orders`` are the whole account's: with what isn't the run's own, under the ids the venue
    has for it. An object that is a ``BarSource`` too gives its bars and its events from one ``poll``."""
    name: str
    secrets: tuple[str, ...]
    capabilities: Capabilities

    def connect(self, secrets: dict[str, Secret], endpoint: str) -> None: ...
    def instrument(self, name: str) -> InstrumentInfo: ...
    def submit(self, order: Order) -> None: ...
    def cancel(self, order_id: str) -> None: ...
    def amend(self, order_id: str, *, qty: str | None = None, price: str | None = None) -> None: ...
    def poll(self, timeout: float) -> list: ...
    def open_orders(self) -> list[OrderState]: ...
    def positions(self) -> dict[str, Decimal]: ...
    def account(self) -> Account: ...
    def time(self) -> int: ...
    def heartbeat(self, ttl_s: float) -> None: ...
    def close(self) -> None: ...
