"""The orders of a run at a broker (design 0034, §3.1 steps 0 and 5, §3.3 and §3.5).

The model decides; this sends. It keeps two sets equal, the orders the latest step wants and the orders at the venue,
by base id, level and quantity. It keeps the *book*, the sum of the run's own executions, and by instrument it asks one
question: does the book hold what the model holds, or part of it? While it does (*in sync*), the model's orders are
sent. Once it doesn't, no order is sent that could open anything, and what the book holds and the model doesn't is
closed. The instrument joins again when both are flat (a portfolio's at the next rebalance).

What an exit, a stop or a target closes is the book's quantity, never the model's. Nothing here reaches the model.

Everything is written down before it is done, so a restart finds what may be at the venue: ``sent``, ``amended``,
``cancel``, ``not_sent``, ``joined`` and ``apart`` in ``events.csv``, and what came back in ``fills.csv``.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal

from .contract import POSITIONS_LAG_S, Charge, Execution, Notice, Order, OrderUpdate
from .errors import BrokerError, Refused
from .feed import call
from .orders import order_id
from .paper import FILL_COLUMNS, decimal_text
from .secrets import redact
from .sources import iso

ZERO = Decimal(0)
SAME = Decimal("1e-9")  # quantities closer than this, relative to the largest held, are one (design 0031, D9)
TELL_US = 3_600_000_000  # how often the clocks are compared
AGAIN_US = 1_000_000  # how long after a call that failed the next one is tried
LAG_US = int(POSITIONS_LAG_S * 1e6)
NEAR_US = 1_000_000  # how exactly a venue's times are compared with each other
ALONE = ("a run needs its instruments to itself on the account. Close or cancel what isn't its own, use another account, "
         "or say `dedicated=False` and accept that the run can't tell its own from the rest")
AGAIN = 3  # how often within one bar a stop or target the venue dropped is placed again


@dataclass
class _Working:
    """An order at the venue, as far as the run knows."""
    order: Order
    left: Decimal            # what is still to fill
    cancelling: bool = False
    since: int = -1          # executions up to this time are out of ``left`` already

    @property
    def base(self) -> str:
        return self.order.id.partition(".")[0]


@dataclass
class _Instrument:
    """What the run knows of one instrument."""
    name: str
    joined: bool = False
    book: Decimal = ZERO
    model: Decimal = ZERO
    most: Decimal = ZERO          # the largest position either has had
    t: int | None = None          # the latest step's time, and when its bar ended
    end: int = 0
    wants: list = field(default_factory=list)  # the orders of the latest step
    rebalancing: bool = False     # a portfolio's: that step is a rebalance
    dropped: dict = field(default_factory=dict)  # base -> how often the venue ended it since that step
    refused: set = field(default_factory=set)    # bases it refused since then
    trouble: tuple = ()           # why an order couldn't be placed, and the side of one that closes
    naked: str = ""               # why the stop couldn't be
    lacking: int | None = None    # when the position was first seen to be short of its stop
    mended: bool = False          # whether the stop was placed again since then
    unknown: int | None = None    # when it was first seen to need a stop whose level nobody gave; 0 once that is said
    less: tuple = ()              # the model's position and the book's, as it was last told that the book holds less
    began: int | None = None      # when the position the book holds began
    queued: bool = False          # an order that opens waits for older ones to be over: it is sent between two steps
    closes: bool = False          # a halt closes it
    guard: Order | None = None    # the last stop sent for the position the book holds
    before: Order | None = None   # the one before that, for when the venue refuses it
    ever: bool = False            # whether it was ever in sync
    aside: bool = False           # whether it was told that it can't be yet
    unplaced: set = field(default_factory=set)  # bases told as not placed since that step
    odd: tuple | None = None      # a difference from a dedicated account that late reports may explain: when it was seen
    fresh: list = field(default_factory=list)  # (base, time, signed quantity) of the executions since that step's bar

    def flat(self, q: Decimal) -> bool:
        return abs(q) <= SAME * self.most

    def since(self) -> list:
        """The executions of the latest step's own orders, on the bar that follows it. A restart may come after them."""
        bases = {o["id"].partition(".")[0] for o in self.wants}
        return [f for f in self.fresh if f[1] >= self.end and f[0] in bases]

    def then(self) -> Decimal:
        """The book as that step found it, which is what the model's position at it compares with."""
        return self.book - sum((q for _, _, q in self.since()), ZERO)


def _sign(q: Decimal) -> int:
    return (q > 0) - (q < 0)


def _side(sign: int) -> str:
    return "buy" if sign > 0 else "sell"


def _text(q: Decimal) -> str:
    return format(q, "f")


def _price(x) -> str | None:
    return None if x is None else decimal_text(x)


class Desk:
    """One run's orders at its broker. ``run`` is the ``Runner``, or whoever halts one: it gives the time and writes
    the events and the executions."""

    def __init__(self, broker, run, fingerprint: int, size=None, portfolio=False, cutoff: int = 0,
                 dedicated: bool = True, halt_on_divergence: bool = False, tolerance: int | None = None,
                 dead_man: int | None = None):
        self.broker, self.run, self.fp = broker, run, fingerprint
        self.size = None if size is None or size.mode != 0.0 else Decimal(decimal_text(abs(size.value)))
        self.point_value = 1.0 if size is None else size.point_value
        self.portfolio, self.cutoff, self.dedicated = portfolio, cutoff, dedicated
        self.halt_on_divergence, self.tolerance, self.dead_man = halt_on_divergence, tolerance, dead_man
        self.book_name = "sim" if broker.name == "sim" else "paper"
        self.instruments: dict = {}
        self.working: dict = {}   # id -> _Working
        self.sent: dict = {}      # id -> Order, everything the run ever sent
        self.done: set = set()    # ids the venue is finished with
        self.unsure: set = set()  # ids sent without an answer
        self.open: dict = {}      # id -> Order, those whose end hasn't been told: each may still fill, or have filled
        self.total: dict = {}     # id -> what it fills in all
        self.absent: dict = {}    # id -> the step, and the time, at which the venue didn't list one of those
        self.unsent: set = set()  # ids that were too late to send
        self.cancelled: set = set()  # ids the run asked to cancel
        self.executions: dict = {}  # exec_id -> what it said
        self.filled: dict = {}      # id -> what has filled of it
        self.most_of: dict = {}     # id -> the most that can have, of an order that was amended
        self.outcomes: set = set()
        self.charges: set = set()
        self.again = False        # a call failed: look at the venue and try once more,
        self.again_at = 0         # not before this time
        self.failed = None        # how it failed, once it was told
        self.watch_at = None      # when to see whether a position still lacks its stop
        self.behind = False       # older bars are still coming: nothing is sent for them
        self.beat = self.told = None
        self.first_equity = self.session_equity = self.session = self.last_equity = None
        self.limits = None        # the run's, for what is really sent and for the venue's equity
        self.stops = False        # the strategy gives its positions stops
        self.unasked = False      # whether it does isn't known, as the record is an older one
        self.doubt = False        # the run's own count of its positions can't be trusted: a halt closes none by itself
        self.cleared = None       # when the last halt was cleared
        self.shut = False         # a halt: nothing that opens is sent
        self.names: set = set()   # the run's instruments, which nothing else may trade on a dedicated account
        self.told_of: set = set()  # the absent orders that were told
        self.closes: dict = {}    # instrument -> its last close, which an order's value is worked out at
        self.unchecked = False    # a loss limit couldn't be read at the venue: nothing that opens is sent
        self.next_end = lambda t, end: end  # when the bar after the one that ended at ``end`` is over

    def of(self, name) -> _Instrument:
        x = self.instruments.get(name)
        if x is None:
            x = self.instruments[name] = _Instrument(name)
        return x

    # --- what the venue says (§3.1, step 0) --------------------------------------------------
    def take(self, events) -> None:
        """Record the broker's events, bring the books up to date, and the orders that follow them."""
        rows, touched, again = [], {}, []
        for e in events:
            if isinstance(e, Execution):
                self._execution(e, rows, touched, again)
            elif isinstance(e, OrderUpdate):
                self._outcome(e, rows, touched, again)
            elif isinstance(e, Charge):
                row = self._row(kind=e.kind, time=iso(e.time_us), instrument=e.instrument, amount=e.amount,
                                currency=e.currency)
                if tuple(row) in self.charges:
                    again.append(e.kind)
                else:
                    self.charges.add(tuple(row))
                    rows.append(row)
            elif isinstance(e, Notice):
                self.run._event("notice", detail=redact(f"{e.kind}{': ' if e.detail else ''}{e.detail}"))
                if e.kind not in ("disconnected", "unreachable"):
                    self.again, self.again_at = True, 0
            else:
                raise BrokerError(f"the connector gave a {type(e).__name__}, which isn't an event")
        self.run._record(rows)
        if again:
            self.run._event("duplicate", detail=f"{len(again)} report{'s' if len(again) > 1 else ''} came again and "
                            f"changed nothing, the first of {again[0]}")
        for x in touched.values():
            if not self.behind:
                self._naked(x)
                self._trouble(x)
                self._orphaned(x)
                self._arrange(x, between=True)
                self._eased(x)

    def _row(self, **cells) -> list:
        return [cells.get(c, self.book_name if c == "book" else "") or "" for c in FILL_COLUMNS]

    def _execution(self, e, rows, touched, again) -> None:
        said = self._read(e, rows)
        if said is None:
            return  # it is halting already, and the book is without it
        before = self.executions.get(e.exec_id)
        if before is not None:
            if before == said:
                again.append(e.exec_id)
                return
            self.run._record(rows)
            rows.clear()
            self._distrust(e, " again with other values")
            return  # it is halting already
        order = self.sent.get(e.order_id)
        rows.append(self._row(kind="fill", time=iso(e.time_us), instrument=e.instrument, order_id=e.order_id,
                              exec_id=e.exec_id, side=e.side, qty=e.qty, price=e.price, commission=e.commission,
                              currency=e.currency, order_type=order.type if order else ""))
        self.executions[e.exec_id] = said
        if order is None:
            self.run._event("unexpected", instrument=e.instrument, detail=f"the execution {e.exec_id} is of no order "
                            "of this run, so its book doesn't count it")
            return
        x = self.of(order.instrument)
        self._fill(x, e.order_id, said)
        touched[x.name] = x
        if self.filled[e.order_id] > self.most_of.get(e.order_id, Decimal(order.qty)) * (1 + SAME):
            self.run._record(rows)
            rows.clear()
            self._distrust(e, f", which makes {_text(self.filled[e.order_id])} of the order {e.order_id} for "
                              f"{order.qty}")

    def _read(self, e, rows) -> tuple | None:
        """What an execution says, if it can be true, else None: a quantity and a price that are numbers, of the order
        it names."""
        try:
            qty, price = Decimal(e.qty), Decimal(e.price)
            fee = None if not e.commission else Decimal(e.commission)
            fine = qty.is_finite() and price.is_finite() and qty > 0 and (fee is None or fee.is_finite())
        except (ArithmeticError, TypeError, ValueError):
            fine = False
        order = self.sent.get(e.order_id)
        if not fine or order is not None and (order.side != e.side or order.instrument != e.instrument):
            self.run._record(rows)
            rows.clear()
            self._distrust(e, f": {e.side} {e.qty} of {e.instrument} at {e.price}, which can't be of the order "
                              f"{e.order_id}")
            return None
        return (e.order_id, e.instrument, int(e.time_us), e.side, qty, price, fee, e.currency or "")

    def _distrust(self, e, why) -> None:
        self.run._halt("executions", f"executions: the venue reported {e.exec_id}{why}, so the book can't be trusted",
                       None)

    def _fill(self, x, oid, said) -> None:
        q = said[4]
        signed = q if said[3] == "buy" else -q
        side = _sign(ZERO if x.flat(x.book) else x.book)
        x.book += signed
        if _sign(ZERO if x.flat(x.book) else x.book) != side:
            x.began = said[2]
        self.filled[oid] = self.filled.get(oid, ZERO) + q
        x.fresh.append((oid.partition(".")[0], said[2], signed))
        x.most = max(x.most, abs(x.book))
        if x.guard is not None and (x.flat(x.book) or (x.guard.side == "sell") != (x.book > 0)):
            x.guard = x.before = None  # it was of a position that is over
        self.unsure.discard(oid)
        w = self.working.get(oid)
        if w is not None and said[2] > w.since:
            w.left -= q
            if w.left <= 0:
                self._over(oid)
        elif w is None and self.filled[oid] >= self.total.get(oid, ZERO) * (1 - SAME):
            self._over(oid)

    def _over(self, oid) -> None:
        """The venue is finished with an order, and everything it did is told."""
        self.done.add(oid)
        self.unsure.discard(oid)
        for of in (self.working, self.open, self.absent):
            of.pop(oid, None)

    def _outcome(self, e, rows, touched, again) -> None:
        if (e.kind, e.order_id) in self.outcomes:
            again.append(e.order_id)
            return
        if e.kind not in ("cancel", "reject", "expire"):
            raise BrokerError(f"the connector gave an order the end {e.kind!r}")
        self.outcomes.add((e.kind, e.order_id))
        order = self.sent.get(e.order_id)
        rows.append(self._row(kind=e.kind, time=iso(e.time_us), instrument=e.instrument, order_id=e.order_id,
                              order_type=order.type if order else "", note=redact(e.note)))
        w = self.working.get(e.order_id)
        self._over(e.order_id)
        if order is None:
            return
        x = self.of(order.instrument)
        touched[x.name] = x
        base = e.order_id.partition(".")[0]
        if order.reduce_only and (x.flat(x.book) or _side(_sign(x.book)) == order.side):
            return  # it was of a position that is over, and says nothing of the one there is
        stop = order.type == "stop" and order.reduce_only
        current = x.guard is not None and x.guard.id == e.order_id  # else it was of a position that is over
        if e.kind == "reject":
            x.refused.add(base)
            why = f"the venue refused the {order.reason} order {e.order_id}"
            if current and x.before is not None:
                x.guard = x.before
        elif e.order_id not in self.cancelled:
            x.dropped[base] = x.dropped.get(base, 0) + 1
            why = f"the venue ended the {order.reason} order {e.order_id} ({e.kind})"
            if stop and x.dropped[base] <= AGAIN or not stop and (
                    order.type != "market" and order.reduce_only  # a target is placed again
                    or not order.reduce_only and w is not None and w.left < Decimal(order.qty)):  # a part of it is held
                return
        else:
            return
        if stop and current:
            x.naked = why + ("" if e.kind == "reject" else f", {x.dropped[base]} times in one bar")
        elif not stop:
            x.trouble = why, order.side if order.reduce_only else ""

    def _trouble(self, x) -> None:
        """An order couldn't be placed: the instrument leaves sync, unless nothing was left for it to do."""
        if not x.trouble:
            return
        (why, side), x.trouble = x.trouble, ()
        if x.joined and not (side and (x.flat(x.book) or _side(_sign(x.book)) == side)):
            self._leave(x, why)

    def _naked(self, x) -> None:
        """The venue doesn't take the stop of a position: the run halts and closes it. A position that is already over
        there, whose report is on its way, needs none."""
        why = self._bared(x)
        if why:
            self.run._halt("unprotected", f"unprotected: {why}, so {_text(x.book)} of {x.name} would be held without a "
                           "stop, and is closed", x.t, flatten=frozenset([x.name]))

    def _bared(self, x) -> str:
        """Why a position lacks its stop, or a part of it, once that is told. The question is always the same: do the
        stops the venue lists cover the position? What is on its way explains a gap for ``LAG_US``, and no longer. Then
        the stop is placed again, and if that can't be done either, the position is bare."""
        if x.flat(x.book) or not (x.naked or not self.behind and self._short(x)):
            x.naked, x.lacking, x.mended = "", None, False
            self._levelless(x)
            return ""
        now = self.run._time()
        x.lacking = now if x.lacking is None else x.lacking
        late = now - x.lacking >= LAG_US
        if not x.naked and not late:
            self._watch(x.lacking + LAG_US)
            return ""
        try:
            q, needs = self._needs(x)
            if x.naked and not late and self._moving(x):  # what the venue says may be of a moment ago
                self._watch(now + AGAIN_US)
                return ""
            if needs <= (ZERO if x.naked else self._there(x)) + SAME * x.most:  # what filled is told soon
                x.naked = ""
                self._watch(now + LAG_US)
                return ""
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
            return ""
        why = x.naked
        if not why:
            if self._unclear(x, q):
                return ""
            first, x.mended = not x.mended, True
            self._recount(x)
            self._arrange(x, between=True)
            try:
                self.refresh()
            except (ConnectionError, TimeoutError) as e:
                self._failed(e)
            there = self._there(x)
            if there >= abs(x.book) - SAME * x.most:
                x.lacking, x.mended = None, False  # a new gap has its own time
                return ""
            if self.again:
                return ""
            if first and self._doubts(x):  # one just sent that isn't listed may have filled at once
                self._watch(now + LAG_US)
                return ""
            why = f"the venue lists a stop for {_text(there)} of it alone" if there else "the venue doesn't list one"
        x.naked = ""
        self.run._warn(f"W0985: {_text(x.book)} of {x.name} is without its stop: {why}")
        self.run._event("unprotected", x.t, x.name, f"{_text(x.book)} of {x.name} IS WITHOUT ITS STOP: {why}")
        return why

    def _unkept(self, x) -> bool:
        """Whether a strategy that gives stops never gave this position's, and nothing else is about to close it: its
        entry filled as the run halted. One the strategy holds without a stop, by its latest step, has none to miss."""
        side = _sign(ZERO if x.flat(x.book) else x.book)
        if not side or not self.stops or x.guard is not None:
            return False
        away = [o for o in x.wants if o["side"] == _side(-side)]
        return not any(o["type"] == "stop" and o["reason"] != "entry" for o in away) and (
            _sign(x.model) != side or any(o["type"] == "market" for o in away)) and not any(
            o.instrument == x.name and o.type == "market" and o.reduce_only and i not in self.cancelled
            and i not in self.unsure for i, o in self.open.items())

    def _close_unkept(self, x) -> None:
        x.closes, x.refused, x.dropped = True, set(), {}
        self.run._event("flatten", None, x.name)
        self.run._event("unprotected", x.t, x.name, f"{_text(x.book)} of {x.name} HAS NO STOP YET: its entry filled as "
                        "the run halted, so it is closed")

    def _orphaned(self, x) -> None:
        """A position that an entry opened before the last halt was cleared, told only now: it is closed as that halt
        would have."""
        if self.cleared is not None and not self.doubt and not x.closes and x.began is not None and (
                x.began < self.cleared) and self._unkept(x):
            self._close_unkept(x)
            if x.joined:
                self._leave(x, "its entry filled as the run halted")

    def _eased(self, x) -> None:
        """A gap that was closed before its time was up is over: a new one has its own."""
        if x.closes and not self.shut and x.flat(x.book):
            x.closes = False  # what a halt left is closed
        if not x.naked and not x.mended and self._there(x) >= abs(x.book) - SAME * x.most:
            x.lacking = None

    def _levelless(self, x) -> None:
        """A strategy that gives stops may be over with a position before it gave this one's, and the order that closes
        it may wait. Nobody knows a level for a stop, so that is only said. On the bar an entry fills on that is as it
        should be: its stop comes with the next step."""
        if self.behind:
            return
        side = _sign(ZERO if x.flat(x.book) else x.book)
        if not side or not self.stops or x.t is None or x.guard is not None or (
                x.flat(x.then()) or _sign(x.then()) != side) or _sign(x.model) == side and not any(
                o.type == "market" and o.reduce_only for o in self._wanted(x)):
            x.unknown = None
            return
        if x.unknown == 0:
            return
        now = self.run._time()
        x.unknown = now if x.unknown is None else x.unknown
        if now - x.unknown < LAG_US:
            self._watch(x.unknown + LAG_US)
            return
        try:
            if self._needs(x)[1] <= SAME * x.most:  # it is closed, which is told soon
                self._watch(now + LAG_US)
                return
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
            return
        x.unknown = 0
        closing = any(o.instrument == x.name and o.type == "market" and o.reduce_only for o in self.open.values())
        why = "the strategy gave none before it was to be closed, and " + (
            "the order that closes it hasn't filled yet" if closing else
            "no order that closes it is at the venue: one is sent at the next bar")
        self.run._warn(f"W0985: {_text(x.book)} of {x.name} has no stop: {why}")
        self.run._event("unprotected", x.t, x.name, f"{_text(x.book)} of {x.name} HAS NO STOP: {why}")

    def _watch(self, at) -> None:
        self.watch_at = at if self.watch_at is None else min(at, self.watch_at)

    def due(self) -> int | None:
        """When the desk has to look again, if nothing comes before."""
        return None if self.behind or self.again else self.watch_at

    def _guarding(self, x) -> list:
        """The ids of its stops that may be at the venue, of the side that closes the position."""
        return [i for i, o in self.open.items() if o.instrument == x.name and o.type == "stop" and o.reduce_only
                and i not in self.cancelled and i not in self.unsure and (o.side == "sell") == (x.book > 0)]

    def _there(self, x) -> Decimal:
        """How much of the position the stops at the venue close, by its own list."""
        return sum((self.working[i].left for i in self._guarding(x) if i in self.working), ZERO)

    def _short(self, x) -> bool:
        """Whether the position should have a stop, and the venue's don't cover it."""
        return self.stops and x.t is not None and self._there(x) < abs(x.book) - SAME * x.most and any(
            o.type == "stop" and o.reduce_only for o in self._wanted(x))

    def _needs(self, x) -> tuple:
        """The venue's position, and how much of the book is still held there: a stop may have filled, and its report be
        on the way. The run's latest executions may not be in it yet."""
        now, side = call("time", self.broker.time), _sign(x.book)
        q = call("positions", self.broker.positions).get(x.name, ZERO)
        late = sum((n * side for at, n in self._own(x) if at >= now - LAG_US and n * side > 0), ZERO)
        return q, min(abs(x.book), max(q * side, ZERO) + late)

    def _doubts(self, x) -> list:
        """Its stops that may have filled without a word: the venue doesn't list them, or lists less than is left."""
        return [i for i in self._guarding(x) if i not in self.working or self._untold(self.working[i]) > 0]

    def _unclear(self, x, q) -> bool:
        """Beside other positions on the account, a stop that filled can't be told from one that is gone. It isn't put
        back, since it could close what others hold. That is told once."""
        doubts = self._doubts(x)
        if self.dedicated or not doubts or abs(q - x.book) <= SAME * max(x.most, abs(q)):
            return False
        for i in doubts:
            if i not in self.told_of:
                self._tell_untold(x, i, q)
                self.run._warn(f"W0985: {_text(x.book)} of {x.name} may be without its stop: the venue doesn't say how "
                               f"the stop order {i} ended")
        return True

    def _recount(self, x) -> None:
        """The venue still holds the position, so what it doesn't list of a stop didn't fill: it is gone, or an
        amendment was lost."""
        for i in self._doubts(x):
            if i in self.working:
                self.total[i] = self.filled.get(i, ZERO) + self.working[i].left
            else:
                self._over(i)

    # --- a step (§3.1, steps 5 and 7) ----------------------------------------------------------
    def step(self, t: int, ends: dict, orders: list, models: dict, rebalancing: bool = False) -> None:
        """Take what the model wants after the step at ``t``: ``orders``, as ``book.py`` lists them, and its positions
        (``models``), of the instruments whose bars ended at ``ends``."""
        for x in self.instruments.values() if self.portfolio else ():
            if x.name not in ends:  # no bar, so the model drops its order
                x.wants, x.rebalancing = [], False
        for name, position in models.items():
            x = self.of(name)
            x.model = Decimal(decimal_text(position)) if position else ZERO
            x.most = max(x.most, abs(x.model))
            if name in ends:
                x.t, x.end, x.wants, x.rebalancing = t, ends[name], [], rebalancing
                x.dropped, x.refused, x.unplaced, x.queued = {}, set(), set(), False
                x.fresh = [f for f in x.fresh if f[1] >= x.end]
        for o in orders:
            self.of(o["instrument"]).wants.append(o)
            self.stops |= o["type"] == "stop" and o["reason"] != "entry"

    def let_go(self) -> None:
        """After a halt is cleared: the step it halted at is over, so what it wanted to open is not sent."""
        for x in self.instruments.values():
            x.rebalancing = False
            for o in x.wants:
                o["waiting"] = o.get("waiting") or o["reason"] in ("entry", "rebalance")

    def settle(self) -> None:
        """Send what the latest step wants, and cancel the rest. Called again after a call that failed: what was done
        isn't done twice."""
        self.again = False
        self._check_equity()
        try:
            self._forget()
            if self.dedicated:
                self._compare()
            for x in list(self.instruments.values()):
                if x.t is not None:
                    self._judge(x)
            todo = [x for x in self.instruments.values() if x.t is not None]
            # what makes positions smaller goes first
            for x in sorted(todo, key=self._opens):
                self._arrange(x, between=bool(x.since()))
                self._eased(x)
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)

    @staticmethod
    def _opens(x) -> bool:
        """Whether the latest step makes the position of ``x`` larger, or turns it."""
        return any(o["reason"] == "entry" or o["reason"] == "rebalance" and (
            x.model == 0 or (o["side"] == "buy") == (x.model > 0)) for o in x.wants)

    def _check_equity(self) -> None:
        """The venue's own equity against the loss limits. While it can't be read, nothing that opens is sent."""
        limits, self.unchecked = self.limits, False
        if limits is None or not (limits.max_loss or limits.max_session_loss):
            return
        t = max((x.t for x in self.instruments.values() if x.t is not None), default=None)
        if t is None:
            return
        self.unchecked = True
        trip = self.equity(self.run._sessions.of(t), limits)
        if trip is not None:
            self.run._halt(trip[0], f"{trip[2]} (read from the venue)", flatten=True)

    def retry(self) -> None:
        """After a call that failed, or a reconnection: ask the venue what it has, then settle."""
        self.again = False
        try:
            self.refresh()
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
            return
        self.failed = None
        self.settle()

    def _own(self, x) -> list:
        """The run's own executions of an instrument: ``(time, signed quantity)``."""
        return [(said[2], said[4] if said[3] == "buy" else -said[4]) for said in self.executions.values()
                if said[0] in self.sent and self.sent[said[0]].instrument == x.name]

    def _moving(self, x) -> bool:
        """Whether the position changed so lately that the venue's ``positions`` may not have it yet, or an order that
        closes it is at the venue and may have filled."""
        now = call("time", self.broker.time)
        return any(at > now - LAG_US for at, _ in self._own(x)) or any(
            o.reduce_only and o.type == "market" and i not in self.unsure for i, o in self.open.items()
            if o.instrument == x.name)

    def _forget(self) -> None:
        """An order the venue doesn't list, and whose end wasn't told, may have filled: nothing opens while it may. If a
        step later the venue's position is the book, it did nothing that isn't told, and is over."""
        if any(i in self.unsure or i in self.cancelled for i in self.open) or self.stops and any(
                not x.flat(x.book) for x in self.instruments.values()):
            self.refresh()  # one sent, or a cancel, still without an answer; or a stop, to see that it is there
        now = call("time", self.broker.time) if self.absent else 0
        old = [i for i, (t, at) in self.absent.items()
               if t != self.of(self.open[i].instrument).t and now - at > LAG_US]
        if not old:
            return
        there = call("positions", self.broker.positions)
        for i in old:
            x = self.of(self.open[i].instrument)
            q = there.get(x.name, ZERO)
            if abs(q - x.book) <= SAME * max(x.most, abs(q)):
                self._over(i)
            elif i not in self.told_of:
                self._tell_untold(x, i, q)

    def _tell_untold(self, x, i, q) -> None:
        self.told_of.add(i)
        o = self.open[i]
        what = "THE STOP MAY HAVE FILLED, AND ISN'T PUT BACK" if o.type == "stop" and o.reduce_only else (
            "THE ORDER MAY HAVE FILLED" if o.reduce_only else f"NOTHING NEW IS OPENED IN {x.name}")
        self.run._event("untold", x.t, x.name, f"{what}, until the venue says how the {o.reason} order {i} ended, "
                        f"which it doesn't list {'in full' if i in self.working else 'any more'}. It holds {_text(q)} of "
                        f"{x.name}, and by this record the run holds {_text(x.book)}. With other positions on the "
                        "account the run can't tell")

    def _failed(self, e) -> None:
        if str(e) != self.failed:  # told once, however often it is tried
            self.run._event("notice", detail=redact(f"unreachable: {e}"))
        self.failed = str(e)
        self.again, self.again_at = True, self.run._time() + AGAIN_US

    def refresh(self) -> None:
        """The orders at the venue, asked for."""
        states = {s.order.id: s for s in call("open_orders", self.broker.open_orders)}
        now = call("time", self.broker.time)
        for oid in [i for i in self.working if i not in states]:
            del self.working[oid]  # its end is still to be told, or was lost
        self.absent = {i: self.absent.get(i, (self.of(o.instrument).t, now)) for i, o in self.open.items()
                       if i not in states}
        for oid, s in states.items():
            if oid in self.sent and oid not in self.done:
                order = self.sent[oid] = self.open[oid] = replace(self.sent[oid], price=s.order.price)  # an amendment may be lost
                self.working[oid] = _Working(order, Decimal(s.left), oid in self.cancelled, now)
                self.unsure.discard(oid)
        for oid in [i for i, w in self.working.items() if w.cancelling]:
            call("cancel", self.broker.cancel, oid)

    def _mine(self, x) -> list:
        return [w for w in self.working.values() if w.order.instrument == x.name]

    def _pending(self, x) -> list:
        """The ids of its orders that may still fill, or may have."""
        return [i for i, o in self.open.items() if o.instrument == x.name]

    def _agree(self, x) -> bool:
        """§3.5: both flat, or the book has the model's side and no more than it."""
        book = x.then()
        if x.flat(book):
            return x.flat(x.model)
        return _sign(book) == _sign(x.model) and abs(book) <= abs(x.model) + SAME * x.most

    def _judge(self, x) -> None:
        """Whether an instrument is still in sync at a step, or may join."""
        self._naked(x)
        self._trouble(x)
        if x.joined:
            if not self._agree(x) and not (self.portfolio and x.rebalancing):
                self._leave(x, "")
            self._tell_less(x)
        elif not self.portfolio and x.flat(x.model) and x.flat(x.book) and not self._mine(x) and not any(
                not self.open[i].reduce_only for i in self._pending(x)) and not any(
                o["reason"] == "entry" for o in x.wants):
            self._join(x, "the model and the book are flat")
        if not x.joined and not x.ever and not x.aside and (x.wants or not x.flat(x.model)):
            x.aside = True
            self.run._event("waiting", x.t, x.name, "NOTHING IS SENT YET: the strategy isn't flat as the run begins. "
                            "Its orders go out " + ("from its next rebalance on" if self.portfolio else "once it has "
                            "no position and no entry waiting; one that never is never trades here"))

    def _tell_less(self, x) -> None:
        """A book that holds a part of what the model holds stays in sync, and is told."""
        book = x.then()
        if not x.joined or x.rebalancing or abs(x.model) - abs(book) <= SAME * x.most:
            x.less = ()
        elif x.less != (x.model, book):
            x.less = x.model, book
            self.run._event("partial", x.t, x.name, f"the model holds {_text(x.model)} and the book {_text(book)}")

    def _join(self, x, why) -> None:
        if not x.joined:
            x.joined = x.ever = True
            self.run._event("joined", x.t, x.name, why)

    def _leave(self, x, why) -> None:
        x.joined = False
        what = f"the model holds {_text(x.model)} and the book {_text(x.book)}" + (f"; {why}" if why else "")
        self.run._event("apart", x.t, x.name, what)
        if self.halt_on_divergence:
            self.run._halt("divergence", f"divergence: {x.name}: {what}", x.t)

    def _compare(self) -> None:
        """With an account of the run's own, the venue's positions must be the book. A difference that the run's own
        orders can make, whose reports are on their way, may stay for a step; any other halts the run."""
        start = call("time", self.broker.time)
        there = call("positions", self.broker.positions)
        end = call("time", self.broker.time)
        for name in sorted(self.names):
            x, q = self.of(name), there.get(name, ZERO)
            if self._odd(x, start):
                return
            if not self._explained(x, q, start):
                self._stranger(x, q, x.book)
                return
            if abs(q - x.book) > SAME * max(x.most, abs(q)):
                x.odd = x.odd or (x.t, start, end, q)

    def _explained(self, x, q, now) -> bool:
        """Whether the venue's position can be the book: with what the run's own orders may have filled since, and
        without the latest executions, which the venue's positions may not have yet."""
        low = high = x.book
        for i in self._pending(x):
            left = max(self.total[i] - self.filled.get(i, ZERO), ZERO)
            low, high = (low, high + left) if self.open[i].side == "buy" else (low - left, high)
        for at, n in self._own(x):
            if at >= now - LAG_US:
                low, high = low - max(n, ZERO), high - min(n, ZERO)
        near = SAME * max(x.most, abs(q))
        return low - near <= q <= high + near

    def alone(self) -> None:
        """Refuse to start beside anything else in the run's instruments: a venue's positions and reduce-only orders are
        the whole account's, so neither could be told from the run's own."""
        now = call("time", self.broker.time)
        there = call("positions", self.broker.positions)
        for name in sorted(self.names):
            x, q = self.of(name), there.get(name, ZERO)
            if not self._explained(x, q, now):
                raise Refused(f"the account holds {_text(q)} of {name}, and this run {_text(x.book)}: {ALONE}")
        for s in call("open_orders", self.broker.open_orders):
            if s.order.instrument in self.names and s.order.id not in self.sent:
                raise Refused(f"the account has the order {s.order.id} in {s.order.instrument}, which isn't this run's: "
                              f"{ALONE}")

    def _odd(self, x, now) -> bool:
        """Whether a difference that a late report could have explained was none of the run's: a step later, what the
        venue held is still not what the executions told by now add up to at that moment."""
        if x.odd is None or x.odd[0] == x.t or now - x.odd[1] < (x.end - x.t) // 2:  # one seen just before a step
            return False                                                            # waits for the next one
        (_, start, end, q), x.odd = x.odd, None
        fills = self._own(x)
        held = sum((n for at, n in fills if at < start - LAG_US), ZERO)
        could = {held}
        for at, n in fills:  # one from just then may be in what the venue said, or not, in whatever order they are told
            if start - LAG_US <= at <= end + NEAR_US and len(could) < 4096:
                held += n
                could |= {h + n for h in could}
        if any(abs(q - h) <= SAME * max(x.most, abs(q)) for h in could):
            return False
        self._stranger(x, q, held)
        return True

    def _stranger(self, x, q, held) -> None:
        self.run._halt("divergence", f"divergence: the account holds {_text(q)} of {x.name} and this run's book "
                       f"{_text(held)}, so something else trades on it", x.t)

    # --- what should be at the venue -----------------------------------------------------------
    def _wanted(self, x) -> list:
        """The orders that should be working for ``x`` now, as ``Order``s whose id is this bar's first send."""
        flat, held = x.flat(x.book), _sign(x.book)
        if x.closes:
            return [] if flat else [self._sync(x, abs(x.book)), *self._kept(x)]
        if self.portfolio:
            return self._portfolio(x)
        opening, closing, resting = [], [], []
        ends = over = False  # the model's position ends at the next open; and some of it can, by its volume cap
        for o in x.wants:
            if o["side"] is None:  # a market-on-close, already over
                continue
            side = 1 if o["side"] == "buy" else -1
            most = o["more"].get("max_qty")
            most = Decimal("Infinity") if most is None or most == math.inf else Decimal(decimal_text(most))
            market, against = o["type"] == "market", not flat and side != held
            over |= market and most > 0
            if o["reason"] == "entry":
                first = self.sent.get(o["id"])
                if first is not None and first.reduce_only:  # what a reversal closed is out of the same volume, also
                    most = max(most - self.filled.get(o["id"], ZERO), ZERO)  # once the book is flat
                if market and against:  # a reversal: one order closes the position, another opens the new one
                    ends = True
                    was = self.sent.get(o["id"])
                    if was is not None and not was.reduce_only:
                        opening.append(was)  # an earlier version sent both as one
                        continue
                    q = min(abs(x.book), most)
                    most -= q
                    if q > 0:
                        closing.append(self._order(o, x, side, q, reduce_only=True))
                if o.get("waiting") or not x.joined or not self._may(x, side):  # waiting: its cost is too old, or its
                    continue                                                    # step is over
                if market:
                    q = self.size - (ZERO if against else abs(x.book))  # what an older entry filled late counts
                elif x.flat(x.model) and flat:  # a resting entry fills only while flat
                    q = self.size
                else:
                    continue
                if min(q, most) > 0:
                    opening.append(replace(self._order(o, x, side, min(q, most)), id=self._second(o["id"], against)))
            elif market:
                ends = True
                if against and most > 0:
                    closing.append(self._order(o, x, side, min(abs(x.book), most), reduce_only=True))
            elif o["type"] in ("stop", "limit") and against:
                resting.append(self._order(o, x, side, abs(x.book), reduce_only=True))
        if len(resting) == 1:  # nothing to link it to
            resting = [replace(resting[0], link=None)]
        if not x.joined and not flat:
            keeps = ZERO if over or _sign(x.model) != held else min(abs(x.model), abs(x.book))
            if keeps == 0:
                resting = []
            if not any(self._sendable(x, o) for o in closing) and abs(x.book) - keeps > SAME * x.most:
                closing = [self._sync(x, abs(x.book) - keeps)]
        if not flat and (ends or _sign(x.model) != held) and not any(o.type == "stop" for o in resting):
            resting += self._kept(x)
        return closing + resting + opening

    def _second(self, oid, against=False) -> str:
        """The id of the order that opens: the next one after that of the order that closes, if there is one."""
        was = self.sent.get(oid)
        return f"{oid}.1" if against or was is not None and was.reduce_only else oid

    def _half_sent(self, x) -> bool:
        """Whether a run that died, or lost the venue, had sent the order that closes a portfolio's position, and not
        the one that opens the other side."""
        base = order_id(self.fp, x.t, x.name, "rebalance")
        was, second = self.sent.get(base), f"{base}.1"
        return was is not None and was.reduce_only and (second not in self.sent or second in self.unsure)

    def _kept(self, x) -> list:
        """The last stop of the position. It stays until that is closed: being reduce-only, it can't open anything."""
        if x.guard is None:
            return []
        base, n = x.guard.id.split(".")[:2]
        return [replace(x.guard, id=f"{base}.{n}", qty=_text(abs(x.book)), link=None)]

    def _ended(self, x, wanted) -> bool:
        """Whether the order that was to close the position is over, and a position is left: an entry filled on after
        it, or the venue ended it."""
        capped = {o["id"] for o in x.wants if o["more"].get("max_qty") not in (None, float("inf"))}
        return not x.flat(x.book) and any(
            o.type == "market" and o.reduce_only and o.reason != "sync" and o.id in self.done and o.id not in capped
            for o in wanted)

    def _may(self, x, side) -> bool:
        """Whether the venue lets this instrument be sold short, where that is what the order would do."""
        if side > 0 or self.broker.capabilities.short:
            return True
        if x.joined and not x.trouble:
            self._leave(x, "the venue doesn't take short sales")
        return False

    def _portfolio(self, x) -> list:
        flat, held = x.flat(x.book), _sign(x.book)
        o = next((o for o in x.wants if not o.get("waiting")), None)
        if o is not None and o["reason"] == "liquidation":
            return [] if flat else [self._order(o, x, -held, abs(x.book), reduce_only=True)]
        if x.rebalancing:
            base = order_id(self.fp, x.t, x.name, "rebalance")
            if self._half_sent(x) and f"{base}.1" in self.sent:  # as they were written down, to the last digit
                return [self.sent[base], self.sent[f"{base}.1"]]
            q = ZERO if o is None else Decimal(decimal_text(o["qty"])) * (1 if o["side"] == "buy" else -1)
            if not (x.joined and abs(x.book - x.model) <= SAME * x.most):
                if x.joined and not q:
                    return []
                q = x.model + q - x.book
            if abs(q) <= SAME * x.most:
                return []
            order = Order(base, x.name, _side(_sign(q)), _text(abs(q)), "market", tif=self.run._tif(x.t),
                          reason="rebalance")
            if flat or _sign(q) == held:
                return [replace(order, id=self._second(base))]
            rest = abs(q) - abs(x.book)  # what turns the position is an order of its own
            if rest <= SAME * x.most:  # to the last digit what the model sells
                return [replace(order, reduce_only=rest <= 0)]
            return [replace(order, qty=_text(abs(x.book)), reduce_only=True),
                    replace(order, id=self._second(base, True), qty=_text(rest))]
        if not x.joined and not flat:
            keeps = min(abs(x.model), abs(x.book)) if _sign(x.model) == held else ZERO
            if abs(x.book) - keeps > SAME * x.most:
                return [self._sync(x, abs(x.book) - keeps)]
        return []

    def _order(self, o, x, side, q, reduce_only=False) -> Order:
        typ = o["type"]
        return Order(o["id"], x.name, _side(side), _text(q), typ, _price(o["price"]),
                     self.run._tif(x.t) if typ == "market" else "gtc", reduce_only,
                     o["link"] if reduce_only and typ != "market" else None, o["reason"], _price(o["limit"]))

    def _sync(self, x, q) -> Order:
        return Order(order_id(self.fp, x.t, x.name, "sync"), x.name, _side(-_sign(x.book)), _text(q), "market",
                     tif=self.run._tif(x.t), reduce_only=True, reason="sync")

    def _sendable(self, x, order) -> bool:
        """Whether a market order is working, or may still be sent."""
        return order.id in self.working or (order.id not in self.sent or order.id in self.unsure) and self._in_time(x)

    def _in_time(self, x) -> bool:
        return self.run._time() <= x.end + self.cutoff

    # --- making it so --------------------------------------------------------------------------
    def _arrange(self, x, between: bool = False) -> None:
        """Bring the venue's orders for ``x`` to what is wanted. ``between``: an event came between two steps. The
        entries are then left as they are, but a flat book has nothing resting."""
        if x.t is None:
            return
        try:
            if between and x.rebalancing and not x.queued and not self._half_sent(x):
                return
            all_ = self._wanted(x)
            if x.joined and not self.portfolio and self._ended(x, all_):
                self._leave(x, "the order that was to close it is over")
                all_ = self._wanted(x)
            wanted = self._timely(x, all_)
            if self.shut:
                wanted = [o for o in wanted if o.reduce_only]
            keys = {(o.id.partition(".")[0], o.reduce_only): o for o in wanted}
            closing = any(o.type == "market" and o.reduce_only for o in wanted)
            for w in self._mine(x):
                o = w.order
                if w.cancelling:
                    continue
                if not o.reduce_only and (self.shut or self.unchecked and o.type != "market"):
                    self._cancel(w)  # an entry that rests, while a loss limit can't be checked; any, as the run halts
                elif (w.base, o.reduce_only) in keys:
                    continue
                elif closing and o.reduce_only and o.type == "limit" and not x.flat(x.book):
                    continue  # as the stop does, until the position is closed
                elif o.reason == "sync" and any(n.reason == "sync" for n in wanted):
                    keys = {k: n for k, n in keys.items() if n.reason != "sync"}  # one at a time
                elif not self._stays(x, w, between):
                    self._cancel(w)
            for (base, reduces), o in keys.items():
                if between and not reduces and not x.queued and o.type != "market":  # those are sent once anyway
                    continue
                w = next((w for w in self._mine(x) if (w.base, w.order.reduce_only) == (base, reduces)
                          and not w.cancelling), None)
                if w is None and o.type == "stop" and o.reduce_only and any(
                        i not in self.working for i in self._doubts(x)):
                    self._watch(self.run._time() + LAG_US)  # one may just have filled: `_bared` finds out
                elif w is None:
                    self._place(x, base, o)
                elif w.order.type != "market" and not self._same(w, o):
                    self._change(x, base, w, o)
            if self.portfolio and x.rebalancing and len(wanted) == len(all_) and all(o.id in self.sent for o in wanted):
                self._join(x, "a rebalance")
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)

    def _stays(self, x, w, between) -> bool:
        """Whether a working order that the latest step doesn't list is left alone: what is still to fill of the entry
        of the trade the model is in."""
        if w.order.reduce_only:
            return False
        if self.portfolio:
            return x.joined and not x.rebalancing
        over = any(o["type"] == "market" for o in x.wants)
        if between and x.flat(x.model):
            return True  # it was sent for this bar, which isn't over
        return (x.joined and not over and not x.flat(x.book) and abs(x.book) < abs(x.model)
                and _sign(x.book) == _sign(x.model) == (1 if w.order.side == "buy" else -1))

    def _untold(self, w) -> Decimal:
        """What the venue has filled of a working order and hasn't told: it lists less than the reports leave."""
        oid = w.order.id
        return max(self.total[oid] - self.filled.get(oid, ZERO) - w.left, ZERO)

    def _same(self, w, o) -> bool:
        """Whether a working order is as it should be. An entry has the size it was sent with, whatever of it has
        filled: what is left of it is never raised."""
        untold = self._untold(w)

        def number(a):
            return None if a is None else Decimal(a)
        return ((not o.reduce_only or w.left + untold == Decimal(o.qty)) and number(w.order.price) == number(o.price)
                and number(w.order.limit) == number(o.limit) and w.order.type == o.type)

    def _timely(self, x, wanted) -> list:
        """``wanted`` without the market orders whose time has passed; an exit among them leaves the position to a
        sync order."""
        late = [o for o in wanted if o.type == "market" and o.reason != "sync"
                and (o.id not in self.sent or o.id in self.unsure) and not self._in_time(x)]
        if not late:
            return wanted
        for o in late:
            if o.id not in self.unsent:
                self.unsent.add(o.id)
                self.run._event("not_sent", x.t, x.name, json.dumps({"id": o.id, "reason": o.reason, "qty": o.qty}))
        if any(o.reduce_only for o in late):
            if x.joined:
                self._leave(x, "the order that closes it wasn't sent in time")
            return [o for o in self._wanted(x) if o not in late]
        return [o for o in wanted if o not in late]

    def _place(self, x, base, o) -> None:
        if base in x.refused or x.dropped.get(base, 0) > AGAIN:
            if o.reduce_only and o.type != "stop" and base not in x.unplaced:
                x.unplaced.add(base)
                self.run._event("not_placed", x.t, x.name, f"the venue {'refused' if base in x.refused else 'ended'} "
                                f"the {o.reason} order of {_text(abs(x.book))} of {x.name}: it is tried again at the "
                                "next bar")
            return
        once = o.type == "market" and o.reason != "sync" or not o.reduce_only
        if once and o.id in self.sent and o.id not in self.unsure and not self._taken_back(o):
            return  # an entry, or an exit at the open, is sent once for a bar
        if not o.reduce_only:
            if self.unchecked or not self._fresh(x, o):
                return
            self._within(x, o)
        oid = self._next_id(o)
        if not o.reduce_only and any(i != oid and not self.open[i].reduce_only for i in self._pending(x)):
            x.queued = True  # one that opens too, and may still fill: this one goes once it is over
            return
        self._send(replace(o, id=oid))

    def _taken_back(self, o) -> bool:
        """Whether an entry that rests was cancelled by the run itself, as it stopped or couldn't check a limit, and may
        be placed again for the same bar."""
        ids = [i for i in self.sent if i == o.id or i.startswith(f"{o.id}.")]
        return o.type != "market" and all(i in self.done and i in self.cancelled and not self.filled.get(i)
                                          for i in ids)

    def _fresh(self, x, o) -> bool:
        """Whether an entry that rests may still be placed. It is for the bar after its step: once that is over, a step
        is missing, and the order may be one the strategy no longer wants."""
        if o.type == "market" or self.run._time() <= self.next_end(x.t, x.end) + self.cutoff:
            return True
        if o.id not in self.unsent:
            self.unsent.add(o.id)
            self.run._event("not_sent", x.t, x.name, json.dumps({"id": o.id, "reason": o.reason, "qty": o.qty}))
        return False

    def _within(self, x, o) -> None:
        """``max_order`` on what is really sent. The strategy's own orders were checked as it decided them; an order
        of the runner's, such as a portfolio's first one, can be larger."""
        if self.limits is None:
            return
        q = Decimal(o.qty)
        value = float(q) * abs(self.closes.get(x.name, math.nan)) * self.point_value
        for name, much, most in (("max_order", float(q), self.limits.max_order),
                                 ("max_order_notional", value, self.limits.max_order_notional)):
            if most is not None and not much <= most:  # one without a price can't be checked, so it isn't sent
                self.run._halt(name, f"{name}: the order to bring the account to what the strategy holds, {o.side} "
                               f"{o.qty} of {x.name}, is {much!r}, above {most!r}", None)

    def _next_id(self, o) -> str:
        """The id of the next send in this bar: ``base.N``, then ``base.N.1``. One that was sent without an answer, and
        that the venue doesn't have, is sent again as it was."""
        k = 0
        while True:
            oid = o.id if k == 0 else f"{o.id}.{k}"
            if oid not in self.sent or oid in self.unsure and self._as_sent(oid, o):
                return oid
            k += 1

    def _as_sent(self, oid, o) -> bool:
        return self.sent[oid] == replace(o, id=oid)

    def _send(self, order) -> None:
        if order.id not in self.sent:
            self.run._event("sent", self.of(order.instrument).t, order.instrument,
                            json.dumps({k: v for k, v in asdict(order).items() if v not in (None, "", False)
                                        and k != "instrument"}))
        again = order.id in self.unsure
        self._note(order)
        call("submit", self.broker.submit, order)
        self.unsure.discard(order.id)
        if again:  # a venue that had it does nothing with it now, also where that order is over: it is looked up
            self.refresh()
        else:
            self.working[order.id] = _Working(order, Decimal(order.qty))

    def _note(self, order) -> None:
        """An order that is about to be sent, or was."""
        self.sent[order.id] = self.open[order.id] = order
        self.total[order.id] = Decimal(order.qty)
        self.unsure.add(order.id)
        self.absent.pop(order.id, None)
        self._guards(order)

    def _guards(self, order) -> None:
        x = self.of(order.instrument)
        self.stops |= order.type == "stop" and order.reduce_only
        if order.type == "stop" and order.reduce_only and not x.flat(x.book) and (order.side == "sell") == (x.book > 0):
            if x.guard is not None and x.guard.id != order.id:
                x.before = x.guard
            x.guard = order

    def _cancel(self, w) -> None:
        oid = w.order.id
        if oid not in self.cancelled:
            self.run._event("cancel", self.of(w.order.instrument).t, w.order.instrument, oid)
        self.cancelled.add(oid)
        w.cancelling = True
        if oid in self.working:  # as it was looked up since
            self.working[oid].cancelling = True
        call("cancel", self.broker.cancel, oid)
        self._watch(self.run._time() + LAG_US)  # one that came before its order did nothing, and is sent again

    def _change(self, x, base, w, o) -> None:
        """A working order whose level or quantity moved: amended where the venue can, else cancelled and placed
        under the next id."""
        if not (self.broker.capabilities.amend and w.order.type == o.type and o.type != "stop_limit"):
            self._replace(x, base, w, o)
            return
        untold = self._untold(w)
        left = w.left if not o.reduce_only else max(Decimal(o.qty) - untold, ZERO)
        if left == 0:
            return  # all of it has filled, and is told soon
        change = {k: new for k, new, same in (("qty", _text(left), w.left == left),
                                              ("price", o.price, Decimal(w.order.price) == Decimal(o.price)))
                  if not same}
        self.run._event("amended", x.t, x.name, json.dumps({"id": w.order.id, **change}))
        call("amend", self.broker.amend, w.order.id, qty=change.get("qty"), price=change.get("price"))
        # what filled before the change reached the venue comes on top of the new quantity
        self.most_of[w.order.id] = max(self.most_of.get(w.order.id, ZERO), self.filled.get(w.order.id, ZERO)
                                       + untold + w.left + left)
        now = next((s for s in call("open_orders", self.broker.open_orders) if s.order.id == w.order.id), None)
        if now is not None:  # else it was over by then, which is told soon: nothing of it is left to count on
            if ("qty" in change and Decimal(now.left) == w.left
                    or "price" in change and Decimal(now.order.price) != Decimal(o.price)):
                self._replace(x, base, w, o)  # it did nothing: the order hasn't arrived there yet
                return
            self.total[w.order.id] = self.filled.get(w.order.id, ZERO) + untold + left
            w.left = left
        w.order = self.sent[w.order.id] = self.open[w.order.id] = replace(w.order, price=o.price)
        self._guards(w.order)

    def _replace(self, x, base, w, o) -> None:
        if not o.reduce_only:  # the new one waits for the cancel
            self._cancel(w)
        self._place(x, base, o)
        if o.reduce_only and any(v.order.id != w.order.id and (v.base, v.order.reduce_only) == (base, True) and not v.cancelling
                                 for v in self._mine(x)):  # never without one; two of them can't open anything
            self._cancel(w)

    # --- between steps -------------------------------------------------------------------------
    def look(self) -> None:
        """What has to be done now and then: compare the clocks, tell the venue the run is alive, try again."""
        now = self.run._time()
        try:
            if self.told is None or now - self.told >= TELL_US:
                self.told = now
                self.clocks()
            if self.dead_man is not None and self.broker.capabilities.dead_man and (
                    self.beat is None or now - self.beat >= self.dead_man // 3):
                self.beat = now
                call("heartbeat", self.broker.heartbeat, self.dead_man / 1e6)
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
        if self.again and not self.behind and now >= self.again_at:
            self.retry()
        elif self.due() is not None and now >= self.watch_at:
            self.watch_at = None
            try:
                self.refresh()
            except (ConnectionError, TimeoutError) as e:
                self._failed(e)
                return
            for x in list(self.instruments.values()):
                self._naked(x)

    def clocks(self) -> None:
        """Refuse to trade by a clock that isn't the venue's. Replayed bars have no clock to compare."""
        if self.tolerance is None:
            return
        there, here = call("time", self.broker.time), self.run._clock()
        if abs(there - here) > self.tolerance:
            raise BrokerError(f"this computer's clock and the venue's are {abs(there - here) / 1e6:.3f} s apart, more "
                              f"than `clock_tolerance` ({self.tolerance / 1e6:g} s): set the clock right")

    def equity(self, session, limits):
        """The venue's own equity against the loss limits: the first one reached, as ``(name, value, words)``. Its
        starts are written down, since a replay can't ask again."""
        from .limits import lost
        try:
            equity = call("account", self.broker.account).equity
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
            return None
        try:
            value = float(equity)
        except (TypeError, ValueError):
            value = math.nan
        if not math.isfinite(value):
            self._failed(ConnectionError(f"the venue gives its equity as {equity!r}"))
            return None
        self.unchecked = False
        self._equity_was(session, value)
        self.run._event("account", detail=json.dumps({"session": session, "equity": equity}))
        for name, most, start in (("max_loss", limits.max_loss, self.first_equity),
                                  ("max_session_loss", limits.max_session_loss, self.session_equity)):
            if most is not None and lost(start, value, most):
                return name, start - value, (f"{name}: the venue's equity is {value!r}, {start - value!r} below "
                                             f"{start!r}; the limit is {most!r}")
        return None

    def _equity_was(self, session, value) -> None:
        """A reading of the venue's equity. A session begins with the last one before it, so a night counts."""
        if self.first_equity is None:
            self.first_equity = value
        if self.session_equity is None or session != self.session:
            self.session, self.session_equity = session, value if self.last_equity is None else self.last_equity
        self.last_equity = value

    def compared(self, events) -> None:
        """At a stop or a halt: say so where the venue holds something else than the record has, for each instrument
        the run sent orders for. A report may still be on its way. The venue has a few seconds to come up with the last
        executions."""
        names = sorted({o.instrument for o in self.sent.values()})
        try:
            for _ in range(int(POSITIONS_LAG_S / 0.2) + 1):
                now = call("time", self.broker.time)
                there = call("positions", self.broker.positions)
                late = [x for x in map(self.of, names) if any(at >= now - LAG_US for at, _ in self._own(x)) and abs(
                    there.get(x.name, ZERO) - x.book) > SAME * x.most]
                if not late:
                    break
                self.take(events(0.2))
        except (ConnectionError, TimeoutError, BrokerError) as e:
            self._differs(None, "", redact(f"THE VENUE'S POSITIONS COULDN'T BE READ to compare them: {e}"))
            return
        for name in names:
            x, q = self.of(name), there.get(name, ZERO)
            if abs(q - x.book) > SAME * max(x.most, abs(q)):
                self._differs(x.t, name, f"THE VENUE HOLDS {_text(q)} of {name}, and by this record the run holds "
                              f"{_text(x.book)}: a report is still to come, or something else trades on the account")

    def _differs(self, t, name, what) -> None:
        self.run._event("differs", t, name, what)
        self.run._warn(f"W0986: as the run ended: {what}")

    def stand_down(self, wait_s: float, events) -> None:
        """An ordinary stop: take back the entries that rest, which nobody would give a stop. One that fills first is
        told; the next start places its stop."""
        def resting():
            return [i for i, o in self.open.items() if not o.reduce_only and o.type != "market"]
        self.behind = True  # nothing follows what comes back
        before = {x.name: x.book for x in self.instruments.values()}
        until, quiet = self.run._time() + int(wait_s * 1e6), int(wait_s / 0.2) + 1
        try:
            for i in resting():
                self._cancel(self.working.get(i) or _Working(self.open[i], ZERO))
            while resting() and quiet and self.run._time() <= until:
                got = events(0.2)
                quiet -= not got
                self.take(got)
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)
        for x in self.instruments.values():
            if before.get(x.name, ZERO) != x.book and not x.flat(x.book) and not self._stop(x):
                self.run._event("unprotected", x.t, x.name, f"{_text(x.book)} of {x.name} HAS NO STOP until the run goes "
                                "on: an entry filled as it was being cancelled")

    def _stop(self, x) -> bool:
        """Whether the stops at the venue cover the position. One without an answer isn't known to be there."""
        return self._there(x) >= abs(x.book) - SAME * x.most

    def left_working(self) -> str:
        """The entries that may still fill at the venue once nobody follows them, in words."""
        def words(o):
            price = "" if o.price is None else f" {o.price}"
            return f"{o.id}, {o.side} {o.qty} of {o.instrument}, {o.type.replace('_', '-')}{price}"
        ids = [i for i, o in self.open.items() if not o.reduce_only]
        return "; ".join(words(self.sent[i]) for i in ids)

    # --- the halt (§3.4) -----------------------------------------------------------------------
    def halt(self, flatten, wait_s: float, events, t: int, step: bool = False,
             trust: bool = True) -> tuple:
        """Open nothing more: cancel the entries, see that each position has its stop, and close those that ``flatten``
        names (True: all), or that have no stop yet, as their entry just filled. ``step``: the latest step isn't dealt with yet, so what it closes is sent too.
        ``trust``: the book is known to be right, so a position whose stop the venue doesn't take is closed. Gives what
        became of it in words, and whether it was all done; if not, the next start or ``weir halt`` tries again.
        ``events(seconds)`` is the broker's next events. One instrument's failure doesn't keep the others open."""
        problems: dict = {}      # what a failure was about -> its words
        until, quiet = self.run._time() + int(wait_s * 1e6), int(wait_s / 0.2) + 1  # polls without a word
        self.behind = self.shut = True  # nothing follows what comes back but what is done here
        took = {i for i in self.open if i not in self.unsure}  # those the venue is known to have had
        tries = dict.fromkeys(self.instruments, 5)  # how often what the venue refuses is sent again
        for x in self.instruments.values():
            x.t = t if x.t is None else x.t
            x.closes = flatten is True or x.name in (flatten or ())
            if x.closes:
                x.refused, x.dropped = set(), {}
            elif step:
                self._trying(problems, x.name, self._judge, x)

        self._trying(problems, "venue", self.refresh)  # the stops that are there, not those the run remembers

        def left():
            return [i for i, o in self.open.items() if not o.reduce_only or self.of(o.instrument).closes]
        listen = 0  # polls to come, to hear whether the venue takes what was just sent
        while True:
            self.again, sent = False, len(self.sent)
            for x in self.instruments.values():
                trust = trust and not self.doubt
                if trust and not x.closes and self._bared(x):
                    x.closes, x.refused, x.dropped = True, set(), {}
                    self.run._event("flatten", None, x.name)
                if x.closes or step:
                    self._trying(problems, x.name, self._arrange, x)
                else:
                    self._trying(problems, x.name, self._protect, x)
                if trust and not x.closes and self._unkept(x):
                    self._close_unkept(x)
                    self._trying(problems, x.name, self._arrange, x)
            for i in left():
                if i not in self.cancelled and not self.open[i].reduce_only:
                    self._trying(problems, i, self._cancel, self.working.get(i) or _Working(self.open[i], ZERO))
            if self.again and self.failed:
                problems["venue"] = self.failed
            open_ = [x for x in self.instruments.values() if x.closes and not x.flat(x.book) and tries[x.name]]
            listen = 5 if len(self.sent) != sent or trust and any(x.naked for x in self.instruments.values()) else max(
                0, listen - 1)
            if not left() and not open_ and not listen or not quiet or self.run._time() > until:
                break
            got = events(0.2)
            quiet -= not got
            self.take(got)
            for x in self.instruments.values():
                if x.closes and x.refused and tries[x.name]:
                    x.refused, tries[x.name] = set(), tries[x.name] - 1
            if self._trying(problems, "venue", self.refresh):  # which cancels again what is still there
                problems.pop("venue", None)
        # one that was sent without an answer, and that the venue doesn't have, never got there. One it took and doesn't
        # list any more may have filled: only its own report ends it
        entries = [i for i in left() if not self.open[i].reduce_only
                   and (i not in self.absent or i in self.working or i in took)]
        held = [x for x in self.instruments.values() if not x.flat(x.book)]
        out = ["THE ORDERS COULDN'T BE CANCELLED" if entries else
               "every order is cancelled" if flatten is True and not held else "the entries are cancelled"]
        self.bare = []
        for word, some in (("STILL OPEN", [x for x in held if x.closes]), ("open", [x for x in held if not x.closes])):
            if some:
                out.append(f"{word}: " + ", ".join(f"{_text(x.book)} of {x.name}{self._cover(x)}" for x in some))
        if not held:
            out.append("the book is flat")
        return "; ".join(out + sorted(set(problems.values()))), not entries and not any(x.closes for x in held)

    def _cover(self, x) -> str:
        """What protects a position after a halt, in words."""
        if self._stop(x):
            return ", with its stop at the venue" if x.closes else ""
        if any(o.type == "market" and o.reduce_only and i not in self.cancelled and i not in self.unsure for i, o in self.open.items()
               if o.instrument == x.name):
            return ", which an order on its way closes"
        if self.stops or self.unasked or x.guard is not None or any(o["type"] == "stop" and o["reason"] != "entry" for o in x.wants):
            self.bare.append(x.name)
        there = self._there(x)
        return f" WITH A STOP FOR {_text(there)} OF IT ALONE" if there else " WITHOUT A STOP AT THE VENUE"

    def _protect(self, x) -> None:
        """Place the stop of a position that has none, or one for a part of it: the latest step's, or the last one there
        was."""
        if x.flat(x.book) or self._stop(x):
            return
        side = -_sign(x.book)
        for i in self._pending(x):  # one that was written down, and whose answer never came: it is sent as it was
            o = self.open[i]
            if o.type == "stop" and o.reduce_only and i in self.unsure and o.side == _side(side) and i not in \
                    self.cancelled and Decimal(o.qty) == abs(x.book):
                self._send(o)
                if self._stop(x):
                    return
                break  # the venue had it, and it is over
        if self._doubts(x):
            q, needs = self._needs(x)
            if needs <= self._there(x) + SAME * x.most or self._unclear(x, q):
                return
            self._recount(x)
        old = [self.working[i] for i in self._guarding(x) if i in self.working]
        stops = [self._order(o, x, side, abs(x.book), reduce_only=True) for o in x.wants
                 if o["type"] == "stop" and o["reason"] != "entry" and o["side"] == _side(side)]
        for o in (stops or self._kept(x))[:1]:
            self._place(x, o.id.partition(".")[0], replace(o, link=None))
            for w in old if self._there(x) - sum((w.left for w in old), ZERO) >= abs(x.book) else ():
                self._cancel(w)

    @staticmethod
    def _trying(problems, about, fn, *args) -> bool:
        """One thing while halting: a failure is told, and doesn't keep the others from being done."""
        try:
            fn(*args)
        except (ConnectionError, TimeoutError, BrokerError) as e:
            problems[about] = str(e)
            return False
        if about != "venue":
            problems.pop(about, None)
        return True

    def recall(self, orders) -> None:
        """The orders of the last step, as the record has them, for a halt that is finished without the strategy."""
        for o in orders:
            self.of(o["instrument"]).wants.append(o)

    def holds(self, models) -> None:
        """The strategy's positions after the last step, likewise."""
        for name, q in models.items():
            self.of(name).model = Decimal(decimal_text(q))

    # --- a restart (§3.3) -----------------------------------------------------------------------
    def restore(self, events: list, fills: list) -> None:
        """What the record says: the orders sent, the executions, and which instruments were in sync."""
        at, when, amended, bare = 0, {}, {}, {}
        for e in events:
            kind = e["event"]
            at = max(at, int(e["at"] or 0))
            if kind == "sent":
                order = Order(**{"instrument": e["instrument"], **json.loads(e["detail"])})
                self._note(order)  # unsure until the venue shows it, or a report of it
                when[order.id] = at
            elif kind == "amended":
                change = json.loads(e["detail"])
                if "qty" in change:
                    self.most_of[change["id"]] = self.total[change["id"]] = Decimal("Infinity")
                    amended[change["id"]] = at, Decimal(change["qty"])
                if "price" in change:
                    self.sent[change["id"]] = self.open[change["id"]] = replace(self.sent[change["id"]],
                                                                                price=change["price"])
            elif kind == "cancel":
                self.cancelled.add(e["detail"])
            elif kind == "not_sent":
                self.unsent.add(json.loads(e["detail"])["id"])
            elif kind in ("joined", "apart"):
                x = self.of(e["instrument"])
                x.joined, x.ever = kind == "joined", True
            elif kind == "unprotected":
                self.stops = True
                if " HAS NO STOP: " in e["detail"]:
                    bare[e["instrument"]] = at
            elif kind == "waiting":
                self.of(e["instrument"]).aside = True
            elif kind == "account":
                was = json.loads(e["detail"])
                self._equity_was(was["session"], float(was["equity"]))
        began, before = {}, defaultdict(lambda: ZERO)  # when each position began; what had filled of an amended order
        for r in fills:
            row = dict(zip(FILL_COLUMNS, r))
            oid = row["order_id"]
            if row["kind"] == "fill":
                said = (oid, row["instrument"], _us(row["time"]), row["side"], Decimal(row["qty"]),
                        Decimal(row["price"]), Decimal(row["commission"]) if row["commission"] else None,
                        row["currency"])
                self.executions[row["exec_id"]] = said
                if oid in self.sent:
                    x = self.of(self.sent[oid].instrument)
                    held = _sign(ZERO if x.flat(x.book) else x.book)
                    self._fill(x, oid, said)
                    if _sign(ZERO if x.flat(x.book) else x.book) != held:
                        began[x.name] = said[2]
                    if oid in amended and said[2] <= amended[oid][0]:
                        before[oid] += said[4]
            elif row["kind"] in ("cancel", "reject", "expire"):
                self.outcomes.add((row["kind"], oid))
                self._over(oid)
            else:
                self.charges.add(tuple(r))
        for oid, (_, qty) in amended.items():
            self.total[oid] = before[oid] + qty
            if self.filled.get(oid, ZERO) >= self.total[oid]:
                self._over(oid)
        for name, at in bare.items():  # said once for a position, also over a restart
            x = self.of(name)
            if not x.flat(x.book) and at >= began.get(name, math.inf):
                x.unknown = 0
        for oid, order in self.sent.items():  # the last stop of the position there is
            if when[oid] >= began.get(order.instrument, math.inf):
                self._guards(order)


def _us(text: str) -> int:
    import numpy as np
    return int(np.datetime64(text.rstrip("Z"), "us").astype("int64"))
