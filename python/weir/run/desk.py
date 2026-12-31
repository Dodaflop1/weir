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

from .contract import Charge, Execution, Notice, Order, OrderUpdate
from .errors import BrokerError
from .feed import call
from .orders import order_id
from .paper import FILL_COLUMNS, decimal_text
from .secrets import redact
from .sources import iso

ZERO = Decimal(0)
SAME = Decimal("1e-9")  # quantities closer than this, relative to the largest held, are one (design 0031, D9)
TELL_US = 3_600_000_000  # how often the clocks are compared
AGAIN_US = 1_000_000  # how long after a call that failed the next one is tried
NEAR_US = 1_000_000  # how exactly a venue's times are compared with each other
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
    trouble: str = ""             # why an order couldn't be placed
    turning: bool = False         # an order that opens waits for older ones to be over: it is sent between two steps
    waits: bool = False           # it is a reversal, which must be sent in time or not at all
    guard: Order | None = None    # the last stop sent for the position the book holds
    ever: bool = False            # whether it was ever in sync
    aside: bool = False           # whether it was told that it can't be yet
    bare: set = field(default_factory=set)  # bases told as not placed since that step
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
                 dedicated: bool = False, halt_on_divergence: bool = False, tolerance: int | None = None,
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
        self.absent: dict = {}    # id -> the step at which the venue didn't list one of those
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
        self.behind = False       # older bars are still coming: nothing is sent for them
        self.beat = self.told = None
        self.first_equity = self.session_equity = self.session = self.last_equity = None
        self.limits = None        # the run's, for what is really sent and for the venue's equity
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
            if x.trouble and not self.behind:
                self._trouble(x)
            if not self.behind:
                self._arrange(x, between=True)

    def _row(self, **cells) -> list:
        return [cells.get(c, self.book_name if c == "book" else "") or "" for c in FILL_COLUMNS]

    def _execution(self, e, rows, touched, again) -> None:
        said = self._read(e, rows)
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

    def _read(self, e, rows) -> tuple:
        """What an execution says, if it can be true: a quantity and a price that are numbers, of the order it names."""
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
        return (e.order_id, e.instrument, int(e.time_us), e.side, qty, price, fee, e.currency or "")

    def _distrust(self, e, why) -> None:
        self.run._halt("executions", f"executions: the venue reported {e.exec_id}{why}, so the book can't be trusted",
                       None)

    def _fill(self, x, oid, said) -> None:
        q = said[4]
        signed = q if said[3] == "buy" else -q
        x.book += signed
        self.filled[oid] = self.filled.get(oid, ZERO) + q
        x.fresh.append((oid.partition(".")[0], said[2], signed))
        x.most = max(x.most, abs(x.book))
        if x.guard is not None and (x.flat(x.book) or (x.guard.side == "sell") != (x.book > 0)):
            x.guard = None  # it was of a position that is over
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
        if e.kind == "reject":
            x.refused.add(base)
            x.trouble = f"the venue refused the {order.reason} order {e.order_id}"
        elif e.order_id not in self.cancelled:
            x.dropped[base] = x.dropped.get(base, 0) + 1
            filled = w is not None and w.left < Decimal(order.qty)
            if order.reason in ("entry", "rebalance") and not filled or order.reason in ("exit", "account"):
                x.trouble = f"the venue ended the {order.reason} order {e.order_id} ({e.kind})"

    def _trouble(self, x) -> None:
        """An order couldn't be placed: the instrument leaves sync, unless nothing was left for it to do."""
        why, x.trouble = x.trouble, ""
        reducing = "entry order" not in why and "rebalance order" not in why
        if x.joined and not (reducing and x.flat(x.book)):
            self._leave(x, why)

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
                x.dropped, x.refused, x.bare, x.turning, x.waits = {}, set(), set(), False, False
                x.fresh = [f for f in x.fresh if f[1] >= x.end]
        for o in orders:
            self.of(o["instrument"]).wants.append(o)

    def let_go(self) -> None:
        """After a halt is cleared: the step it halted at is over, so what it wanted to open is not sent."""
        for x in self.instruments.values():
            x.rebalancing = False
            if x.joined and not x.flat(x.book) and any(o["reason"] == "entry" and o["type"] == "market" and (
                    o["side"] == "buy") != (x.book > 0) for o in x.wants):
                self._leave(x, "the reversal of a step that halted the run isn't sent")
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

    def _forget(self) -> None:
        """An order the venue doesn't list, and whose end wasn't told, may have filled: nothing opens while it may. If a
        step later the venue's position is the book, it did nothing that isn't told, and is over."""
        if any(i in self.unsure or i in self.cancelled for i in self.open):
            self.refresh()  # one sent, or a cancel, still without an answer
        old = [i for i, t in self.absent.items() if t != self.of(self.open[i].instrument).t]
        if not old:
            return
        there = call("positions", self.broker.positions)
        for i in old:
            x = self.of(self.open[i].instrument)
            q = there.get(x.name, ZERO)
            if abs(q - x.book) <= SAME * max(x.most, abs(q)):
                self._over(i)
            elif i not in self.told_of:
                self.told_of.add(i)
                o = self.open[i]
                what = "THE STOP MAY HAVE FILLED, AND ISN'T PUT BACK" if o.type == "stop" and o.reduce_only else (
                    "THE ORDER MAY HAVE FILLED" if o.reduce_only else f"NOTHING NEW IS OPENED IN {x.name}")
                self.run._event("untold", x.t, x.name, f"{what}, until the venue says how the {o.reason} order {i} ended, "
                                f"which it doesn't list any more. It holds {_text(q)} of {x.name}, and by this record "
                                f"the run holds {_text(x.book)}. With other positions on the account the run can't tell")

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
        self.absent = {i: self.absent.get(i, self.of(o.instrument).t) for i, o in self.open.items() if i not in states}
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
        if x.trouble:
            self._trouble(x)
        if x.joined:
            if not self._agree(x) and not (self.portfolio and x.rebalancing):
                self._leave(x, "")
        elif not self.portfolio and x.flat(x.model) and x.flat(x.book) and not self._mine(x) and not any(
                not self.open[i].reduce_only for i in self._pending(x)) and not any(
                o["reason"] == "entry" for o in x.wants):
            self._join(x, "the model and the book are flat")
        if not x.joined and not x.ever and not x.aside and (x.wants or not x.flat(x.model)):
            x.aside = True
            self.run._event("waiting", x.t, x.name, "NOTHING IS SENT YET: the strategy isn't flat as the run begins. "
                            "Its orders go out " + ("from its next rebalance on" if self.portfolio else "once it has "
                            "no position and no entry waiting; one that never is never trades here"))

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
        for name in dict.fromkeys([*self.instruments, *there]):
            x, q = self.of(name), there.get(name, ZERO)
            if self._odd(x):
                return
            more = q - x.book
            if abs(more) <= SAME * max(x.most, abs(q)):
                continue
            ours = sum((max(self.total[i] - self.filled.get(i, ZERO), ZERO) for i in self._pending(x)
                        if (self.open[i].side == "buy") == (more > 0)), ZERO)
            if abs(more) > ours + SAME * x.most:
                self._stranger(x, q, x.book)
                return
            x.odd = x.odd or (x.t, start, end, q)

    def _odd(self, x) -> bool:
        """Whether a difference that a late report could have explained was none of the run's: a step later, what the
        venue held is still not what the executions told by now add up to at that moment."""
        if x.odd is None or x.odd[0] == x.t:
            return False
        (_, start, end, q), x.odd = x.odd, None
        fills = sorted((said[2], n, said[4] if said[3] == "buy" else -said[4])
                       for n, said in enumerate(self.executions.values())
                       if said[0] in self.sent and self.sent[said[0]].instrument == x.name)
        held = sum((n for at, _, n in fills if at < start - NEAR_US), ZERO)
        could = [held]
        for at, _, n in fills:  # one from just then may be in what the venue said, or not
            if start - NEAR_US <= at <= end + NEAR_US:
                held += n
                could.append(held)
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
        if self.portfolio:
            return self._portfolio(x)
        flat, held = x.flat(x.book), _sign(x.book)
        opening, closing, resting = [], [], []
        ends = False  # the model's position is over at the next open
        for o in x.wants:
            if o["side"] is None:  # a market-on-close, already over
                continue
            side = 1 if o["side"] == "buy" else -1
            if o.get("waiting"):  # an entry with an old cost, or of a step that is over: a reversal still ends
                ends |= o["type"] == "market" and not flat and side != held
                continue
            most = o["more"].get("max_qty")
            if o["reason"] == "entry":
                against = not flat and side != held
                ends |= o["type"] == "market" and against
                if not x.joined or not self._may(x, side):
                    continue
                if o["type"] == "market":
                    q = self.size + abs(x.book) * (1 if against else -1)  # what an older entry filled late counts
                elif x.flat(x.model) and flat:  # a resting entry fills only while flat
                    q = self.size
                else:
                    continue
                q = q if most is None or most == float("inf") else min(q, Decimal(decimal_text(most)))
                if q > 0:
                    opening.append(self._order(o, x, side, q))
            elif o["type"] == "market":
                ends = True
                q = abs(x.book) if most is None or most == float("inf") else min(abs(x.book),
                                                                               Decimal(decimal_text(most)))
                if not flat and side != held and q > 0:
                    closing.append(self._order(o, x, side, q, reduce_only=True))
            elif o["type"] in ("stop", "limit") and not flat and side != held:
                resting.append(self._order(o, x, side, abs(x.book), reduce_only=True))
        if len(resting) == 1:  # nothing to link it to
            resting = [replace(resting[0], link=None)]
        if not x.joined and not flat:
            keeps = ZERO if ends or _sign(x.model) != held else min(abs(x.model), abs(x.book))
            if keeps == 0:
                resting = []
            if not any(self._sendable(x, o) for o in closing) and abs(x.book) - keeps > SAME * x.most:
                closing = [self._sync(x, abs(x.book) - keeps)]
        if x.guard is not None and not flat and (ends or _sign(x.model) != held) and not any(
                o.type == "stop" for o in resting) and not self._stop_untold(x):  # it stays until that is closed
            base, n = x.guard.id.split(".")[:2]
            resting.append(replace(x.guard, id=f"{base}.{n}", qty=_text(abs(x.book)), link=None))
        return closing + resting + opening

    def _stop_untold(self, x) -> bool:
        """Whether an older stop was cancelled, or isn't listed, and its end isn't told: it may still fill, or have
        filled. Another beside it could sell what isn't the run's, on an account with other positions."""
        return any(self.open[i].type == "stop" and self.open[i].reduce_only and (
            i in self.cancelled or i not in self.working and i not in self.unsure) for i in self._pending(x))

    def _ended(self, x, wanted) -> bool:
        """Whether the order that was to close the position is over, and a position is left: an entry filled on after
        it, or the venue ended it."""
        capped = {o["id"] for o in x.wants if o["more"].get("max_qty") not in (None, float("inf"))}
        return not x.flat(x.book) and any(
            o.type == "market" and o.reason != "sync" and o.id in self.done and o.id not in capped
            and (o.side == "buy") != (x.book > 0) for o in wanted)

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
            q = ZERO if o is None else Decimal(decimal_text(o["qty"])) * (1 if o["side"] == "buy" else -1)
            if not (x.joined and abs(x.book - x.model) <= SAME * x.most):
                if x.joined and not q:
                    return []
                q = x.model + q - x.book
            if abs(q) <= SAME * x.most:
                return []
            smaller = not flat and _sign(q) != held and abs(q) <= abs(x.book)
            base = order_id(self.fp, x.t, x.name, "rebalance")
            return [Order(base, x.name, _side(_sign(q)), _text(abs(q)), "market", tif=self.run._tif(x.t),
                          reduce_only=smaller, reason="rebalance")]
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
            if between and x.rebalancing and not x.turning:
                return
            all_ = self._wanted(x)
            if x.joined and not self.portfolio and self._ended(x, all_):
                self._leave(x, "the order that was to close it is over")
                all_ = self._wanted(x)
            wanted = self._timely(x, all_)
            turn, held_back = self._turn(x, wanted)
            if turn is not None:
                if not self.unchecked:  # it closes the position itself
                    wanted = [o for o in wanted if o.type == "market"]
                if held_back:
                    wanted = [o for o in wanted if o is not turn]
            bases = {o.id.partition(".")[0]: o for o in wanted}
            closing = x.waits and self.unchecked or any(o.type == "market" and o.reduce_only for o in wanted)
            for w in self._mine(x):
                if self.unchecked and not w.cancelling and not w.order.reduce_only and w.order.type != "market":
                    self._cancel(w)  # an entry that rests, while a loss limit can't be checked
                if w.cancelling or w.base in bases:
                    continue
                if closing and w.order.reduce_only and w.order.type == "limit" and not x.flat(x.book):
                    continue  # as the stop does, until the position is closed
                if w.order.reason == "sync" and any(o.reason == "sync" for o in wanted):
                    bases = {b: o for b, o in bases.items() if o.reason != "sync"}  # one at a time
                    continue
                if not self._stays(x, w, between):
                    self._cancel(w)
            for base, o in bases.items():
                if between and not o.reduce_only and not x.turning:
                    continue
                w = next((w for w in self._mine(x) if w.base == base and not w.cancelling), None)
                if w is None:
                    self._place(x, base, o)
                elif w.order.type != "market" and not self._same(w, o):
                    self._change(x, base, w, o)
            if self.portfolio and x.rebalancing and len(wanted) == len(all_) and all(o.id in self.sent for o in wanted):
                self._join(x, "a rebalance")
        except (ConnectionError, TimeoutError) as e:
            self._failed(e)

    def _turn(self, x, wanted) -> tuple:
        """The order that reverses the position, if there is one, and whether it has to wait. It closes what the book holds and opens the other
        side, so a stop that filled on the way would make it too large: the old orders are cancelled first, and it is
        sent once the venue says that they are over. Until it can be sent at all, they stay."""
        x.waits = False
        o = next((o for o in wanted if o.reason == "entry" and o.type == "market" and not x.flat(x.book)
                  and (o.side == "buy") != (x.book > 0)), None)
        if o is None or o.id in self.sent and o.id not in self.unsure:
            return o, False
        x.turning = x.waits = True
        if self.unchecked:
            return o, True
        self._within(x, o)  # which may halt the run: before the stop is gone
        others = [i for i in self._pending(x) if i.partition(".")[0] != o.id.partition(".")[0]]
        for i in others:
            if i not in self.cancelled or i in self.working and not self.working[i].cancelling:
                self._cancel(self.working.get(i) or _Working(self.open[i], ZERO))
        x.waits = bool(others)
        return o, bool(others)

    def due(self) -> int | None:
        """When the time of a reversal that waits is over, if one does."""
        return min((x.end + self.cutoff + 1 for x in self.instruments.values() if x.waits), default=None)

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

    @staticmethod
    def _same(w, o) -> bool:
        def number(a):
            return None if a is None else Decimal(a)
        return (w.left == Decimal(o.qty) and number(w.order.price) == number(o.price)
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
        turns = not x.flat(x.book) and any((o.side == "buy") != (x.book > 0) for o in late)
        if turns or any(o.reduce_only for o in late):
            if x.joined:
                self._leave(x, "the exit wasn't sent in time" if any(o.reduce_only for o in late) else
                            "the reversal wasn't sent in time")
            return [o for o in self._wanted(x) if o not in late]
        return [o for o in wanted if o not in late]

    def _place(self, x, base, o) -> None:
        if base in x.refused or x.dropped.get(base, 0) > AGAIN:
            if o.reduce_only and base not in x.bare:
                x.bare.add(base)
                self.run._event("unprotected", x.t, x.name, f"the venue {'refused' if base in x.refused else 'ended'} "
                                f"the {o.reason} order" + ("" if base in x.refused else f" {x.dropped[base]} times")
                                + f", so {_text(abs(x.book))} of {x.name} IS HELD WITHOUT IT until the next bar")
            return
        once = o.type == "market" and o.reason != "sync" or not o.reduce_only
        if once and o.id in self.sent and o.id not in self.unsure:
            return  # an entry, or an exit at the open, is sent once for a bar
        if not o.reduce_only:
            if self.unchecked or not self._fresh(x, o):
                return
            self._within(x, o)
        oid = self._next_id(o)
        if not o.reduce_only and any(i != oid and not self.open[i].reduce_only for i in self._pending(x)):
            x.turning = True  # one that opens too, and may still fill: this one goes once it is over
            return
        self._send(replace(o, id=oid))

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
        self._note(order)
        call("submit", self.broker.submit, order)
        self.unsure.discard(order.id)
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
        if order.type == "stop" and order.reduce_only and not x.flat(x.book) and (order.side == "sell") == (x.book > 0):
            x.guard = order

    def _cancel(self, w) -> None:
        oid = w.order.id
        if oid not in self.cancelled:
            self.run._event("cancel", self.of(w.order.instrument).t, w.order.instrument, oid)
        self.cancelled.add(oid)
        w.cancelling = True
        call("cancel", self.broker.cancel, oid)

    def _change(self, x, base, w, o) -> None:
        """A working order whose level or quantity moved: amended where the venue can, else cancelled and placed
        under the next id."""
        if not (self.broker.capabilities.amend and w.order.type == o.type and o.type != "stop_limit"):
            if not o.reduce_only:  # the new one waits for the cancel
                self._cancel(w)
            self._place(x, base, o)
            if o.reduce_only and base not in x.refused:  # never without one; two of them can't open anything
                self._cancel(w)
            return
        change = {k: new for k, new, same in (("qty", o.qty, w.left == Decimal(o.qty)),
                                              ("price", o.price, Decimal(w.order.price) == Decimal(o.price)))
                  if not same}
        self.run._event("amended", x.t, x.name, json.dumps({"id": w.order.id, **change}))
        call("amend", self.broker.amend, w.order.id, qty=change.get("qty"), price=change.get("price"))
        # what filled before the change reached the venue comes on top of the new quantity
        self.most_of[w.order.id] = max(self.most_of.get(w.order.id, ZERO), self.filled.get(w.order.id, ZERO)
                                       + w.left + Decimal(o.qty))
        if "qty" in change:
            self.total[w.order.id] = self.filled.get(w.order.id, ZERO) + Decimal(o.qty)
        w.left = Decimal(o.qty)
        w.order = self.sent[w.order.id] = self.open[w.order.id] = replace(w.order, price=o.price)
        self._guards(w.order)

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
        for x in self.instruments.values() if not self.behind else ():
            if x.waits and not self._in_time(x):
                self._arrange(x)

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

    def compared(self) -> None:
        """At a stop or a halt: say so where the venue holds something else than the record has, for each instrument
        the run sent orders for. A report may still be on its way."""
        try:
            there = call("positions", self.broker.positions)
        except (ConnectionError, TimeoutError, BrokerError) as e:
            self.run._event("differs", detail=redact(f"THE VENUE'S POSITIONS COULDN'T BE READ to compare them: {e}"))
            return
        for name in sorted({o.instrument for o in self.sent.values()}):
            x, q = self.of(name), there.get(name, ZERO)
            if abs(q - x.book) > SAME * max(x.most, abs(q)):
                self.run._event("differs", x.t, name, f"THE VENUE HOLDS {_text(q)} of {name}, and by this record the "
                                f"run holds {_text(x.book)}: a report is still to come, or something else trades on the "
                                "account")

    def left_working(self) -> str:
        """The entries that may still fill at the venue once nobody follows them, in words."""
        def words(o):
            price = "" if o.price is None else f" {o.price}"
            return f"{o.id}, {o.side} {o.qty} of {o.instrument}, {o.type.replace('_', '-')}{price}"
        ids = [i for i, o in self.open.items() if not o.reduce_only]
        return "; ".join(words(self.sent[i]) for i in ids)

    # --- the halt (§3.4) -----------------------------------------------------------------------
    def halt(self, flatten: bool, wait_s: float, events, t: int) -> tuple:
        """Cancel the entries, or with ``flatten`` everything, and close the book. Gives what became of it in words, and
        whether it was all done; if not, the next start or ``weir halt`` tries again.
        ``events(seconds)`` is the broker's next events. One instrument's failure doesn't keep the others open."""
        problems: dict = {}      # what a failure was about -> its words
        until, quiet = self.run._time() + int(wait_s * 1e6), int(wait_s / 0.2) + 1  # polls without a word
        self.behind = True       # nothing follows what comes back
        gone: set = set()        # the orders whose cancel the venue took
        absent: set = set()      # those it doesn't list any more
        took = {i for i in self.open if i not in self.unsure}  # those it is known to have had
        for x in self.instruments.values():
            x.t = t if x.t is None else x.t
        while True:
            waiting = self._to_cancel(flatten)
            for oid in [i for i in waiting if i not in gone]:
                self.cancelled.add(oid)
                self._try(problems, oid, "cancel", self.broker.cancel, oid) and gone.add(oid)
            if self.dedicated and "all" not in gone:  # also what the run doesn't know of
                self._try(problems, "all", "cancel_all", self.broker.cancel_all,
                          keep_reduce_only=not flatten) and gone.add("all")
            open_ = [x for x in self.instruments.values() if not x.flat(x.book)] if flatten else []
            for x in open_:
                if any(w.order.reason == "sync" for w in self._mine(x)):
                    continue
                order = self._sync(x, abs(x.book))
                if order.id.partition(".")[0] in x.refused:
                    x.refused.clear()  # tried again after the next word from the venue
                    continue
                self._try(problems, x.name, "submit", self._send, replace(order, id=self._next_id(order)))
            if not waiting and not open_ or not quiet or self.run._time() > until:
                break
            got = events(0.2)
            quiet -= not got
            self.take(got)
            listed: list = []
            if self._try(problems, "open_orders", "open_orders", lambda: listed.append(self.broker.open_orders())):
                absent = {*self.sent} - {s.order.id for s in listed[0]}
        # one that was sent without an answer, and that the venue doesn't have, never got there. One it took and doesn't
        # list any more may have filled: only its own report ends it
        ended = not [i for i in self._to_cancel(flatten) if i not in absent or i in self.working or i in took]
        held = {x.name: x.book for x in self.instruments.values() if not x.flat(x.book)}
        out = ["the entries are cancelled" if not flatten else "every order is cancelled"] if ended else [
            "THE ORDERS COULDN'T BE CANCELLED"]
        if held:
            stops = {w.order.instrument for w in self.working.values()
                     if w.order.type == "stop" and w.order.reduce_only and w.order.id not in self.cancelled}
            out.append(("STILL OPEN: " if flatten else "open: ") + ", ".join(
                f"{_text(q)} of {i}" + ("" if flatten or i in stops else " WITHOUT A STOP AT THE VENUE")
                for i, q in held.items()))
        else:
            out.append("the book is flat")
        return "; ".join(out + sorted(set(problems.values()))), ended and not (flatten and held)

    def _to_cancel(self, flatten) -> list:
        """The run's own orders that may still be working and must not be: the entries, or with ``flatten`` all but those
        that close the book. Another run on the same account keeps its own."""
        return [i for i, o in self.open.items()
                if (o.reason != "sync" if flatten else not o.reduce_only)]

    @staticmethod
    def _try(problems, about, what, fn, *args, **kwargs) -> bool:
        """One call while halting: a failure is told, and doesn't keep the others from being made."""
        try:
            call(what, fn, *args, **kwargs)
        except (ConnectionError, TimeoutError, BrokerError) as e:
            problems[about] = str(e)
            return False
        problems.pop(about, None)
        return True

    # --- a restart (§3.3) -----------------------------------------------------------------------
    def restore(self, events: list, fills: list) -> None:
        """What the record says: the orders sent, the executions, and which instruments were in sync."""
        at, when, amended = 0, {}, {}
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
        for oid, order in self.sent.items():  # the last stop of the position there is
            if when[oid] >= began.get(order.instrument, math.inf):
                self._guards(order)


def _us(text: str) -> int:
    import numpy as np
    return int(np.datetime64(text.rstrip("Z"), "us").astype("int64"))
