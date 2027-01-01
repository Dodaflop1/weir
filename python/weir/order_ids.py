"""The client order ids a live strategy's intents and expected fills carry (design 0031, D3 and §3.2).

The rules that name an order (its anchor, its reason and its send count) are ``weir.run.orders``', which a paper run
writes its record with, so a live object, a paper run and a reconciliation can't name one order differently. Here is
only what a live object needs around them: the bars a ``warmup`` fed without returning their steps, and the bars it
never saw (``load_state``). A snapshot holds no times (design 0031, D12), so an order that was already working when
it was taken has no known anchor. Its id is None, never a guess.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.reconcile import order_id``.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import engine_py
from .run.orders import _BASE32, PortfolioOrders, StrategyOrders, order_id
from .snapshot import fingerprint, fnv1a

UNKNOWN = (None, 0)  # the anchor of an order that was working before the first bar seen


def program_fingerprint(program) -> int:
    return fingerprint(program.program_text())


def _quiet_rows(b) -> np.ndarray:
    """The rows after which a strategy's orders are a clean slate: flat, and nothing listed for the next bar."""
    entry = b["next_entry"] != 0.0
    if "entry_blocked" in b:
        entry &= b["entry_blocked"] == 0.0
    return (b["position"] == 0.0) & ~entry & (b["next_exit"] != 1.0)


class _Orders(StrategyOrders):
    """``StrategyOrders`` for the ids alone: it makes no rows, and hashes each order once, however often it is sent."""

    def __init__(self, fp, instrument):
        super().__init__(fp, instrument)
        self.head = fnv1a(f"{fp:016x}|".encode())  # the hash so far: the part of the key every order shares
        self.at, self.middle = None, 0
        self.bases: dict = {}

    def _id(self, anchor, reason, i):
        t = anchor[0]
        if t is None:
            return None
        base = self.bases.get((t, reason))
        if base is None:
            if len(self.bases) > 64:
                self.bases.clear()
            if t != self.at:  # a trade's entry, stop and target share all but their reason
                self.at, self.middle = t, fnv1a(f"{t}|{self.instrument}|".encode(), self.head)
            h = fnv1a(reason.encode(), self.middle)
            base = self.bases[t, reason] = "w" + "".join([_BASE32[(h >> s) & 31] for s in range(60, -1, -5)]) + "."
        return f"{base}{i - anchor[1]}"

    @staticmethod
    def _fill_row(f, oid, typ, q):
        return oid

    @staticmethod
    def _order_row(it, oid, anchor=None):
        return oid


class StrategyIds:
    """One instrument of a live strategy: writes ``id`` into each step's intents and fills."""

    def __init__(self, strategy, fp: int, instrument, known=True):
        self.strategy, self.fp, self.instrument = strategy, fp, instrument
        self.orders = _Orders(fp, instrument)
        self.known = known  # False: bars went by that weren't seen, so what is working at the next has no anchor

    def _start(self, t: int, step=None) -> None:
        """After the bar at ``t``, with nothing working, or with what ``step`` lists, decided nobody knows when."""
        self.known = True
        self.orders = o = _Orders(self.fp, self.instrument)
        o.i, o.last = 0, (t, 0)
        if step is None:
            return
        o.position = step.values["position"]
        o.trade = UNKNOWN if o.position != 0.0 else None
        for it in (*step._waiting, *step.intents):
            if it["reason"] in ("entry", "add"):
                reason = it["reason"] if it["reason"] == "entry" else f"add{int(step.values['entries'])}"
                o.entry = (UNKNOWN, dict(it), reason)
            elif it["type"] == "market":
                o.exit = (UNKNOWN, it["reason"])

    def step(self, t: int, step, bar) -> None:
        """One bar. ``bar`` gives its inputs by name when called: only an entry that was waiting, or a split, needs
        them."""
        o = self.orders
        if not self.known:
            for order in (*step.expected_fills, *step.intents, *step.on_close):
                order["id"] = None
            return self._start(t, step)
        given = bar() if o.entry is not None or self.strategy.splits else None
        split = engine_py.split_ratio(given[self.strategy.SPLIT_INPUT]) if self.strategy.splits else 1.0
        orders, fills = o.step(t, step, given, split)
        if o.entry is not None:  # kept for the next bar: the step's own dicts are the caller's, to change
            o.entry = (o.entry[0], dict(o.entry[1]), o.entry[2])
        for order, oid in zip(step.expected_fills, fills, strict=True):
            # with account rules an exit can be one that no output shows: nobody knows which order it was
            order["id"] = oid if order["kind"] != "unknown" else None
        # an entry that waits for a newer cost isn't sent, but it is still the same order when it is listed again
        listed = (*step._waiting, *step.intents, *step.on_close) if step._waiting or step.on_close else step.intents
        for order, oid in zip(listed, orders, strict=True):
            order["id"] = oid

    def feed(self, times, bars: dict, inputs: dict) -> None:
        """Bars a warmup fed: ``times`` (µs), the broker's columns and the inputs, by name. Only those after the last
        clean slate are stepped, so a long history costs what its last trade does."""
        n = len(times)
        if not n:
            return
        quiet = np.flatnonzero(_quiet_rows(bars))
        start = 0
        if len(quiet):
            start = int(quiet[-1]) + 1
            self._start(int(times[start - 1]))
        from .orders import _step
        names = list(bars)
        for r in range(start, n):
            # the position before the bar tells the order of its fills, with account rules
            held = self.orders.position if self.known else math.nan
            step = _step(self.strategy, {k: float(bars[k][r]) for k in names}, held, float(times[r]))
            self.step(int(times[r]), step, lambda r=r: {k: float(v[r]) for k, v in inputs.items()})


class PortfolioIds:
    """A live portfolio: gives each step's intents and fills their ids."""

    def __init__(self, program):
        self.fp = program_fingerprint(program)
        self.orders = PortfolioOrders(self.fp)
        self.unknown: set = set()  # instruments whose liquidation was first listed at a step that isn't known
        self.unsent: set = set()   # instruments whose order of the step before has no known id

    def step(self, t: int, step) -> None:
        orders, fills = self.orders.step(t, step)
        oid = {o["instrument"]: o["id"] for o in orders}
        n = len(step.expected_fills)
        for given, named in ((step.expected_fills, fills[:n]), (step.delist_closes, fills[n:])):
            for inst, f in zip(list(given), named, strict=True):
                lost = given is step.expected_fills and inst in self.unsent
                given[inst] = replace(given[inst], id=None if lost else f["id"])
        self.unsent = {inst for inst, it in step.intents.items() if it.reason == "liquidation" and inst in self.unknown}
        for inst, it in step.intents.items():
            step.intents[inst] = replace(it, id=None if inst in self.unsent else oid[inst])

    def go_on(self, t, sent: dict, stopped: bool, steps: int = 1, stopped_at=None) -> None:
        """After ``steps`` cross-sections whose steps weren't seen (a warmup's, or those before a restart), the last at
        ``t`` (µs; None when it isn't known), with ``sent`` the orders then waiting. ``stopped_at``: ``(t, how many
        steps before the last)`` of the one on which the account went bust, if it is known."""
        o = self.orders
        o.i += steps
        self.unsent, o.sent = set(), {}
        for inst in sent:
            if stopped:
                if inst not in o.liquidating and stopped_at is not None:
                    o.liquidating[inst] = (stopped_at[0], o.i - stopped_at[1])
                if inst not in o.liquidating:
                    self.unknown.add(inst)
            if inst in self.unknown or (not stopped and t is None):
                self.unsent.add(inst)
                continue
            anchor, reason = (o.liquidating[inst], "liquidation") if stopped else ((t, o.i), "rebalance")
            o.sent[inst] = order_id(self.fp, anchor[0], inst, reason, o.i - anchor[1])
