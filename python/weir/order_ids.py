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

from dataclasses import replace

import numpy as np

from . import engine_py
from .run.orders import PortfolioOrders, StrategyOrders, order_id
from .snapshot import fingerprint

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
    def _id(self, anchor, reason, i):
        return None if anchor[0] is None else super()._id(anchor, reason, i)


class StrategyIds:
    """One instrument of a live strategy: writes ``id`` into each step's intents and fills."""

    def __init__(self, strategy, fp: int, instrument, known=True, time=None):
        self.strategy, self.fp, self.instrument = strategy, fp, instrument
        self.time = time  # the input that is the bar's time, for a single instrument's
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
        for it in step.intents:
            if it["reason"] == "entry":
                o.entry = (UNKNOWN, it)
            elif it["type"] == "market":
                o.exit = (UNKNOWN, it["reason"])

    def step(self, t: int, step, bar: dict) -> None:
        if not self.known:
            for order in (*step.expected_fills, *step.intents, *step.on_close):
                order["id"] = None
            return self._start(t, step)
        split = engine_py.split_ratio(bar[self.strategy.SPLIT_INPUT]) if self.strategy.splits else 1.0
        orders, fills = self.orders.step(t, step, bar, split)
        for given, named in ((step.expected_fills, fills), ((*step.intents, *step.on_close), orders)):
            for order, o in zip(given, named, strict=True):
                order["id"] = o["id"]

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
            step = _step(self.strategy, {k: float(bars[k][r]) for k in names})
            self.step(int(times[r]), step, {k: float(v[r]) for k, v in inputs.items()})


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
