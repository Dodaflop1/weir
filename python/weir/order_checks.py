"""Two warnings about a strategy's orders, once per backtest: a stop that no close ever gave a trade (W0949), and an
entry that can never buy while there is no position (W0957). Design 0036, §18.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import engine_py
from .diagnostics import WeirWarning

NAN = math.nan
# what a value can be while no trade has ever been open: a known constant, 0 or NaN, or anything
ZERO, ANY = "0 or NaN", "anything"
# the trade's fields without a position (0036, §3.5). `pending` can be the side of an entry that waits
FLAT = {"position": 0.0, "side": 0.0, "in_position": 0.0, "entries": 0.0, "filled": 0.0, "exited": 0.0,
        "exit_reason": 0.0, "pending": ANY}
# kernels whose output is NaN as long as their value (the first arg) has only been NaN
KEEP_NAN = {"lag", "rsum", "rmean", "rvar", "rstd", "rmin", "rmax", "ema", "ffill", "rwsum", "rmdev", "trsum", "trmean",
            "trvar", "trstd", "trmin", "trmax", "tema"}


def _broker(strategy) -> tuple:
    """The broker's node number and its kernel."""
    k = next(i for i, n in enumerate(strategy.ir.nodes) if n.op == "broker")
    return k, engine_py.Broker(strategy.ir.nodes[k].params, engine_py._Overflow())


def warn(strategy, res, stacklevel=3) -> None:
    """Both, for a finished backtest ``res`` (a ``Result`` or a ``PanelResult``)."""
    warn_no_stop(strategy, res, stacklevel + 1)
    if len(res.bars) and not res.bars["entry_price"].notna().any():
        warn_dead_entry(strategy, stacklevel + 1)


# --- W0949 ---------------------------------------------------------------------------------------------------------
def without_stop(col, scaled=False, capped=False) -> tuple:
    """(each closed trade's first bar, whether it never had a stop) from one instrument's columns. A trade still open at
    the end is left out: its stop may not have been due yet. A trade is told by the closes with prices at which it was
    held: one that opened and closed inside a bar, or that was held before the first bar, isn't counted. ``capped``: a volume cap can leave the rest of an exit to the next open,
    with its brackets off on purpose; those closes don't count."""
    held = col("position") != 0.0
    new = ~np.isnan(col("entry_price"))
    if scaled:  # an add belongs to the trade it joins
        new &= col("entries") <= 1.0
    bare = held & np.isnan(col("stop"))
    if not bare.any():  # nearly every backtest: no close held a trade without a stop
        starts = np.flatnonzero(new)
        closed = len(starts) - int(len(starts) > 0 and held[-1])
        return starts[:closed], np.zeros(closed, dtype=bool)
    trade = np.cumsum(new)
    seen = held & (trade > 0) & ~np.isnan(col("equity"))
    if capped:
        seen &= col("next_exit") != 1.0
    n = int(trade[-1]) if len(trade) else 0
    counted = np.bincount(trade[seen], minlength=n + 1) > 0
    had = np.bincount(trade[held & ~bare], minlength=n + 1) > 0
    closed = n - int(n > 0 and held[-1])
    return np.flatnonzero(new)[:closed], (counted & ~had)[1:closed + 1]


def _has_stop(broker) -> bool:
    """Whether every trade is meant to have a stop: `stop=`, and no trail that waits for `activate=`, which a trade may
    never reach."""
    return broker.stop_mode != 0.0 and not (broker.trail and broker.act_mode != 0.0)


def warn_no_stop(strategy, res, stacklevel) -> None:
    if not _has_stop(_broker(strategy)[1]):
        return
    hit, count, first = 0, 0, None
    for bars in _instruments(res):
        starts, none = without_stop(lambda c: bars[c].to_numpy(dtype=float), strategy.ir.scaling,
                                    strategy.capacity is not None)
        count += len(starts)
        hit += int(none.sum())
        if none.any():
            at = int(starts[np.flatnonzero(none)[0]])
            index = bars.index
            when = index[at] if index is not None and type(index).__name__ != "RangeIndex" else at
            when = when[0] if isinstance(when, tuple) else when
            first = when if first is None or when < first else first
    if hit:
        say_no_stop(strategy, hit, count, first, stacklevel + 1)


def say_no_stop(strategy, hit, count, first, stacklevel) -> None:
    warnings.warn(
        f"W0949: `{strategy.name}` sets `stop=`, but {hit} of its {count} closed trades never had one (the first opened at "
        f"{first}): at every close of the trade the stop was NaN, or the target beside it was. Give both a value at "
        "every close from the one that decides the entry on, or use `frozen=True`, or leave `stop=` out", WeirWarning,
        stacklevel=stacklevel)


class Stops:
    """``warn_no_stop`` for a backtest read in chunks (design 0032): ``without_stop`` from chunk to chunk, with each
    instrument's last trade carried into the next one."""

    def __init__(self, strategy, lanes):
        self.s, self.on = strategy, _has_stop(_broker(strategy)[1])
        self.open, self.held = np.zeros(lanes, dtype=bool), np.zeros(lanes, dtype=bool)
        self.counted, self.had = np.zeros(lanes, dtype=bool), np.zeros(lanes, dtype=bool)
        self.since = np.zeros(lanes, dtype=np.int64)
        self.labels: list = [None] * lanes
        self.hit = self.count = 0
        self.first = None  # (its row, its label)

    def take(self, cols, lane, row, label) -> None:
        if not self.on or not len(lane):
            return
        order = np.argsort(lane, kind="stable")
        col = lambda n: np.asarray(cols[n], dtype=float)[order]  # noqa: E731
        of, held = lane[order], col("position") != 0.0
        new = ~np.isnan(col("entry_price"))
        if self.s.ir.scaling:
            new &= col("entries") <= 1.0
        seen = held & ~np.isnan(col("equity"))
        if self.s.capacity is not None:
            seen &= col("next_exit") != 1.0
        at = np.flatnonzero(new | np.r_[True, of[1:] != of[:-1]])  # where a trade, or an instrument, begins
        part = np.zeros(len(of), dtype=np.intp)
        part[at] = 1
        part = np.cumsum(part) - 1
        counted = np.bincount(part[seen], minlength=len(at)) > 0
        had = np.bincount(part[held & ~np.isnan(col("stop"))], minlength=len(at)) > 0
        starts, whose = new[at], of[at]
        on = np.flatnonzero(~starts)  # rows of the trade the chunk before left
        self.counted[whose[on]] |= counted[on]
        self.had[whose[on]] |= had[on]
        ended = np.unique(whose[starts])
        self._end(ended[self.open[ended]])
        last = np.r_[whose[1:] != whose[:-1], True]
        done = np.flatnonzero(starts & ~last)
        none = done[counted[done] & ~had[done]]
        self.count += len(done)
        self.hit += len(none)
        for k in none[np.argsort(row[order[at[none]]])][:1].tolist():
            self._first(int(row[order[at[k]]]), label(order[at[k]]))
        for k in np.flatnonzero(starts & last).tolist():
            j = whose[k]
            self.open[j], self.counted[j], self.had[j] = True, counted[k], had[k]
            self.since[j], self.labels[j] = row[order[at[k]]], label(order[at[k]])
        end = np.r_[of[1:] != of[:-1], True]
        self.held[of[end]] = held[end]

    def _first(self, row, label) -> None:
        if self.first is None or row < self.first[0]:
            self.first = row, label

    def _end(self, lanes) -> None:
        self.count += len(lanes)
        for j in lanes[self.counted[lanes] & ~self.had[lanes]].tolist():
            self.hit += 1
            self._first(int(self.since[j]), self.labels[j])

    def warn(self, stacklevel) -> None:
        if self.on:
            self._end(np.flatnonzero(self.open & ~self.held))
        if self.hit:
            say_no_stop(self.s, self.hit, self.count, self.first[1], stacklevel + 1)


def _instruments(res):
    names = getattr(res, "instruments", None)
    return [res.bars] if names is None else [res.instrument(n).bars for n in names]


# --- W0957 ---------------------------------------------------------------------------------------------------------
def while_flat(nodes) -> list:
    """What each node of a program can be while no trade has ever been open."""
    trade = next((i for i, n in enumerate(nodes) if n.op == engine_py.TRADE), None)
    out = []
    for n in nodes:
        a = [out[i] for i in n.args]
        if n.op == "const":
            v = float(n.params[0])
        elif n.op == engine_py.TRADE or n.op == "slot" and n.args[0] == trade:
            v = FLAT.get(engine_py.TRADE_FIELDS[int(n.params[0]) if n.op == "slot" else 0], NAN)
        else:
            v = _value(n, a)
        out.append(v)
    return out


def _known(v) -> bool:
    return isinstance(v, float)


def _dead(v) -> bool:
    """Whether a condition or a side with this value never asks for anything."""
    return v == ZERO or _known(v) and (v == 0.0 or v != v)


def _either_of(x, y):
    if _known(x) and _known(y) and (x == y or x != x and y != y):
        return x
    return ZERO if _dead(x) and _dead(y) else ANY


def _value(n, a):
    op = n.op
    if op == "where":
        c, x, y = a
        if _known(c):
            return NAN if c != c else x if c != 0.0 else y
        return _either_of(y if c == ZERO else _either_of(x, y), NAN)
    if op in engine_py.UNARY or op in engine_py.BINARY or op in ("pow", "round"):
        if all(map(_known, a)):
            return float(engine_py._node_fn(op, n.params)(*a))
        if op == "isnan":
            return ANY
        if any(_known(v) and v != v for v in a):
            return NAN
        if op in ("and", "mul") and any(map(_dead, a)) or op in ("neg", "abs", "sign") and _dead(a[0]) \
                or op == "or" and all(map(_dead, a)):
            return ZERO  # 0, or NaN where the other side is (or is infinite, times 0)
        return ANY
    if op in KEEP_NAN and _known(a[0]) and a[0] != a[0]:
        return NAN
    if op == "lag" and _dead(a[0]):
        return ZERO
    return ANY


def dead_entry(nodes, k, broker) -> str | None:
    """Why the broker at node ``k`` can never open a trade from flat, as the ``Orders`` field to blame, or None. Only
    what follows from the rules' own reading of the trade: a field that doesn't read it can still change with data."""
    reads = set()
    for i, n in enumerate(nodes):
        if n.op == engine_py.TRADE or any(j in reads for j in n.args):
            reads.add(i)
    args, value = nodes[k].args, while_flat(nodes)

    def nan(at):
        v = value[args[at]]
        return args[at] in reads and _known(v) and v != v
    if args[4] in reads and _dead(value[args[4]]):
        return "entry"
    if broker.size_series and args[broker.z_arg] in reads and _dead(value[args[broker.z_arg]]):
        return "size"
    if broker.size_mode == 3.0 and nan(6):  # `risk()`: the size is the money over the distance to the stop
        return "stop"
    if broker.entry_type != 0.0 and nan(8) or broker.stop_type != 0.0 and nan(_trigger(nodes[k].params)):
        return "entry_type"
    return None


def _trigger(params) -> int:
    return engine_py.broker_blocks(params)[engine_py.FLAG_ENTRY_ORDERS][1]


WHY = {"entry": "`entry=` is never true while there is no position",
       "size": "`size=` is NaN or 0 while there is no position",
       "stop": "`size=risk(...)` works out the size from the stop, which is NaN while there is no position",
       "entry_type": "the entry's price is NaN while there is no position"}


def warn_dead_entry(strategy, stacklevel) -> None:
    """For a backtest without an entry."""
    why = dead_entry(strategy.ir.nodes, *_broker(strategy)) if strategy.ir.trade_state else None
    if why is not None:
        warnings.warn(
            f"W0957: `{strategy.name}` can never open a trade: {WHY[why]}. A comparison with a trade's NaN value is NaN. "
            "Say what holds without a position, with `either()`, `both()` or `trade.in_position`", WeirWarning,
            stacklevel=stacklevel)
