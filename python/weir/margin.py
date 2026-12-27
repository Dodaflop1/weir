"""Perpetual funding as a per-bar column (design 0022, D10 and §5.1).

    from weir.margin import funding_per_bar

    funding = funding_per_bar(events, bars, bar="1D")   # Σ rate · mark of each bar's settlements
    res = perp.backtest(bars.assign(funding=funding))     # Orders(funding=funding) in the strategy

A broker with financing charges each bar ``units × funding`` at the close,
``units`` being the position after the bar's open fills. ``funding`` is the
funding per unit held: ``fillna(new_sum(rate * mark), 0)``, the sum over the
settlements that become visible on the bar of their rate times their mark.

With design 0023's event inputs, a strategy computes it from the settlements
themselves, ``funding: Events(rate=Ratio, mark=Price, bar=...)`` and
``Orders(funding=fillna(funding.new_sum(funding.rate * funding.mark), 0.0))``,
which also works live (0023, §8.1). This helper computes the same column in
pandas, with 0023's rules, so the two give the same bits (tested on one
instrument and on sleeves, on both engines): it stays as their check, and for
a strategy whose funding comes as a plain column:

- a settlement at ``known_at`` is visible on the first row whose end reaches it,
  ``t + bar >= known_at`` (a settlement exactly on a bar's end belongs to that
  bar; one a microsecond later to the next; one exactly at ``t`` to the bar
  before); times are used as published, never rounded;
- settlements before an instrument's first row are all visible on that row,
  and those after its last row never are (0023, D7);
- each bar's products are added in event order (``known_at``, then table
  order) with Neumaier compensation; a NaN product (a NaN rate or mark) is
  skipped, and a bar with no product is 0.

Rates are fractions (Binance publishes 0.0001 for 0.01%), positive when longs
pay. The result is exactly rate times mark, so at a mark below 0 a positive
rate pays longs; give ``abs(mark)`` as the mark if longs should still pay there.
Without a ``mark`` column (Binance's monthly archive has none), each
settlement's mark is the close of the bar it becomes visible on, the only
price bar data has at or after it (exact for a settlement on the bar's end);
on a bar whose close is NaN, it is charged on the next bar with a close, at
that close.

This module is not ``weir.research``, which the bull-flag shadow run hashes.

**Public** (design 0042): ``funding_per_bar``.
Everything else in this module is private and may change in any release.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from . import clock
from .diagnostics import WeirWarning
from .frames import one_column, pandas_table
from .panel import named

__all__ = ["funding_per_bar"]


def _us(values, name) -> np.ndarray:
    """Timestamps as int64 microseconds since the epoch (UTC; naive times are read as UTC, numbers as microseconds)."""
    return clock.times_us(values, name).astype(np.int64)


def neumaier(values) -> float:
    """The Neumaier-compensated sum of ``values`` in their order, skipping NaN; NaN if none is a number."""
    s = c = 0.0
    seen = False
    for x in values:
        if x != x:
            continue
        seen = True
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    return s + c if seen else math.nan


def _one(t_us, close, known, products, has_mark, bar_us) -> np.ndarray:
    """One instrument: ``t_us`` its rows' times (increasing), events (``known``, sorted in event order)."""
    out = np.zeros(len(t_us))
    if not len(t_us) or not len(known):
        return out
    ends = t_us + bar_us
    row = np.searchsorted(ends, known, side="left")  # the first row with t + bar >= known_at
    if not has_mark:
        # a row whose close is NaN has no price to mark at: its settlements are charged on the next row that has
        # one, at that close (the broker, which skips such a row, charges its funding on the next stepped bar too)
        nxt = np.full(len(t_us) + 1, len(t_us))
        for j in range(len(t_us) - 1, -1, -1):
            nxt[j] = j if close[j] == close[j] else nxt[j + 1]
        row = nxt[np.minimum(row, len(t_us))]
    keep = row < len(t_us)                            # after the last row (or past the last close): never
    by_row: dict[int, list] = {}
    for j, x, k in zip(row[keep], np.asarray(products, dtype=float)[keep], np.flatnonzero(keep)):
        by_row.setdefault(int(j), []).append(x if has_mark else x * close[j])
    for j, xs in by_row.items():
        total = neumaier(xs)
        out[j] = 0.0 if total != total else total
    return out


def funding_per_bar(events, bars, *, bar, instrument=None):
    """The funding per unit held on each bar, ``fillna(new_sum(rate * mark), 0)``.

    ``events``: a frame with ``known_at`` (the settlement time), ``rate`` (a
    fraction, positive when longs pay), optionally ``mark`` (the settlement's
    mark price; without it, each settlement's mark is the close of the bar it
    is charged on) and, for a panel, ``instrument``. ``bars``: one
    instrument's frame indexed by timestamp, or a long panel indexed by
    (timestamp, instrument); it needs a ``close`` column when the events have
    no marks. Whole-number times, in either, are microseconds since 1970. ``bar``: the bar length (``"1D"``, ``"15min"``, ...), the same as
    the strategy's ``bar=``. ``instrument``: for one instrument's bars, the
    name its events carry; needed when they are of several instruments.
    Events of an instrument the bars don't have, and an ``instrument`` that no
    event names, warn W0918.

    Returns a float Series aligned with ``bars.index``, named ``funding``."""
    import pandas as pd

    from . import checks
    from .actions import BY_TIME, strangers
    from .engine_py import _user_stacklevel
    from .orders import _duration_us

    pandas_table(events, "funding_per_bar", "events")
    pandas_table(bars, "funding_per_bar", "bars", BY_TIME)
    bar_us = _duration_us(bar, "bar")
    ev = events.reset_index(drop=True)
    for col in ("known_at", "rate", "mark", "instrument"):
        if col in ev:
            one_column(ev[col], col, "the events table")
    for col in ("known_at", "rate"):
        if col not in ev:
            raise KeyError(f"the events need a {col!r} column")
    has_mark = "mark" in ev
    known_all = _us(ev["known_at"], "known_at")
    checks.time_unit("known_at", ev["known_at"], known_all, event=True)
    rate = ev["rate"].to_numpy(dtype=float)
    mark = ev["mark"].to_numpy(dtype=float) if has_mark else np.ones(len(ev))
    products = rate * mark if has_mark else rate
    order = np.lexsort((np.arange(len(ev)), known_all))  # event order: known_at, then table order
    known_all, products = known_all[order], products[order]
    names = ev["instrument"].to_numpy(dtype=object)[order] if "instrument" in ev else None

    index = bars.index
    out = np.zeros(len(bars))
    if isinstance(index, pd.MultiIndex):
        if names is None:
            raise KeyError("a panel's events need an 'instrument' column")
        if index.nlevels == 2:
            checks.index_way(index, "bars")
        t_all = _us(index.get_level_values(0), "the index")
        checks.time_unit("the index", index.levels[0], t_all)
        insts = np.asarray(index.get_level_values(1), dtype=object)
        strangers(ev, insts.tolist(), "the events table", "in the bars", "they are never charged")
        close_all = bars["close"].to_numpy(dtype=float) if not has_mark else np.zeros(len(bars))
        for name in pd.unique(insts):
            rows = np.flatnonzero(named(insts, name))
            rows = rows[np.argsort(t_all[rows], kind="stable")]
            sel = named(names, name)
            out[rows] = _one(t_all[rows], close_all[rows], known_all[sel], products[sel], has_mark, bar_us)
    else:
        checks.timed(index, "`funding_per_bar` charges each settlement")
        t_us = _us(index, "the index")
        checks.time_unit("the index", index, t_us)
        if np.any(np.diff(t_us) <= 0):
            raise ValueError("one instrument's bars must have increasing timestamps")
        if instrument is None and names is not None and len(set(names.tolist())) > 1:
            raise ValueError(f"the events are of {len(set(names.tolist()))} instruments, but the bars have one: say "
                             "which with `instrument=`, or pass its events only")
        sel = np.ones(len(known_all), dtype=bool) if instrument is None or names is None else named(names, instrument)
        if len(sel) and not sel.any():
            others = sorted({str(v) for v in names.tolist()})
            warnings.warn(f"W0918: the events table has no event for instrument {instrument!r}, only for "
                          f"{', '.join(others[:5])}{', ...' if len(others) > 5 else ''}: nothing is charged. Check the "
                          "instrument labels", WeirWarning, stacklevel=_user_stacklevel())
        close = bars["close"].to_numpy(dtype=float) if not has_mark else np.zeros(len(bars))
        out = _one(t_us, close, known_all[sel], products[sel], has_mark, bar_us)
    return pd.Series(out, index=index, name="funding")
