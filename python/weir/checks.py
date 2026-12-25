"""Data checks (design 0028): bars that can't exist, fills on bars where nothing traded, and gaps.

A strategy or portfolio backtest checks the bars it fills on once, when it
lays out its data (a sweep shares the layout, so it checks once per layout),
and its fills after the run:

- **W0930** two bars of one instrument at the same timestamp;
- **W0931** a high below the low;
- **W0932** an open or close outside [low, high];
- **W0933** a price that isn't positive and finite (NaN is a missing price, never flagged);
- **W0934** fills on bars whose ``volume`` is zero, negative or missing.

Each code warns once per backtest, with the count and the first occurrence.
A warning never changes an output. ``check_data(data)`` runs the bar checks
on any data a backtest takes and returns a ``CheckReport`` instead of
warning, with W0901 (survivor-only panels) and the facts behind it. Given
``bar=`` and ``calendar=``, it also compares the rows with the calendar:

- **W0935** bars missing between an instrument's first and last row;
- **W0936** rows that are not a bar of the calendar.

The bar checks are one fused pass that marks *candidate* bars, a superset
of every bar the three codes report (§3.2); the exact per-code masks then
run on the candidates only, usually none.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import warnings
from dataclasses import dataclass, field
from functools import cache, reduce

import numpy as np

from . import calendars, clock, durations, engine_py, frames, panel
from .diagnostics import _PKG_DIR, WeirWarning

OHLC = ("open", "high", "low", "close")
VOLUME = "volume"
BAR_CODES = ("W0930", "W0931", "W0932", "W0933")
FILL_CODE = "W0934"
SURVIVOR_CODE = "W0901"
CALENDAR_CODES = ("W0935", "W0936")
# the codes `check_data(ignore=)` knows
CODES = (SURVIVOR_CODE,) + BAR_CODES + (FILL_CODE,) + CALENDAR_CODES


@dataclass(frozen=True)
class Finding:
    """One code's finding: how many, what was found and where first
    (``summary``), what to do (``advice``), and every flagged row (positions
    in the input's row order; a panel's long rows)."""
    code: str
    count: int
    summary: str
    advice: str
    rows: np.ndarray = field(repr=False, compare=False)

    @property
    def message(self) -> str:
        """The warning's text: the code, the summary, the advice."""
        return f"{self.code}: {self.summary}. {self.advice}"


class Where:
    """How flagged rows are ordered in time and named. One instrument's rows
    are in time order, named by ``labels`` (its index, or the column its
    timestamps come from; else ``row i``); a panel's are its long rows,
    ordered by (timestamp, lane) and named ``'AAPL' at <time>`` (the timestamp
    labels are read only then)."""

    def __init__(self, labels=None, g=None, long=None):
        self.labels, self.g, self.long = labels, g, long

    @classmethod
    def single(cls, labels) -> "Where":
        """``labels``: a pandas index, a column of timestamps, or None (or a Polars / Arrow frame's ``Native``)."""
        pd = sys.modules.get("pandas")
        if labels is None or isinstance(labels, frames.Native) or (pd and isinstance(labels, pd.RangeIndex)):
            return cls()  # rows are named `row i`
        return cls(labels=getattr(labels, "array", labels))  # a pandas Series by position, not by its index

    @classmethod
    def of_panel(cls, long, g) -> "Where":
        return cls(g=g, long=long)

    def first(self, rows: np.ndarray) -> int:
        if self.g is None:
            return int(rows.min())
        return int(rows[np.lexsort((self.g.lane[rows], self.g.t[rows]))[0]])

    def name(self, r: int) -> str:
        if self.g is None:
            return f"row {r}" if self.labels is None else str(self.labels[r])
        return f"{self.g.lanes[self.g.lane[r]]!r} at {self.long.level0[r]}"


def _num(x) -> str:
    return f"{float(x):.10g}"


def _s(n: int, one: str, many: str) -> str:
    return one if n == 1 else many


# --- the bar checks: W0930-W0933 ----------------------------------------------------------------------------
def candidates(p: dict) -> np.ndarray:
    """The fused gate (design 0028, §3.2): a superset of the bars W0931-W0933
    report, from whichever of open, high, low and close ``p`` holds.

    With a high and a low, a bar passes only if ``0 < low <= min(open, close)
    <= max(open, close) <= high < inf`` over its present prices: one mask of
    good bars, inverted. A missing low or high, or a bar missing both its open
    and its close, always makes it a candidate (the exact pass decides it).
    Without both a high and a low, only W0933 applies, and the gate is exact."""
    h, l = p.get("high"), p.get("low")
    if h is not None and l is not None:
        good = l > 0
        good &= h < np.inf
        body = [p[k] for k in ("open", "close") if k in p]
        if body:  # fmin / fmax skip a NaN, so a missing open doesn't hide a close above the high
            good &= l <= reduce(np.fmin, body)
            good &= reduce(np.fmax, body) <= h
        else:
            good &= l <= h
        return ~good
    xs = list(p.values())
    cand = reduce(np.fmin, xs) <= 0
    cand |= reduce(np.fmax, xs) == np.inf
    return cand


_BLOCK = 1 << 14  # rows per block of the gate: its temporaries stay in the CPU's cache


def candidate_rows(p: dict) -> np.ndarray:
    """The rows the gate marks, computed block by block. With all four prices,
    the block's good bars are ``0 < low``, ``high < inf`` and the four plain
    comparisons ``low <= open, close <= high``, into reused buffers; any
    missing price makes a candidate. Otherwise, ``candidates``."""
    n = len(next(iter(p.values())))
    if len(p) < 4:
        parts = [np.flatnonzero(candidates({k: v[s:s + _BLOCK] for k, v in p.items()})) + s
                 for s in range(0, n, _BLOCK)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.intp)
    o, h, l, c = (p[k] for k in OHLC)
    good, cmp = np.empty(_BLOCK, dtype=bool), np.empty(_BLOCK, dtype=bool)
    parts = []
    for s in range(0, n, _BLOCK):
        e = min(s + _BLOCK, n)
        g, t = good[:e - s], cmp[:e - s]
        np.greater(l[s:e], 0.0, out=g)
        for a, b in ((h[s:e], np.inf), (l[s:e], o[s:e]), (l[s:e], c[s:e]), (o[s:e], h[s:e]), (c[s:e], h[s:e])):
            (np.less if b is np.inf else np.less_equal)(a, b, out=t)
            g &= t
        if not g.all():
            parts.append(np.flatnonzero(~g) + s)
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.intp)


def exact(p: dict) -> dict:
    """Each code's exact mask over the bars in ``p`` (W0931, W0932 only with a
    high and a low). A missing price is never itself flagged; the bar's present
    prices are still checked against each other and against zero. W0932 skips
    a bar whose high is below its low (W0931 reports it): it has no range."""
    out = {}
    h, l = p.get("high"), p.get("low")
    if h is not None and l is not None:
        inverted = h < l
        out["W0931"] = inverted
        outside = np.zeros(len(h), dtype=bool)
        for k in ("open", "close"):
            if k in p:
                outside |= (p[k] < l) | (p[k] > h)
        out["W0932"] = outside & ~inverted
    out["W0933"] = reduce(np.logical_or, [(x <= 0) | (x == np.inf) for x in p.values()])
    return out


def _bad_price(p: dict, r: int) -> tuple:
    return next((k, x[r]) for k, x in p.items() if x[r] <= 0 or x[r] == np.inf)


def _outside(p: dict, r: int) -> str:
    """Which price lies outside the bar's range, as ``open 8 outside [9, 11]`` (``below the low 9`` or ``above
    the high 11`` when the other bound is missing)."""
    l, h = p["low"][r], p["high"][r]
    which, x = next((k, p[k][r]) for k in ("open", "close") if k in p and (p[k][r] < l or p[k][r] > h))
    if np.isnan(l) or np.isnan(h):
        return f"{which} {_num(x)} " + (f"below the low {_num(l)}" if x < l else f"above the high {_num(h)}")
    return f"{which} {_num(x)} outside [{_num(l)}, {_num(h)}]"


def _describe(code: str, p: dict, n: int, r: int, where: Where) -> tuple:
    """(summary, advice) of a W0931-W0933 finding of ``n`` bars, the first at row ``r``."""
    at = where.name(r)
    if code == "W0931":
        return (f"high below low on {n} {_s(n, 'bar', 'bars')}, first at {at} (high {_num(p['high'][r])}, "
                f"low {_num(p['low'][r])})",
                "No trade can print such a bar, so the broker's stops and limits on it are meaningless. Fix or drop "
                "these bars")
    if code == "W0932":
        return (f"the open or close lies outside [low, high] on {n} {_s(n, 'bar', 'bars')}, first at {at} "
                f"({_outside(p, r)})",
                "Usually the high and low come from a different session or source than the open and close. Rebuild "
                "the bars from one source")
    col, x = _bad_price(p, r)
    return (f"{n} {_s(n, 'bar has', 'bars have')} a price that isn't positive and finite, first at {at} "
            f"({col} = {_num(x)})",
            "If the series can really go to zero or below (a spread, a difference-adjusted future), silence this "
            "code; otherwise these are vendor placeholders")


def repeats(us) -> np.ndarray:
    """The rows whose timestamp an earlier row already has (sorted or not), in row order."""
    d = np.diff(us)
    if not np.any(d < 0):
        return np.flatnonzero(d == 0) + 1
    order = np.argsort(us, kind="stable")
    t = us[order]
    return np.sort(order[1:][t[1:] == t[:-1]])


def w0930(rows: np.ndarray, where: Where, clock: str | None = None) -> Finding:
    """W0930 for ``rows``, the bars that repeat an earlier bar's timestamp (``clock``: the column it is in)."""
    n = len(rows)
    of = "" if clock is None else f" in `{clock}`"
    return Finding("W0930", n, (
        f"{n} {_s(n, 'bar repeats', 'bars repeat')} an earlier bar's timestamp{of}, first at "
        f"{where.name(where.first(rows))}"), (
        "Two bars at one time are usually a file appended twice or local timestamps across a DST change. Drop the "
        "duplicates, or stamp the bars in UTC"), rows)


def bars(p: dict, where: Where, us=None, clock: str | None = None) -> list:
    """W0930 (when ``us``, one instrument's timestamps, is given; ``clock``:
    the column they come from, None for the index) and W0931-W0933 on the
    price columns in ``p`` (name -> (R,) float64)."""
    found = []
    if us is not None and len(us) > 1:
        dup = repeats(us)
        if len(dup):
            found.append(w0930(dup, where, clock))
    if not p:
        return found
    idx = candidate_rows(p)
    if not len(idx):
        return found
    sub = {k: v[idx] for k, v in p.items()}
    for code, mask in exact(sub).items():
        rows = idx[mask]
        if len(rows):
            found.append(Finding(code, len(rows), *_describe(code, p, len(rows), where.first(rows), where), rows))
    return sorted(found, key=lambda f: f.code)


# --- what a backtest lays out once: its bar findings and the columns W0934 reads ---------------------------
class DataChecks:
    """A strategy's or portfolio's checks of its data, made once per layout:
    ``bars`` (the W0930-W0933 findings), and for W0934 the ``volume`` column
    (None without a numeric one), its ``dry`` rows (zero, negative or
    missing; found on first use), the delisting flags ``delist`` (None for one
    instrument without them) and ``where``, all in the layout's row order."""

    __slots__ = ("bars", "volume", "delist", "where", "_dry")

    def __init__(self, src: dict, names, where: Where, us=None, clock: str | None = None):
        self.where = where
        p = {n: frames.as_float64(src[n], n) for n in names if n in src}
        self.bars = bars(p, where, us, clock)
        self.volume = numeric(src.get(VOLUME), VOLUME)
        self.delist = np.asarray(src["_delist"], dtype=float) if "_delist" in src else None
        self._dry = None

    @classmethod
    def single(cls, src: dict, names, index, clock: str | None, us) -> "DataChecks":
        """One instrument: W0930 reads ``us``, the program's clock input
        ``clock`` (in microseconds), or else a pandas ``DatetimeIndex``."""
        if us is not None:
            return cls(src, names, Where.single(frames.time_values(src[clock])), us, clock)
        return cls(src, names, Where.single(index), _index_us(index))

    @property
    def dry(self) -> np.ndarray:
        """The rows whose volume is NaN, zero or negative (found once: a sweep's settings share them)."""
        if self._dry is None:
            self._dry = _dry(self.volume)
        return self._dry


def bar_clock(time_inputs, resolved: str | None, src: dict, index) -> str | None:
    """The `Time` input W0930 reads as one instrument's bar clock, or None for
    the index (or nothing): ``resolved``, the clock the program already uses
    (its financing accrues on it); else, without a ``DatetimeIndex``, its only
    `Time` column. Another `Time` input (a session date, a listing time)
    repeats legitimately and is never read: with several and none resolved,
    W0930 reads the index or nothing."""
    own = [n for n in time_inputs if not n.startswith("_") and n in src]
    if resolved in own:
        return resolved
    if len(own) == 1 and not _is_datetime(index):
        return own[0]
    return None


def numeric(col, name: str):
    """``col`` as float64, or None when it is missing or not numeric (the
    checks read a `volume` column the program may not use: text there is not
    an error)."""
    if col is None:
        return None
    try:
        return frames.as_float64(col, name)
    except (TypeError, ValueError):
        return None


def _index_us(index):
    """A pandas ``DatetimeIndex``'s timestamps for W0930, or None: not one, or
    strictly increasing (one pass over its integers, the common case)."""
    if not _is_datetime(index):
        return None
    us = index.asi8
    return None if np.all(us[1:] > us[:-1]) else us


_SINK = threading.local()


@contextlib.contextmanager
def collecting():
    """Gather this thread's data-check warnings into a list instead of warning
    (a sweep on threads, which can't catch warnings: that changes process-wide
    state)."""
    outer = getattr(_SINK, "found", None)
    _SINK.found = found = []
    try:
        yield found
    finally:
        _SINK.found = outer


def warn(finding: Finding | None) -> None:
    """Warn at the user's call: the first frame outside the weir package."""
    if finding is None:
        return
    found = getattr(_SINK, "found", None)
    if found is not None:
        found.append(finding.message)
        return
    f, level = sys._getframe(0), 1
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG_DIR):
        f, level = f.f_back, level + 1
    warnings.warn(finding.message, WeirWarning, stacklevel=level)


# --- W0934: fills on bars with zero or missing volume -------------------------------------------------------
_NOTHING_TRADED = ("Nothing traded on those bars, so the fill price is a vendor's placeholder, often the previous "
                   "close. ")
_TAILS = {
    None: _NOTHING_TRADED + "Pass `capacity=Capacity(...)` to refuse such fills (design 0021), or drop the bars",
    "decision": _NOTHING_TRADED + ("These are open fills sized by the decision bar's volume (design 0021 D1) and "
                                   "forced closes, which `capacity=` doesn't refuse; drop the bars if no trade could "
                                   "have happened there"),
    "fill_bar": _NOTHING_TRADED + ("These are forced closes, which `capacity=` doesn't refuse (design 0021 D7); drop "
                                   "the bars if no trade could have happened there"),
    "portfolio": _NOTHING_TRADED + "Drop the bars, or fill them from a source with trades",
}


@dataclass
class _DryFills:
    """One kind of fill on bars with zero or missing volume: the long rows, the
    prices, each fill's name (``entry``, ``stop``, ``rebalance``, ...), and
    which are forced."""
    rows: np.ndarray
    price: np.ndarray
    kind: np.ndarray
    forced: np.ndarray


def _fills(groups: list, total, where: Where, tail: str) -> Finding | None:
    """W0934 from ``groups`` (``_DryFills``, in the order that names a row's
    fill when it has several); ``total()`` counts every fill, dry or not."""
    rows = np.concatenate([g.rows for g in groups])
    n = len(rows)
    if not n:
        return None
    r = where.first(rows)
    j = int(np.flatnonzero(rows == r)[0])
    price, kind = np.concatenate([g.price for g in groups])[j], np.concatenate([g.kind for g in groups])[j]
    forced = int(sum(np.count_nonzero(g.forced) for g in groups))
    total = total()
    return Finding(FILL_CODE, n, (
        f"{n} of {total} fills ({100.0 * n / total:.1f}%) were on bars with zero or missing volume, first at "
        f"{where.name(r)} ({kind} at {_num(price)}); {forced} of them {_s(forced, 'was', 'were')} forced "
        "(delisting closes or liquidations)"), tail, np.unique(rows))


def _dry(volume) -> np.ndarray:
    """The rows whose volume is NaN, zero or negative; one reduction when there are none (a NaN makes the
    minimum NaN, so it falls through to the scan)."""
    if not len(volume) or volume.min() > 0:
        return np.zeros(0, dtype=np.intp)
    return np.flatnonzero(~(volume > 0))


def _present(x) -> int:
    return len(x) - int(np.count_nonzero(np.isnan(x)))


def _names(codes, names: dict, default: str) -> np.ndarray:
    return np.array([names.get(c, default) for c in codes], dtype=object)


def strategy_fills(col, dc: DataChecks | None, capacity, rows=None, exit2: bool = True) -> Finding | None:
    """W0934 for a strategy. ``col(name)`` is a broker column over ``rows`` (the
    long rows it holds, e.g. only those with a fill; None: every row);
    ``capacity`` its ``Capacity`` or None; ``exit2`` whether its broker can
    exit twice in a bar. Entries, exits and second exits each count; a
    liquidation, and a close on a delisting row, are forced. Only the bars with
    zero or missing volume are read, and the fills are counted only when one
    of them has one. ``dc`` None (a program that checks nothing): None."""
    from .orders import EXIT_REASONS  # orders imports this module

    if dc is None or dc.volume is None:
        return None
    col = cache(col)  # each column once: its dry rows, then (if any filled) its count
    k = dc.dry if rows is None else _dry(dc.volume[rows])  # positions in `rows`
    at = k if rows is None else rows[k]  # their long rows
    delisting = dc.delist[at] != 0.0 if dc.delist is not None else np.zeros(len(k), dtype=bool)
    px = col("entry_price")[k]
    m = np.flatnonzero(~np.isnan(px))
    groups = [_DryFills(at[m], px[m], np.full(len(m), "entry", dtype=object), np.zeros(len(m), dtype=bool))]
    exits = (("exit_price", "exit_reason"), ("exit2_price", "exit2_reason"))[:2 if exit2 else 1]
    for price, reason in exits:
        px = col(price)[k]
        m = np.flatnonzero(~np.isnan(px))
        why = col(reason)[k][m]
        groups.append(_DryFills(at[m], px[m], _names(why, EXIT_REASONS, "exit"),
                                (why == engine_py.LIQUIDATION) | ((why == engine_py.CLOSE) & delisting[m])))
    tail = _TAILS[None if capacity is None else capacity.open_from]
    prices = ("entry_price",) + tuple(p for p, _ in exits)
    return _fills(groups, lambda: sum(_present(col(p)) for p in prices), dc.where, tail)


def portfolio_fills(bars, dc: DataChecks | None) -> Finding | None:
    """W0934 for a portfolio, from its ``bars`` (one row per long row): its
    rebalance and liquidation fills, then its delisting closes (forced, as
    liquidations are)."""
    if dc is None or dc.volume is None:
        return None
    k = dc.dry
    qty, price, reason = (bars[c].to_numpy()[k] for c in ("fill_qty", "fill_price", "fill_reason"))
    m = np.flatnonzero(~np.isnan(qty))
    why = reason[m]
    d = np.flatnonzero(~np.isnan(bars["delist_qty"].to_numpy()[k]))
    groups = [_DryFills(k[m], price[m], _names(why, engine_py.FILL_REASONS, "fill"), why != engine_py.FILL_REBALANCE),
              _DryFills(k[d], bars["delist_price"].to_numpy()[k][d], np.full(len(d), "delist", dtype=object),
                        np.ones(len(d), dtype=bool))]
    return _fills(groups, lambda: sum(_present(bars[c].to_numpy()) for c in ("fill_qty", "delist_qty")), dc.where,
                  _TAILS["portfolio"])


# --- W0935, W0936: the calendar --------------------------------------------------------------------------------
_MAX_BARS = 50_000_000  # the most bars a grid may hold, unless the data has more than half as many times itself


class BarGrid:
    """The bars of ``bar`` that ``calendar`` expects around ``[lo, hi]`` (µs), in whole sessions (design 0028,
    §3.4): each session's ``open + k * bar`` before its close, again from the end of its break; a daily bar is a
    session. On ``"24/7"`` a session is a day, and its bars start where the local clock reads a multiple of
    ``bar``, both times when an hour repeats.

    ``rows`` is how many times the data has: a grid far larger than it (seconds over years) is refused before it
    is built.

    ``starts`` (G,) the bars' starts; ``first`` / ``stop`` (S,) each session's bars, ``starts[first:stop]``;
    ``spans`` (S, 2) its open and close;
    ``parts`` the in-session stretches; ``stamps`` where a bar may be stamped: its start, or for a session's daily
    bar also the session's date at midnight, UTC or local, as a paper run reads them (design 0034, §14)."""

    def __init__(self, calendar, bar_us: int, hours: str, lo: int, hi: int, rows: int = 0):
        day = calendars.DAY_US
        self.always, self.has_extended = calendar.kind == "24/7", calendar.has_extended
        self.hours, self.daily = hours, bar_us == day
        self.bar = calendars.spec_label("1D" if self.daily else "fixed", bar_us)
        self.name = calendar.name + (" extended" if hours == "extended" else "")
        z = calendars.zone(calendar.tz)
        around = day if self.daily else 1  # a daily bar's date may lie outside its session
        lo, hi = lo - around, hi + around
        sessions = list(_days(calendar, lo, hi) if self.always else
                        _sessions(calendars.Table(calendar, "1D", day, hours), lo, hi))
        count = len(sessions) if self.daily else sum((b - a) // bar_us + 1 for own, _ in sessions for a, b in own)
        if count > max(_MAX_BARS, 2 * rows):
            raise ValueError(f"weir.check_data: bar={self.bar} over the data's span is about {count:,} expected "
                             f"bars, too many to check in one call (at most {_MAX_BARS:,}, or twice the data's own "
                             "timestamps). Check `bar=`, or check a shorter span at a time")
        starts, sizes = [], []
        for own, _ in sessions:
            if self.daily:
                at = np.array([own[0][0]], dtype=np.int64)
            elif self.always:
                at = _day_bars(*own[0], bar_us, z)
            else:
                at = np.concatenate([np.arange(a, b, bar_us, dtype=np.int64) for a, b in own])
            starts.append(at)
            sizes.append(len(at))
        dates = [d for _, d in sessions]
        self.starts = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        self.stop = np.cumsum(np.array(sizes, dtype=np.int64))
        self.first = self.stop - np.array(sizes, dtype=np.int64)
        self.parts = np.array([p for own, _ in sessions for p in own], dtype=np.int64).reshape(-1, 2)
        self.spans = np.array([(own[0][0], own[-1][1]) for own, _ in sessions], dtype=np.int64).reshape(-1, 2)
        self.stamps = [self.starts]
        if self.daily and not self.always:
            zero = calendars._dt.timedelta(0)
            self.stamps += [np.array(dates, dtype=np.int64) * day, np.array(
                [calendars.instant(calendars.EPOCH_DATE + calendars._dt.timedelta(days=d), zero, z) for d in dates],
                dtype=np.int64)]

    def match(self, us: np.ndarray) -> tuple:
        """The bar each timestamp stamps (-1: none), and the index in ``stamps`` that the first one matched uses."""
        at, style = np.full(len(us), -1, dtype=np.int64), np.full(len(us), -1)
        for k, stamps in enumerate(self.stamps):
            if len(stamps):
                j = np.minimum(np.searchsorted(stamps, us), len(stamps) - 1)
                hit = (at < 0) & (stamps[j] == us)
                at[hit], style[hit] = j[hit], k
        found = np.flatnonzero(at >= 0)
        return at, int(style[found[np.argmin(us[found])]]) if len(found) else 0

    def inside(self, us: np.ndarray) -> np.ndarray:
        """Whether each timestamp is inside a session (not in its break)."""
        return _within(self.parts, us) >= 0

    def traded(self, us: np.ndarray) -> np.ndarray:
        """(S,) Whether any of the timestamps lies between each session's open and close."""
        out = np.zeros(len(self.spans), dtype=bool)
        k = _within(self.spans, us)
        out[k[k >= 0]] = True
        return out


def _within(spans: np.ndarray, us: np.ndarray) -> np.ndarray:
    """The index of the ``[start, end)`` that holds each timestamp, or -1."""
    if not len(spans):
        return np.full(len(us), -1, dtype=np.int64)
    j = np.searchsorted(spans[:, 1], us, side="right")  # the first one that ends after it
    held = (j < len(spans)) & (spans[np.minimum(j, len(spans) - 1), 0] <= us)
    return np.where(held, j, -1)


def _sessions(table, lo: int, hi: int):
    """``(parts, date)`` of each session of a ``"1D"`` table that overlaps ``[lo, hi]``."""
    last = min(table.last_year, calendars.local(hi + 2 * calendars.DAY_US, calendars.UTC).year)
    for k in range(table._years_near(lo), last + 1):
        s, e, d, ps, pe, pb = table._piece(k)
        bounds = np.searchsorted(pb, np.arange(len(s) + 1))
        for i in np.flatnonzero((e > lo) & (s < hi)):
            yield [(int(ps[j]), int(pe[j])) for j in range(bounds[i], bounds[i + 1])], int(d[i])


def _days(cal, lo: int, hi: int):
    """``(parts, date)`` of each local day of a ``"24/7"`` calendar that overlaps ``[lo, hi]``. A date that the
    zone skipped whole (Samoa, 30 December 2011) has no day."""
    z, one, zero = calendars.zone(cal.tz), calendars._ONE_DAY, calendars._dt.timedelta(0)
    d = max(cal.start, calendars.local(lo, z).date() - one)
    last = min(cal.end, calendars.local(hi, z).date() + one)
    if d > last:
        return
    a = calendars.instant(d, zero, z)
    while d <= last:
        b = calendars.instant(d + one, zero, z)
        if a < b and b > lo and a < hi:
            yield [(a, b)], calendars.days(d)
        d, a = d + one, b


_HOUR = 3_600_000_000


def _day_bars(a: int, b: int, bar_us: int, z) -> np.ndarray:
    """The starts of the bars of a ``"24/7"`` day ``[a, b)``. On a day whose clocks change, a skipped local time
    is the first instant after the gap (design 0018, §3.2), and a repeated one counts both times it occurs."""
    def offset(us: int) -> int:
        return calendars._offset(us, z) // calendars._US
    if b - a == calendars.DAY_US and offset(a) == offset(b - 1):
        return np.arange(a, b, bar_us, dtype=np.int64)
    at, start, off = [np.array([a], dtype=np.int64)], a, offset(a)
    for t in [*range(a + _HOUR, b, _HOUR), b - 1, None]:
        if t is not None and offset(t) == off:
            continue
        stop = b
        if t is not None:  # the clocks change in (before, stop]
            before, stop = max(start, t - _HOUR), t
            while stop - before > 1:
                mid = (before + stop) // 2
                before, stop = (mid, stop) if offset(mid) == off else (before, mid)
        # while the offset holds, the local clock reads a multiple of `bar` at start + (-local % bar), and on
        at.append(np.arange(start + -(start + off) % bar_us, stop, bar_us, dtype=np.int64))
        if t is not None:
            new = offset(stop)
            if new > off and -(stop + off) % bar_us < new - off:  # a multiple among the skipped times
                at.append(np.array([stop], dtype=np.int64))
            start, off = stop, new
    return np.unique(np.concatenate(at))


@dataclass
class _Rows:
    """The rows the calendar checks read: the distinct times ``us`` (T,) sorted or not, each row's index in them
    ``t`` and instrument ``lane``, the instruments' labels (None for one instrument), the rows' positions ``at``
    (None: every row), and the zone their timestamps are given in (None: naive)."""
    us: np.ndarray
    t: np.ndarray
    lane: np.ndarray
    lanes: list | None
    at: np.ndarray | None
    tz: object


@dataclass(frozen=True)
class _Expect:
    """``check_data``'s ``bar=``, ``calendar=``, ``tz=`` and ``hours=``, checked."""
    calendar: calendars.Calendar
    bar_us: int
    hours: str

    @classmethod
    def of(cls, bar, calendar, tz, hours) -> "_Expect | None":
        if bar is None:
            given = [k for k, v in (("calendar=", calendar), ("tz=", tz)) if v is not None]
            given += ["hours="] if hours != "regular" else []
            if given:
                raise ValueError(f"weir.check_data: {' and '.join(given)} {_s(len(given), 'is', 'are')} for the "
                                 "calendar checks, which need the bars' length too: pass bar=, e.g. bar=\"15min\"")
            return None
        if calendar is None:
            raise ValueError("weir.check_data: bar= needs calendar=, which says when bars are expected: \"24/7\", "
                             "\"FX\", an exchange code such as \"XNYS\", or a weir.Calendar")
        try:
            bar_us = durations.parse(bar)
        except durations.DurationError as e:
            raise ValueError(f"weir.check_data: bar={bar!r}: {e.hint}") from None
        try:
            cal = calendars.resolve(calendar, "UTC" if tz is None else tz)
            calendars.Table(cal, "1D", calendars.DAY_US, hours)  # refuses hours= the calendar doesn't have
        except calendars.CalendarError as e:
            raise ValueError("weir.check_data: " + "; ".join([str(e), *e.hints])) from None
        if bar_us > calendars.DAY_US:
            raise ValueError(f"weir.check_data: bar={bar!r} is longer than a day; the calendar checks read bars of "
                             "up to one day")
        if cal.kind == "24/7" and calendars.DAY_US % bar_us:
            raise ValueError(f"weir.check_data: bar={bar!r} doesn't divide a day evenly, so its bars have no fixed "
                             "place on a \"24/7\" calendar")
        return cls(cal, bar_us, hours)


def calendar_checks(rows: _Rows, expect: _Expect, where: Where) -> tuple:
    """W0935 and W0936 on ``rows``: ``(findings, gaps, grid)``. A gap is a run of expected bars that an instrument
    has no row for, between its first and its last row; ``gaps`` has them all, the longest first."""
    us, cal, day = rows.us, expect.calendar, calendars.DAY_US
    lo, hi = (int(us.min()), int(us.max())) if len(us) else (0, 0)
    try:
        grid = BarGrid(cal, expect.bar_us, expect.hours, lo, hi, len(us))
    except calendars.CalendarError as e:
        raise ValueError("weir.check_data: " + "; ".join([str(e), *e.hints])) from None
    found = []
    if not len(us):
        return found, _gaps_frame(rows, grid, 0, *[np.zeros(0, dtype=np.int64)] * 6), grid
    z, zero = calendars.zone(cal.tz), calendars._dt.timedelta(0)
    pos, style = grid.match(us)
    # a session may open the day before its date
    out = (pos < 0) & ((us < calendars.instant(cal.start, zero, z) - day)
                       | (us >= calendars.instant(cal.end + calendars._ONE_DAY, zero, z)))
    if out.any():
        r = where.first(_input_rows(rows, np.flatnonzero(out[rows.t])))
        raise ValueError(f"weir.check_data: the row {where.name(r)} is outside the calendar {cal.name}, which covers "
                         f"{cal.start} to {cal.end}. Use a calendar whose range covers the data "
                         "(`Calendar(..., start=, end=)`, or `Calendar.exchange(code, start=, end=)`)")
    off = np.flatnonzero(pos[rows.t] < 0)
    second = _second_rows(rows, pos) if len(grid.stamps) > 1 else off[:0]
    if len(off) or len(second):
        outside = int(np.count_nonzero(~grid.inside(us[rows.t[off]])))
        found.append(_w0936(_input_rows(rows, np.sort(np.concatenate([off, second]))), outside, len(second), grid,
                            where, rows.tz is None))
    opened = np.where(pos >= 0, grid.starts[pos] if len(grid.starts) else us, us)
    gaps = _find_gaps(rows, grid, opened, pos)
    frame = _gaps_frame(rows, grid, style, *gaps)
    if len(frame):
        found.append(_w0935(rows, frame, gaps, grid, np.where(pos >= 0, opened, us - 1)))
    return found, frame, grid


def _input_rows(rows: _Rows, r: np.ndarray) -> np.ndarray:
    return r if rows.at is None else rows.at[r]


def _second_rows(rows: _Rows, pos: np.ndarray) -> np.ndarray:
    """The rows that stamp a bar which an earlier time of the same instrument stamps already: a session's date and
    its open. (Rows at one and the same time are W0930's.)"""
    r = np.flatnonzero(pos[rows.t] >= 0)
    lane, at, us = rows.lane[r], pos[rows.t[r]], rows.us[rows.t[r]]
    order = np.lexsort((us, at, lane))
    lane, at, us = lane[order], at[order], us[order]
    new = np.ones(len(r), dtype=bool)
    new[1:] = (lane[1:] != lane[:-1]) | (at[1:] != at[:-1])
    first = us[np.flatnonzero(new)[np.cumsum(new) - 1]]  # the bar's earliest time
    return np.sort(r[order[us > first]])


def _find_gaps(rows: _Rows, grid: BarGrid, us: np.ndarray, pos: np.ndarray) -> tuple:
    """Every gap: ``(lane, first bar, stop bar, whole sessions, bars in them, the first of them)``, the longest
    first, then the earliest. ``us``: each time's bar's start (its own instant when it stamps no bar);
    ``pos``: its bar or -1.

    Each instrument's bars go between two fences: the bar before the first one expected of it, and the one after
    the last. A gap is then a jump between neighbours of the same instrument."""
    N, G = len(rows.lanes) if rows.lanes is not None else 1, len(grid.starts)
    first, last = np.full(N, np.iinfo(np.int64).max), np.full(N, np.iinfo(np.int64).min)
    at = us[rows.t]
    np.minimum.at(first, rows.lane, at)
    np.maximum.at(last, rows.lane, at)
    lanes = np.arange(N, dtype=np.int64)
    keep = pos[rows.t]
    on = keep >= 0
    W = G + 2  # a bar's key is its lane's band plus 1 + its position: the fences fit in the band
    keys = np.sort(np.concatenate([rows.lane[on] * W + keep[on] + 1,
                                   lanes * W + np.searchsorted(grid.starts, first, side="left"),
                                   lanes * W + np.searchsorted(grid.starts, last, side="right") + 1]), kind="stable")
    lane = keys // W
    jump = np.flatnonzero((keys[1:] - keys[:-1] > 1) & (lane[1:] == lane[:-1]))
    who, a, b = lane[jump], keys[jump] % W, keys[jump + 1] % W - 1  # the missing bars: starts[a:b]
    s0 = np.searchsorted(grid.first, a, side="left")  # the sessions wholly inside
    s1 = np.maximum(np.searchsorted(grid.stop, b, side="right"), s0)
    ends = np.append(grid.first, G)
    whole = ends[s1] - ends[s0]
    order = np.lexsort((who, a, a - b))
    return tuple(x[order] for x in (who, a, b, s1 - s0, whole, s0))


def _gaps_frame(rows: _Rows, grid: BarGrid, style: int, who, a, b, sessions, whole, s0):
    """``CheckReport.gaps``. Its bars are stamped as the data's are: in the same zone, and for daily bars by the
    session's open or its date."""
    import pandas as pd

    def stamps(j):
        t = pd.to_datetime(grid.stamps[style][j], unit="us", utc=True)
        return t.tz_localize(None) if rows.tz is None else t.tz_convert(rows.tz)
    cols = {"from": stamps(a), "to": stamps(b - 1), "bars": b - a, "whole_sessions": sessions}
    if rows.lanes is not None:
        names = np.empty(len(who), dtype=object)
        names[:] = [rows.lanes[j] for j in who]
        cols = {"instrument": names, **cols}
    return pd.DataFrame(cols)


def _gap(g) -> str:
    """One row of ``gaps`` in words."""
    inst = f"{g['instrument']!r} " if "instrument" in g else ""
    when = f"at {g['from']}" if g["from"] == g["to"] else f"from {g['from']} to {g['to']}"
    return f"{inst}{when} ({g['bars']:,} {_s(g['bars'], 'bar', 'bars')})"


def _w0935(rows: _Rows, frame, gaps: tuple, grid: BarGrid, opened: np.ndarray) -> Finding:
    """``opened``: each time's bar's start, or for a row off the grid the µs before it (a bar stamped with the
    close is that session's). Only a session in which no instrument has a row
    looks like a holiday: one stock's missing day is its own hole."""
    who, a, b, sessions, whole, s0 = gaps
    always = grid.always
    empty = np.concatenate([[0], np.cumsum(~grid.traded(opened))])
    holiday = not always and bool(np.any(empty[s0 + sessions] > empty[s0]))
    advice = ""
    if holiday:
        advice = ("A whole missing session" if rows.lanes is None or len(rows.lanes) == 1 else
                  "A session that every instrument is missing") + " is usually a holiday the calendar doesn't know. "
    n, s, w = int((b - a).sum()), int(sessions.sum()), int(whole.sum())
    k = len(np.unique(who))
    across = "" if rows.lanes is None else f" across {k:,} {_s(k, 'instrument', 'instruments')}"
    unit = "day" if always else "session"
    split = [f"{s:,} whole {_s(s, unit, unit + 's')}"] if s else []
    split += [f"{n - w:,} {_s(n - w, 'bar', 'bars')} within {unit}s"] if n > w else []
    first = frame.iloc[int(np.lexsort((who, a))[0])]
    return Finding("W0935", n, (
        f"{n:,} expected {_s(n, 'bar is', 'bars are')} missing{across}, first {_gap(first)}: {' and '.join(split)}"), (
        advice + "Missing bars mean no trading, or a hole in the data. Check the vendor"
        + ("" if always else ", or the calendar's holidays")),
        np.zeros(0, dtype=np.int64))


def _w0936(at: np.ndarray, outside: int, second: int, grid: BarGrid, where: Where, naive: bool) -> Finding:
    """``second``: how many of the rows are a second one for their session; ``naive``: the data's times have no zone."""
    n, inside = len(at), len(at) - outside - second
    split = [f"{outside:,} {_s(outside, 'starts', 'start')} outside every session"] if outside else []
    split += [f"{inside:,} {_s(inside, 'is', 'are')} not on the {grid.bar} grid"] if inside else []
    split += [f"{second:,} {_s(second, 'is a second row', 'are second rows')} for a session"] if second else []
    advice = []
    if outside or inside:
        if naive:
            advice.append("Times without a time zone are read as UTC: give local times their zone (`tz_localize`)")
        if grid.always:
            advice.append("Check `bar=` and `tz=`")
        elif grid.daily:
            advice.append("Stamp a daily bar with its session's date or its open, not its close")
        else:
            advice.append("Stamp a bar with its start, not its end" + (
                ", counted from the session's open" if inside else "") + ", and check `bar=`")
            if outside and grid.hours == "regular":
                advice.append("If the data holds pre- and post-market bars, pass " + (
                    "" if grid.has_extended else "a `Calendar` with `extended=` and ") + "`hours=\"extended\"`")
    if second:
        advice.append("Keep one row for each session")
    return Finding("W0936", n, (
        f"{n:,} {_s(n, 'row is', 'rows are')} off the calendar, first at {where.name(where.first(at))}: "
        f"{', '.join(split)}"), ". ".join(advice), at)


# --- weir.check_data -------------------------------------------------------------------------------------------
_LONGEST = 10  # the gaps a printed report lists


class CheckReport:
    """What ``weir.check_data`` found: ``ok`` (no findings), ``codes``,
    ``findings`` (a ``Finding`` per code), ``facts`` (rows, instruments,
    span, delistings, zero-volume share), and ``rows(code)``, the flagged rows
    as a frame indexed like the input. Printing it shows one line per finding
    and the facts, and under W0935 the ten longest gaps.

    ``gaps`` is W0935's: a frame with a row for each run of missing bars, the
    longest first, with its ``instrument`` (on a panel), the starts of its
    first and last missing bar (``from``, ``to``), how many ``bars``, and how
    many ``whole_sessions`` they include. None without ``bar=``, which the
    calendar checks need. A missing bar has no row, so ``rows("W0935")`` is
    empty."""

    def __init__(self, findings: list, facts: dict, take, gaps=None):
        self.findings = findings
        self.facts = facts
        self.gaps = gaps
        self._take = take

    @property
    def ok(self) -> bool:
        return not self.findings

    @property
    def codes(self) -> list:
        return [f.code for f in self.findings]

    def __getitem__(self, code: str) -> Finding:
        for f in self.findings:
            if f.code == code:
                return f
        raise KeyError(f"no {code} finding; found {self.codes or 'none'}")

    def rows(self, code: str):
        """The rows ``code`` flagged, as a pandas frame indexed like the input
        (a wide panel's as a long frame indexed by (timestamp, instrument))."""
        return self._take(self[code].rows)

    def __repr__(self) -> str:
        f = self.facts
        head = f"weir.check_data: {f['rows']:,} rows"
        if f.get("instruments") is not None:
            head += f", {f['instruments']:,} instruments"
        if f.get("start") is not None:
            head += f", {f['start']} to {f['end']}"
        if f.get("calendar") is not None:
            head += f", calendar {f['calendar']}, bar {f['bar']}"
        lines = [head]
        for x in self.findings:
            lines.append(f"  {x.code}  {x.summary}")
            if x.code == "W0935" and len(self.gaps) > 1:
                n = len(self.gaps)
                lines.append(f"         the {_LONGEST} longest of {n:,} gaps:" if n > _LONGEST else
                             f"         the {n} gaps, longest first:")
                lines += [f"           {_gap(g)}" for _, g in self.gaps.head(_LONGEST).iterrows()]
        facts = []
        if f.get("delisted") is not None:
            facts.append(f"delisted {f['delisted']} of {f['instruments']} instruments")
        if f.get("zero_volume") is not None:
            facts.append(f"zero or missing volume on {100.0 * f['zero_volume']:.1f}% of bars")
        if f.get("missing_times"):
            facts.append(f"{f['missing_times']:,} {_s(f['missing_times'], 'row has', 'rows have')} no timestamp")
        if facts:
            lines.append("  facts  " + "; ".join(facts))
        return "\n".join(lines)


def _codes(ignore) -> frozenset:
    ignore = frozenset([ignore] if isinstance(ignore, str) else ignore)
    unknown = sorted(c for c in ignore if c not in CODES)
    if unknown:
        raise ValueError(f"ignore= names {unknown}, which weir.check_data doesn't report; its codes are {list(CODES)}")
    return ignore


_TIME = "time"


def _column_names(columns) -> dict:
    """Each column ``check_data`` reads -> its name in the data, and the names the user gave (refused if absent)."""
    names = {n: n for n in OHLC + (VOLUME,)}
    for k, v in (columns or {}).items():
        if k not in names and k != _TIME:
            raise ValueError(f"columns= maps {k!r}, which is not one of {list(names) + [_TIME]}: give each of them "
                             "the name it has in the data, e.g. columns={\"close\": \"Adj Close\"}")
        names[k] = v
    return names


def _given(src: dict, names: dict, columns) -> None:
    missing = {k: v for k, v in (columns or {}).items() if v not in src}
    if missing:
        raise ValueError(f"columns= names {missing}, but the data has no such column; available: "
                         f"{sorted(map(str, src))}")


def check_data(data, *, bar=None, calendar=None, tz=None, hours="regular", columns=None, ignore=(),
               strict=False) -> CheckReport:
    """Check data before (or without) writing a program (design 0028).

    ``data`` is anything a backtest takes: one instrument's frame (pandas,
    Polars, Arrow, or a dict of arrays), a long panel indexed by (timestamp,
    instrument), or a dict of wide frames. Columns are found by name
    (``open``, ``high``, ``low``, ``close``, ``volume``); ``columns=`` maps
    other names, e.g. ``{"close": "Adj Close"}``, and ``"time"`` names one
    instrument's timestamp column (else its ``DatetimeIndex`` is read; rows
    with no timestamp are counted in the facts, not compared).

    Runs W0930 (bars repeating a timestamp: one instrument's, or a long
    panel's (timestamp, instrument) pairs, which a backtest refuses),
    W0931-W0933 (broken bars) and, on a panel, W0901 (probably
    survivor-only), and returns a ``CheckReport``. It doesn't warn: the call
    is the request. ``ignore=`` drops codes from the report; ``strict=True``
    raises a ``ValueError`` listing every finding instead.

    With ``bar=`` (the bars' length, up to a day) and ``calendar=``
    (``"24/7"``, ``"FX"``, an exchange code such as ``"XNYS"``, or a
    ``Calendar``) it also runs W0935 (bars missing between an instrument's
    first and last row; ``report.gaps`` lists them) and W0936 (rows that are
    not a bar of the calendar). ``calendar=`` has no default. ``tz=`` and
    ``hours=`` mean what they mean in ``timeframe()``: the time zone of
    ``"24/7"`` (UTC by default), and ``"extended"`` for a ``Calendar`` that
    has extended sessions. Bars are stamped with their start, counted from
    the session's open; a daily bar on a calendar with sessions may carry its
    date instead. Times without a time zone are read as UTC."""
    ignore = _codes(ignore)
    expect = _Expect.of(bar, calendar, tz, hours)
    names = _column_names(columns)
    kind = panel.kind(data, {})
    view = _panel_view(data, kind, names, columns) if kind is not None else _single_view(data, names, columns)
    src = view.src
    p = {k: frames.as_float64(src[names[k]], names[k]) for k in OHLC if names[k] in src}
    if not p:
        raise ValueError(f"weir.check_data found none of the columns {[names[k] for k in OHLC]} in the data; map "
                         "yours with columns=, e.g. columns={\"close\": \"Adj Close\"}")
    volume = numeric(src.get(names[VOLUME]), names[VOLUME])
    view.facts["zero_volume"] = (float(np.count_nonzero(~(volume > 0))) / len(volume)
                                 if volume is not None and len(volume) else None)
    checked, gaps = bars(p, view.where), None
    if expect is not None:
        found, gaps, grid = calendar_checks(view.rows(), expect, view.where)
        checked += found
        view.facts.update(calendar=grid.name, bar=grid.bar)
    if view.keep is not None:  # a long panel checked without its duplicate pairs: back to the input's rows
        checked = [Finding(f.code, f.count, f.summary, f.advice, view.keep[f.rows]) for f in checked]
    found = sorted((f for f in view.found + checked if f.code not in ignore), key=lambda f: f.code)
    report = CheckReport(found, view.facts, view.take, gaps)
    if strict and found:
        raise ValueError("weir.check_data found:\n" + "\n".join(f"  {f.message}" for f in found))
    return report


@dataclass
class _View:
    """What ``check_data`` reads of its input: the columns by name, how rows are named, the facts, the findings
    made before the bar checks (W0930, W0901), the rows kept (a long panel without its duplicate pairs), how to
    take rows of the input as a frame, and the rows the calendar checks read (built when asked for)."""
    src: dict
    where: Where
    facts: dict
    found: list
    keep: np.ndarray | None
    take: object
    rows: object


def _panel_view(data, kind, names: dict, columns) -> _View:
    if _TIME in (columns or {}):
        raise ValueError("columns={\"time\": ...} names one instrument's timestamp column; a panel's timestamps "
                         "are its index (a long frame's first level, a wide frame's rows)")
    found, keep = [], None
    if kind == panel.LONG and data.index.has_duplicates:  # W0930: reported, then checked without them
        repeated = data.index.duplicated()
        keep = np.flatnonzero(~repeated)
        found.append(w0930(np.flatnonzero(repeated), _PairsWhere(data.index)))
    frame = data if keep is None else data.iloc[keep]
    long = panel.from_long(frame, {}) if kind == panel.LONG else panel.from_wide(frame, {})
    g = panel.grid(long)  # the panel's other errors: an instrument's rows out of time order
    _given(long.src, names, columns)
    T, N = g.shape
    first = g.first_rows
    facts = {"rows": len(data) if kind == panel.LONG else len(long), "instruments": N,
             "start": long.level0[first[0]] if T else None, "end": long.level0[first[-1]] if T else None,
             "delisted": int(np.count_nonzero(g.last < T - 1 - max(1, T // 100)))}
    survivor = panel.survivor_only(g)
    if survivor is not None:
        found.append(_survivor(survivor, N))

    def take(rows):
        if kind == panel.LONG:
            return data.iloc[rows]
        return _frame({k: long.src[names[k]] for k in OHLC + (VOLUME,) if names[k] in long.src}, rows,
                      long.index[rows])

    def rows():
        return _Rows(g.times.astype(np.int64), g.t, g.lane, g.lanes, None, getattr(long.level0, "tz", None))
    return _View(long.src, Where.of_panel(long, g), facts, found, keep, take, rows)


def _single_view(data, names: dict, columns) -> _View:
    src, index = frames.source(data)
    _given(src, names, columns)
    clock_name = names.get(_TIME)
    times = _as_times(frames.time_values(src[clock_name])) if clock_name else (
        index if _is_datetime(index) else None)
    where = Where.single(times if times is not None else index)
    facts = {"rows": len(next(iter(src.values()))) if src else 0, "instruments": None, "delisted": None,
             "start": None, "end": None}
    found = []
    if times is not None and len(times):
        missing = np.asarray(times.isna())
        present = np.flatnonzero(~missing)
        us = times.asi8[present]
        if len(present):
            facts["start"], facts["end"] = where.name(present[np.argmin(us)]), where.name(present[np.argmax(us)])
        if missing.any():
            facts["missing_times"] = int(missing.sum())
        dup = present[repeats(us)] if len(us) > 1 else present[:0]
        if len(dup):
            found.append(w0930(dup, where, clock_name))

    def take(rows):
        if hasattr(data, "iloc"):
            return data.iloc[rows]
        return _frame({k: src[names[k]] for k in OHLC + (VOLUME,) if names[k] in src}, rows, rows)

    def rows():
        if times is None:
            raise ValueError("weir.check_data: the calendar checks need the bars' timestamps: a DatetimeIndex, or "
                             "columns={\"time\": ...} naming their column")
        at = np.flatnonzero(~np.asarray(times.isna()))
        us = clock.to_us(times[at], clock_name or "index").astype(np.int64)
        return _Rows(us, np.arange(len(at)), np.zeros(len(at), dtype=np.intp), None, at, times.tz)
    return _View(src, where, facts, found, None, take, rows)


def _as_times(values):
    """A timestamp column as a pandas ``DatetimeIndex`` (by position; missing values as NaT): datetimes as
    they are, numbers as microseconds since the epoch (as ``clock.to_us`` reads them), UTC."""
    pd = sys.modules["pandas"]
    if hasattr(values, "dt") or np.asarray(values).dtype.kind == "M":
        return pd.DatetimeIndex(values)
    return pd.DatetimeIndex(pd.to_datetime(np.asarray(values, dtype=np.float64), unit="us", utc=True))


class _PairsWhere(Where):
    """A long frame's duplicate (timestamp, instrument) pairs, before any grid:
    ordered by timestamp, then instrument, and named from the index."""

    def __init__(self, index):
        super().__init__()
        self.index = index

    def first(self, rows: np.ndarray) -> int:
        codes = self.index.codes
        return int(rows[np.lexsort((codes[1][rows], codes[0][rows]))[0]])

    def name(self, r: int) -> str:
        t, inst = self.index[r]
        return f"{inst!r} at {t}"


def _survivor(message: str, n: int) -> Finding:
    """W0901's message (``panel.survivor_only``) as a finding: the same text, cut into summary and advice."""
    summary, advice = message.split(": ", 1)[1].split(". ", 1)
    return Finding(SURVIVOR_CODE, n, summary, advice, np.zeros(0, dtype=np.int64))


def _is_datetime(index) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(index, pd.DatetimeIndex)


def _frame(cols: dict, rows, index):
    import pandas as pd
    return pd.DataFrame({k: frames.as_float64(v, k)[rows] for k, v in cols.items()}, index=index)
