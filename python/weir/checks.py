"""Data checks (design 0028, phase 1): bars that can't exist, and fills on bars where nothing traded.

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
warning, with W0901 (survivor-only panels) and the facts behind it.

The bar checks are one fused pass that marks *candidate* bars, a superset
of every bar the three codes report (§3.2); the exact per-code masks then
run on the candidates only, usually none.
"""

from __future__ import annotations

import functools
import os
import sys
import warnings
from dataclasses import dataclass, field
from functools import reduce

import numpy as np

from . import clock, engine_py, frames, panel
from .diagnostics import _PKG_DIR, WeirWarning

OHLC = ("open", "high", "low", "close")
VOLUME = "volume"
BAR_CODES = ("W0930", "W0931", "W0932", "W0933")
FILL_CODE = "W0934"
SURVIVOR_CODE = "W0901"
# the codes `check_data(ignore=)` knows: phase 2 adds W0935 and W0936 (the calendar), already reserved
CODES = (SURVIVOR_CODE,) + BAR_CODES + (FILL_CODE, "W0935", "W0936")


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
    are in time order, named by the index (or ``row i``); a panel's are its
    long rows, ordered by (timestamp, lane) and named ``'AAPL' at <time>``
    (the timestamp labels are read only then)."""

    def __init__(self, labels=None, g=None, long=None):
        self.labels, self.g, self.long = labels, g, long

    @classmethod
    def single(cls, index) -> "Where":
        return cls(labels=index if hasattr(index, "__getitem__") and not isinstance(index, frames.Native) else None)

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
    <= max(open, close) <= high < inf`` over its present prices; a missing low
    or high always makes it a candidate (the exact pass decides it). Without
    both, only W0933 applies, and the gate is exact."""
    h, l = p.get("high"), p.get("low")
    if h is not None and l is not None:
        cand = h < l
        cand |= ~(l > 0)
        cand |= ~(h < np.inf)
        body = [p[k] for k in ("open", "close") if k in p]
        if body:  # fmax / fmin skip a NaN, so a missing open doesn't hide a close above the high
            cand |= reduce(np.fmax, body) > h
            cand |= reduce(np.fmin, body) < l
        return cand
    xs = list(p.values())
    cand = reduce(np.fmin, xs) <= 0
    cand |= reduce(np.fmax, xs) == np.inf
    return cand


_BLOCK = 1 << 14  # rows per block of the gate: its temporaries stay in the CPU's cache


def candidate_rows(p: dict) -> np.ndarray:
    """The rows ``candidates`` marks, computed block by block."""
    n = len(next(iter(p.values())))
    parts = [np.flatnonzero(candidates({k: v[s:s + _BLOCK] for k, v in p.items()})) + s for s in range(0, n, _BLOCK)]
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


def _outside(p: dict, r: int) -> tuple:
    l, h = p["low"][r], p["high"][r]
    return next((k, p[k][r]) for k in ("open", "close") if k in p and not l <= p[k][r] <= h)


def _describe(code: str, p: dict, n: int, r: int, where: Where) -> tuple:
    """(summary, advice) of a W0931-W0933 finding of ``n`` bars, the first at row ``r``."""
    at = where.name(r)
    if code == "W0931":
        return (f"high below low on {n} {_s(n, 'bar', 'bars')}, first at {at} (high {_num(p['high'][r])}, "
                f"low {_num(p['low'][r])})",
                "No trade can print such a bar, so the broker's stops and limits on it are meaningless. Fix or drop "
                "these bars")
    if code == "W0932":
        which, x = _outside(p, r)
        return (f"the open or close lies outside [low, high] on {n} {_s(n, 'bar', 'bars')}, first at {at} "
                f"({which} {_num(x)} outside [{_num(p['low'][r])}, {_num(p['high'][r])}])",
                "Usually the high and low come from a different session or source than the open and close. Rebuild "
                "the bars from one source")
    col, x = _bad_price(p, r)
    return (f"{n} {_s(n, 'bar has', 'bars have')} a price that isn't positive and finite, first at {at} "
            f"({col} = {_num(x)})",
            "If the series can really go to zero or below (a spread, a difference-adjusted future), silence this "
            "code; otherwise these are vendor placeholders")


def bars(p: dict, where: Where, us=None) -> list:
    """W0930 (when ``us``, one instrument's timestamps, is given) and
    W0931-W0933 on the price columns in ``p`` (name -> (R,) float64)."""
    found = []
    if us is not None and len(us) > 1:
        dup = np.flatnonzero(np.diff(us) == 0) + 1  # the second bar of each pair
        if len(dup):
            n = len(dup)
            found.append(Finding("W0930", n, (
                f"{n} {_s(n, 'bar shares', 'bars share')} a timestamp with the bar before {_s(n, 'it', 'them')}, "
                f"first at {where.name(where.first(dup))}"), (
                "Two bars at one time are usually a file appended twice or local timestamps across a DST change. "
                "Drop the duplicates, or stamp the bars in UTC"), dup))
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
    (None without one), the delisting flags ``delist`` (None for one
    instrument without them) and ``where``, all in the layout's row order."""

    __slots__ = ("bars", "volume", "delist", "where", "_dry")

    def __init__(self, src: dict, names, where: Where, us=None):
        self.where = where
        p = {n: frames.as_float64(src[n], n) for n in names if n in src}
        self.bars = bars(p, where, us)
        self.volume = frames.as_float64(src[VOLUME], VOLUME) if VOLUME in src else None
        self.delist = np.asarray(src["_delist"], dtype=float) if "_delist" in src else None
        self._dry = None

    @property
    def dry(self) -> np.ndarray:
        """The rows whose volume is NaN, zero or negative (found once: a sweep's settings share them)."""
        if self._dry is None:
            self._dry = _dry(self.volume)
        return self._dry


def warn(finding: Finding | None) -> None:
    """Warn at the user's call: the first frame outside the weir package."""
    if finding is None:
        return
    f, level = sys._getframe(0), 1
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(_PKG_DIR):
        f, level = f.f_back, level + 1
    warnings.warn(finding.message, WeirWarning, stacklevel=level)


# --- W0934: fills on bars with zero or missing volume -------------------------------------------------------
_NOTHING_TRADED = ("Nothing traded on those bars, so the fill price is a vendor's placeholder, often the previous "
                   "close. ")
_TAIL = _NOTHING_TRADED + "Pass `capacity=Capacity(...)` to refuse such fills (design 0021), or drop the bars"
_TAIL_CAPACITY = _NOTHING_TRADED + ("These are open fills sized by the decision bar's volume (design 0021 D1) and "
                                    "forced closes, which `capacity=` doesn't refuse; drop the bars if no trade could "
                                    "have happened there")
_TAIL_PORTFOLIO = _NOTHING_TRADED + "Drop the bars, or fill them from a source with trades"


def _fills(slots, total, where: Where, tail: str) -> Finding | None:
    """W0934 from ``slots``, the fills on dry bars, each ``(rows, price, kind,
    forced)``: their long rows, prices, a function naming the fill at position
    j, and which are forced; ``total()`` counts every fill, dry or not. At a row
    with several fills, the first slot's names the first occurrence."""
    flagged = np.concatenate([s[0] for s in slots])
    n = len(flagged)
    if not n:
        return None
    r = where.first(flagged)
    rows, price, kind, _ = next(s for s in slots if np.any(s[0] == r))
    j = int(np.flatnonzero(rows == r)[0])
    forced = sum(int(np.count_nonzero(s[3])) for s in slots)
    total = total()
    return Finding(FILL_CODE, n, (
        f"{n} of {total} fills ({100.0 * n / total:.1f}%) were on bars with zero or missing volume, first at "
        f"{where.name(r)} ({kind(j)} at {_num(price[j])}); {forced} of them {_s(forced, 'was', 'were')} forced "
        "(delisting closes or liquidations)"), tail, np.unique(flagged))


def _dry(volume) -> np.ndarray:
    return np.flatnonzero(~(volume > 0))  # NaN, zero or negative


def _present(x) -> int:
    return len(x) - int(np.count_nonzero(np.isnan(x)))


_STRATEGY_FILLS = (("entry_price", None), ("exit_price", "exit_reason"), ("exit2_price", "exit2_reason"))


def strategy_fills(col, dc: DataChecks, capacity: bool, rows=None) -> Finding | None:
    """W0934 for a strategy. ``col(name)`` is a broker column over ``rows`` (the
    long rows it holds, e.g. only those with a fill; None: every row). Entries,
    exits and second exits each count; a liquidation, and a close on a
    delisting row, are forced. Only the bars with zero or missing volume are
    read, and the fills are counted only when one of them has one."""
    from .orders import EXIT_REASONS  # orders imports this module

    if dc.volume is None:
        return None
    col = functools.cache(col)  # each column once: its dry rows, then (if any filled) its count
    k = dc.dry if rows is None else _dry(dc.volume[rows])  # positions in `rows`
    at = k if rows is None else rows[k]  # their long rows
    delisting = dc.delist[at] != 0.0 if dc.delist is not None else np.zeros(len(k), dtype=bool)
    slots = []
    for price, reason in _STRATEGY_FILLS:
        px = col(price)[k]
        m = np.flatnonzero(~np.isnan(px))
        if reason is None:
            slots.append((at[m], px[m], lambda j: "entry", np.zeros(len(m), dtype=bool)))
            continue
        why = col(reason)[k][m]
        slots.append((at[m], px[m], lambda j, why=why: EXIT_REASONS.get(why[j], "exit"),
                      (why == engine_py.LIQUIDATION) | ((why == engine_py.CLOSE) & delisting[m])))
    return _fills(slots, lambda: sum(_present(col(p)) for p, _ in _STRATEGY_FILLS), dc.where,
                  _TAIL_CAPACITY if capacity else _TAIL)


def portfolio_fills(bars, dc: DataChecks) -> Finding | None:
    """W0934 for a portfolio, from its ``bars`` (one row per long row): its
    rebalance and liquidation fills, then its delisting closes (forced, as
    liquidations are)."""
    if dc.volume is None:
        return None
    k = dc.dry
    qty, price, reason = (bars[c].to_numpy()[k] for c in ("fill_qty", "fill_price", "fill_reason"))
    m = np.flatnonzero(~np.isnan(qty))
    why = reason[m]
    d = np.flatnonzero(~np.isnan(bars["delist_qty"].to_numpy()[k]))
    slots = [(k[m], price[m], lambda j: engine_py.FILL_REASONS.get(why[j], "fill"), why != engine_py.FILL_REBALANCE),
             (k[d], bars["delist_price"].to_numpy()[k][d], lambda j: "delist", np.ones(len(d), dtype=bool))]
    return _fills(slots, lambda: sum(_present(bars[c].to_numpy()) for c in ("fill_qty", "delist_qty")), dc.where,
                  _TAIL_PORTFOLIO)


# --- weir.check_data -------------------------------------------------------------------------------------------
class CheckReport:
    """What ``weir.check_data`` found: ``ok`` (no findings), ``codes``,
    ``findings`` (a ``Finding`` per code), ``facts`` (rows, instruments,
    span, delistings, zero-volume share), and ``rows(code)``, the flagged rows
    as a frame indexed like the input. Printing it shows one line per finding
    and the facts."""

    def __init__(self, findings: list, facts: dict, take):
        self.findings = findings
        self.facts = facts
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
        lines = [head] + [f"  {x.code}  {x.summary}" for x in self.findings]
        facts = []
        if f.get("delisted") is not None:
            facts.append(f"delisted {f['delisted']} of {f['instruments']} instruments")
        if f.get("zero_volume") is not None:
            facts.append(f"zero or missing volume on {100.0 * f['zero_volume']:.1f}% of bars")
        if facts:
            lines.append("  facts  " + "; ".join(facts))
        return "\n".join(lines)


def _codes(ignore) -> frozenset:
    ignore = frozenset([ignore] if isinstance(ignore, str) else ignore)
    unknown = sorted(c for c in ignore if c not in CODES)
    if unknown:
        raise ValueError(f"ignore= names {unknown}, which weir.check_data doesn't report; its codes are {list(CODES)}")
    return ignore


def _column_names(columns) -> dict:
    names = {n: n for n in OHLC + (VOLUME,)}
    for k, v in (columns or {}).items():
        if k not in names:
            raise ValueError(f"columns= maps {k!r}, which is not one of {list(names)}: give each of them the name "
                             "it has in the data, e.g. columns={\"close\": \"Adj Close\"}")
        names[k] = v
    return names


def check_data(data, *, columns=None, ignore=(), strict=False) -> CheckReport:
    """Check data before (or without) writing a program (design 0028).

    ``data`` is anything a backtest takes: one instrument's frame (pandas,
    Polars, Arrow, or a dict of arrays), a long panel indexed by (timestamp,
    instrument), or a dict of wide frames. Columns are found by name
    (``open``, ``high``, ``low``, ``close``, ``volume``); ``columns=`` maps
    other names, e.g. ``{"close": "Adj Close"}``.

    Runs W0930 (bars sharing a timestamp: one instrument with a
    DatetimeIndex), W0931-W0933 (broken bars) and, on a panel, W0901
    (probably survivor-only), and returns a ``CheckReport``. It doesn't warn:
    the call is the request. ``ignore=`` drops codes from the report;
    ``strict=True`` raises a ``ValueError`` listing every finding instead."""
    ignore = _codes(ignore)
    names = _column_names(columns)
    kind = panel.kind(data, {})
    us = None
    if kind is not None:
        long = panel.from_long(data, {}) if kind == panel.LONG else panel.from_wide(data, {})
        g = panel.grid(long)  # the panel's own errors: a duplicate pair, an instrument's rows out of order
        src, where = long.src, Where.of_panel(long, g)
        T, N = g.shape
        first = g.first_rows
        facts = {"rows": len(long), "instruments": N,
                 "start": long.level0[first[0]] if T else None, "end": long.level0[first[-1]] if T else None,
                 "delisted": int(np.count_nonzero(g.last < T - 1 - max(1, T // 100)))}
        survivor = panel.survivor_only(g)
        extra = [] if survivor is None else [_survivor(survivor, N)]

        def take(rows):
            if kind == panel.LONG:
                return data.iloc[rows]
            return _frame({k: src[names[k]] for k in names if names[k] in src}, rows, long.index[rows])
    else:
        src, index = frames.source(data)
        where = Where.single(index)
        if is_datetime(index) and len(index):
            us = clock.to_us(index, "the index")
        facts = {"rows": None, "instruments": None, "start": index[0] if us is not None else None,
                 "end": index[-1] if us is not None else None, "delisted": None}
        extra = []

        def take(rows):
            if hasattr(data, "iloc"):
                return data.iloc[rows]
            return _frame({k: src[names[k]] for k in names if names[k] in src}, rows, rows)
    p = {k: frames.as_float64(src[names[k]], names[k]) for k in OHLC if names[k] in src}
    if not p:
        raise ValueError(f"weir.check_data found none of the columns {[names[k] for k in OHLC]} in the data; map "
                         "yours with columns=, e.g. columns={\"close\": \"Adj Close\"}")
    facts["rows"] = len(next(iter(p.values())))
    volume = frames.as_float64(src[names[VOLUME]], names[VOLUME]) if names[VOLUME] in src else None
    facts["zero_volume"] = (float(np.count_nonzero(~(volume > 0))) / len(volume)
                            if volume is not None and len(volume) else None)
    found = [f for f in extra + bars(p, where, us) if f.code not in ignore]
    report = CheckReport(found, facts, take)
    if strict and found:
        raise ValueError("weir.check_data found:\n" + "\n".join(f"  {f.message}" for f in found))
    return report


def _survivor(message: str, n: int) -> Finding:
    """W0901's message (``panel.survivor_only``) as a finding: the same text, cut into summary and advice."""
    summary, advice = message.split(": ", 1)[1].split(". ", 1)
    return Finding(SURVIVOR_CODE, n, summary, advice, np.zeros(0, dtype=np.int64))


def is_datetime(index) -> bool:
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(index, pd.DatetimeIndex)


def _frame(cols: dict, rows, index):
    import pandas as pd
    return pd.DataFrame({k: frames.as_float64(v, k)[rows] for k, v in cols.items()}, index=index)

