"""Futures as a chain of contracts, with causal rolls (design 0038).

A futures contract stops trading on a fixed date, so holding exposure for
longer means rolling: leaving the expiring contract for the next. Weir takes
each contract's own bars and a table of the contracts with their expiries, and
builds what a program reads itself, one row at a time, from what is known at
that row::

    import weir.futures as wf

    chain = wf.Chain(bars, wf.NQ.listing("2024-06", "2027-06"))   # bars: long format, one row per contract and bar
    nq = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(days=8, at="08:30"), bar="1h")

    @signal(futures=nq)
    def trend(t: Time, close: Price) -> Bool:
        a = adjusted(close)                       # the roll-adjusted series: no jump at a roll, no lookahead
        return a > ema(a, 50)

    trend.backtest(chain)

- **Specs** (``Spec``; ``NQ``, ``MNQ``, ``ES``, ``MES`` ship): the point value,
  the tick, the listed months and the expiry rule. ``Spec.listing(start, end)``
  gives the contract table.
- **The chain stage** (``ChainStage``, D1): per row, the held contract's bar is
  the program's raw ``open`` ... ``volume``, ``chain_volume`` is the held and
  next contracts' volume, and each roll is an 0020 ``roll`` action with factor
  ``r = next close / held close`` at the decision bar, effective at the fill
  bar's start and known at the decision bar's end, which 0020's ``adjust``
  kernel applies to ``adjusted()`` (D3).
- **Roll rules** (``Roll``, D2): ``before_expiry`` (the default), ``volume`` and
  ``open_interest``, each deciding at a bar's close from what is known then,
  never rolling back, with a backstop before the contract's deadline (W0964).
- **W0240** (D4): in a futures program, a raw price level carried across rows
  (``lag(low, 5)``) is refused at compile time: after a roll it would be the old
  contract's. ``as_traded(lag(adjusted(low), 5))`` is the fix.
- **W0241** (D6): a ``point_value`` or tick that disagrees with the spec.

Design 0038's phase 1 builds the chain and the signals in the Python engine.
Trading the roll in the broker (phase 2), the Rust engine and saved programs
(phase 3) are later phases: until phase 2 a strategy holding a position across
a roll keeps the old contract's levels against the new contract's prices, and
W0217 says so.

**Provisional** (design 0042, D5): the names in ``__all__`` are public, but they, ``futures=`` and what needs it
(``roll_costs=``, ``roll_fill=``, ``contracts=``, ``with_futures()``, ``Margin.per_contract()``) may change in a 1.x
feature release, with a changelog entry. Saved futures programs and their snapshots keep working, with the same
outputs. Everything else in this module is private and may change in any release.
"""

from __future__ import annotations

import bisect
import datetime as _dt
import math
import os
import struct
import warnings

import numpy as np

from . import durations, panel
from .clock import time_index
from .diagnostics import WeirWarning

# CME's month codes
MONTH_CODES = "FGHJKMNQUVXZ"
# the range `listing` covers by default: the same fixed range as 0018's exchange calendars (0018 §13)
LISTING_START = (2000, 1)
LISTING_END = (2035, 12)
DAY_US = 86_400_000_000
# the program's raw inputs that change contract at a roll (W0240's contract-level mark, §3.5)
RAW = ("open", "high", "low", "close", "volume")
PRICES = ("open", "high", "low", "close")



def _warn(message: str) -> None:
    from .engine_py import _user_stacklevel
    warnings.warn(message, WeirWarning, stacklevel=_user_stacklevel())


# --- expiries -----------------------------------------------------------------------------------------------------
def _calendar(calendar):
    from . import calendars as cals
    return cals.resolve(calendar, "UTC") if not isinstance(calendar, cals.Calendar) else calendar


def _is_trading_date(cal, day: _dt.date) -> bool:
    return bool(cal.sessions(day, day))


def cme_equity_index_expiry(year: int, month: int, calendar="CMES") -> int:
    """The last trade of a CME equity index future (NQ, MNQ, ES, MES): the third Friday of the month at 09:30 New
    York time, or, if that Friday is not a CME trading date, the trading date before it (``calendar``, 0018's
    ``"CMES"`` by default). UTC microseconds. The time is the end of trading: the last bar that can trade is the
    one whose end is at or before it."""
    from . import calendars as cals
    cal = _calendar(calendar)
    first = _dt.date(year, month, 1)
    day = first + _dt.timedelta(days=(4 - first.weekday()) % 7 + 14)
    for _ in range(10):
        if _is_trading_date(cal, day):
            break
        day -= _dt.timedelta(days=1)
    else:
        raise ValueError(f"no CME trading date in the ten days up to the third Friday of {year}-{month:02d}")
    return cals.instant(day, _dt.timedelta(hours=9, minutes=30), cals.zone("America/New_York"))


# --- specs ----------------------------------------------------------------------------------------------------------
def _month(v, what) -> tuple:
    if isinstance(v, tuple) and len(v) == 2:
        return int(v[0]), int(v[1])
    if isinstance(v, (_dt.date, _dt.datetime)):
        return v.year, v.month
    s = str(v).strip()
    try:
        y, m = s.split("-")[:2]
        y, m = int(y), int(m)
    except ValueError:
        raise ValueError(f"`{what}` is a month, \"YYYY-MM\", not {v!r}") from None
    if not 1 <= m <= 12:
        raise ValueError(f"`{what}` is a month, \"YYYY-MM\", not {v!r}")
    return y, m


class Spec:
    """A futures contract's specification (design 0038, §3.1, D6).

    ``root`` (``"NQ"``), ``point_value`` (money per point of price, per contract), ``tick`` (the price grid),
    ``months`` (the listed months as CME's codes, ``"HMUZ"`` for quarterly), ``expiry`` (a function ``(year,
    month, calendar) -> UTC µs`` of the last trade), ``calendar`` (the exchange's sessions, 0018's ``"CMES"`` by
    default; a :class:`weir.Calendar` works without ``exchange_calendars``)."""

    def __init__(self, root: str, *, point_value: float, tick, months: str = "HMUZ", expiry=None,
                 calendar="CMES"):
        from .units import decimal_fraction
        if not isinstance(root, str) or not root:
            raise ValueError("a spec needs a `root`, e.g. \"NQ\"")
        pv = float(point_value)
        if not (math.isfinite(pv) and pv > 0):
            raise ValueError(f"`point_value` must be finite and positive, not {point_value!r}")
        tk = decimal_fraction(tick)
        if tk <= 0:
            raise ValueError(f"`tick` must be positive, not {tick!r}")
        bad = [c for c in months if c not in MONTH_CODES]
        if bad or not months:
            raise ValueError(f"`months` are CME month codes ({MONTH_CODES}), not {months!r}")
        self.root, self.point_value, self.tick = root, pv, tk
        self.months = "".join(sorted(set(months), key=MONTH_CODES.index))
        self.expiry = expiry
        self.calendar = calendar

    def __repr__(self) -> str:
        return f"Spec({self.root!r}, point_value={self.point_value}, tick={float(self.tick)}, months={self.months!r})"

    def contract(self, year: int, month: int) -> str:
        """The contract's name: root, month code, two-digit year (``NQH25``)."""
        return f"{self.root}{MONTH_CODES[month - 1]}{year % 100:02d}"

    def listing(self, start=None, end=None, *, calendar=None):
        """The contract table (§3.1): one row per contract whose month is in ``[start, end]`` (``"YYYY-MM"``,
        2000-01 to 2035-12 by default), ordered by ``last_trade``: ``contract``, ``last_trade`` (UTC µs) and
        ``first_notice`` (NaN: a cash-settled contract has none). ``calendar`` overrides the spec's for the
        expiry rule."""
        import pandas as pd
        if self.expiry is None:
            raise ValueError(f"spec {self.root!r} has no `expiry` function: give the contract table yourself "
                             "(`contract`, `last_trade`, and optionally `first_notice`)")
        y0, m0 = LISTING_START if start is None else _month(start, "start")
        y1, m1 = LISTING_END if end is None else _month(end, "end")
        cal = calendar if calendar is not None else self.calendar
        rows = []
        for y in range(y0, y1 + 1):
            for m in range(1, 13):
                if (y, m) < (y0, m0) or (y, m) > (y1, m1) or MONTH_CODES[m - 1] not in self.months:
                    continue
                rows.append((self.contract(y, m), int(self.expiry(y, m, cal)), np.nan))
        out = pd.DataFrame(rows, columns=["contract", "last_trade", "first_notice"])
        out = out.sort_values("last_trade", kind="stable").reset_index(drop=True)
        out.attrs["root"] = self.root
        return out


NQ = Spec("NQ", point_value=20.0, tick=0.25, months="HMUZ", expiry=cme_equity_index_expiry)
MNQ = Spec("MNQ", point_value=2.0, tick=0.25, months="HMUZ", expiry=cme_equity_index_expiry)
ES = Spec("ES", point_value=50.0, tick=0.25, months="HMUZ", expiry=cme_equity_index_expiry)
MES = Spec("MES", point_value=5.0, tick=0.25, months="HMUZ", expiry=cme_equity_index_expiry)


# --- roll rules ------------------------------------------------------------------------------------------------
def _tod_us(text, what) -> int:
    from .calendars import _tod
    td = _tod(text, what)
    return int(td // _dt.timedelta(microseconds=1))


class Roll:
    """When to roll (design 0038, D2, §3.3). Every rule decides at a bar's close from what is known then, trades
    at the next open, never rolls back, and has a backstop: if it hasn't fired by the end of the session
    ``exit_before`` sessions before the one holding the contract's deadline, the roll is decided at the last bar
    ending by then (W0964). With ``exit_before=0`` that is the last bar ending by the deadline itself, and a
    position is closed (W0967) rather than rolled when the roll would fill at the deadline or after it. With 1 or
    more, a roll that would is decided one bar earlier: a deadline between two sessions, or at an open.

    - ``Roll.before_expiry(days=8, at="08:30")`` (the default): on the calendar date ``days`` before the last
      trade (the trading date before it if it isn't one), at the first bar whose end reaches ``at`` in the
      calendar's time zone (Chicago for CME); ``at="session_end"`` decides on that date's session's last bar.
    - ``Roll.volume(confirm=1)``: when the next contract's volume over a completed session is above the held
      one's, for ``confirm`` sessions in a row.
    - ``Roll.open_interest(confirm=1, published="08:30")``: the same with open interest, read only once
      published. A per-row ``open_interest`` column has no publication time: a value is read as known at
      ``published`` on the trading date after its own (W0965); an event table with ``known_at`` is read as
      given.

    ``KINDS``, ``at_us``, ``published_us`` and ``key()`` are private."""

    KINDS = ("before_expiry", "volume", "open_interest")

    def __init__(self, kind, *, days=8, at="08:30", confirm=1, exit_before=1, published="08:30"):
        if kind not in self.KINDS:
            raise ValueError(f"unknown roll rule {kind!r}: one of {list(self.KINDS)}")
        for name, v, lo in (("days", days, 0), ("confirm", confirm, 1), ("exit_before", exit_before, 0)):
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < lo:
                raise ValueError(f"`{name}` is a whole number of at least {lo}, not {v!r}")
        self.kind, self.days, self.confirm, self.exit_before = kind, int(days), int(confirm), int(exit_before)
        self.at = at
        self.at_us = None if at == "session_end" else _tod_us(at, "at")
        self.published = published
        self.published_us = _tod_us(published, "published")

    @classmethod
    def before_expiry(cls, days=8, at="08:30", *, exit_before=1) -> "Roll":
        return cls("before_expiry", days=days, at=at, exit_before=exit_before)

    @classmethod
    def volume(cls, confirm=1, *, exit_before=1) -> "Roll":
        return cls("volume", confirm=confirm, exit_before=exit_before)

    @classmethod
    def open_interest(cls, confirm=1, *, exit_before=1, published="08:30") -> "Roll":
        return cls("open_interest", confirm=confirm, exit_before=exit_before, published=published)

    def __repr__(self) -> str:
        if self.kind == "before_expiry":
            return f"Roll.before_expiry(days={self.days}, at={self.at!r}, exit_before={self.exit_before})"
        extra = f", published={self.published!r}" if self.kind == "open_interest" else ""
        return f"Roll.{self.kind}(confirm={self.confirm}, exit_before={self.exit_before}{extra})"

    def key(self) -> tuple:
        return (self.kind, self.days, self.at, self.confirm, self.exit_before, self.published)


def _bar_us(bar) -> int:
    if bar is None:
        raise ValueError("`Futures` needs `bar=`, the bar length (\"1h\", \"15min\", \"1D\"): the roll rules and the "
                         "backstop decide on the bar whose end reaches an instant (design 0038, §3.3)")
    try:
        us = durations.parse(bar)
    except durations.DurationError as e:
        raise ValueError(f"`bar={bar!r}`: a bar length such as \"1h\", \"15min\" or \"1D\": {e.hint}") from None
    if DAY_US % us != 0:
        raise ValueError(f"`bar={bar!r}`: a bar length such as \"1h\", \"15min\" or \"1D\", which divides a "
                         "day evenly")
    return us


class Futures:
    """What a program trades (design 0038): ``@signal(futures=Futures(NQ, roll=..., bar="1h"))`` or
    ``@strategy(futures=...)``. ``spec`` sets the point value of every size and the tick of the raw prices (D6);
    ``roll`` is the rule (``Roll.before_expiry()`` by default); ``bar`` the bar length, which the rules need;
    ``calendar`` overrides the spec's (``"CMES"``).

    ``bar_us`` and ``resolved_calendar()`` are private."""

    def __init__(self, spec: Spec, roll: Roll | None = None, *, bar=None, calendar=None):
        if not isinstance(spec, Spec):
            raise TypeError(f"`Futures` takes a `Spec` (`weir.futures.NQ`, ...), not {type(spec).__name__}")
        roll = Roll.before_expiry() if roll is None else roll
        if not isinstance(roll, Roll):
            raise TypeError(f"`roll=` takes a `Roll` (`Roll.before_expiry()`, ...), not {type(roll).__name__}")
        self.spec, self.roll, self.bar = spec, roll, bar
        self.bar_us = _bar_us(bar)
        self.calendar = spec.calendar if calendar is None else calendar

    def __repr__(self) -> str:
        return f"Futures({self.spec.root}, roll={self.roll!r}, bar={self.bar!r})"

    def resolved_calendar(self):
        return _calendar(self.calendar)


# --- the chain: each contract's bars and the contract table ------------------------------------------------------
def _table(table):
    """The contract table as arrays ``(names, last_trade, first_notice, root)``, ordered by ``last_trade``."""
    import pandas as pd
    if isinstance(table, dict):
        table = pd.DataFrame(table)
    if not hasattr(table, "columns"):
        raise TypeError(f"a contract table is a DataFrame (`Spec.listing(...)`), not {type(table).__name__}")
    for need in ("contract", "last_trade"):
        if need not in table.columns:
            raise KeyError(f"a contract table needs columns `contract` and `last_trade` (and optionally "
                           f"`first_notice`); missing `{need}`")
    _one_column_each(table, ("contract", "last_trade", "first_notice"), "the contract table")
    names = [str(c) for c in table["contract"].tolist()]
    if len(set(names)) != len(names):
        dup = next(n for n in names if names.count(n) > 1)
        raise ValueError(f"the contract table lists {dup!r} twice")
    last = _instants(table["last_trade"], "last_trade")
    fn = (_instants(table["first_notice"], "first_notice") if "first_notice" in table.columns
          else np.full(len(names), np.nan))
    if np.isnan(last).any():
        raise ValueError(f"the contract table has no `last_trade` for {names[int(np.argmax(np.isnan(last)))]!r}")
    order = np.argsort(last, kind="stable")
    if len(set(last.tolist())) != len(last):
        raise ValueError("two contracts of the table have the same `last_trade`: the chain is ordered by it")
    return [names[i] for i in order], last[order], fn[order], table.attrs.get("root") if hasattr(table, "attrs") \
        else None


def _one_column_each(table, names, of: str) -> None:
    """Refuse a column of ``names`` that ``table`` (``of``, for the error) has more than once."""
    from .frames import one_column
    for c in names:
        if c in table.columns:
            one_column(table[c], c, of)


def _instants(values, what) -> np.ndarray:
    import pandas as pd

    from .clock import to_us
    s = pd.Series(values)
    if s.dtype.kind in "iuf":
        return s.to_numpy(dtype=np.float64)
    out = np.full(len(s), np.nan)
    present = s.notna().to_numpy()
    if present.any():
        number = present & s.map(lambda v: isinstance(v, (int, float, np.integer, np.floating))
                                 and not isinstance(v, bool)).to_numpy(dtype=bool)
        out[number] = np.asarray(s[number].tolist(), dtype=np.float64)  # microseconds, also beside datetimes
        present = present & ~number
    if present.any():
        idx = pd.DatetimeIndex(pd.to_datetime(s[present].tolist()))
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        out[present] = to_us(idx, what)
    return out


class Chain:
    """A futures chain (design 0038, §5.2): each contract's own bars, in long format, and the contract table.

    ``bars``: a pandas DataFrame with columns ``t`` (bar start; or a DatetimeIndex), ``contract``, ``open``,
    ``high``, ``low``, ``close``, ``volume`` and optionally ``open_interest`` (for ``Roll.open_interest``), one
    row per contract and bar on a shared bar grid. ``table``: the contract table (``Spec.listing``).
    ``open_interest``: an event table (``contract``, ``known_at``, ``open_interest``) with real publication
    times, instead of a column.

    Checked at load, each error naming the contract and the row: a duplicate ``(t, contract)``, a contract
    absent from the table, a bar starting at or after its contract's last trade. A contract that should be held
    and has no bars at all, and a price off the spec's tick grid, are refused when the chain is run.

    ``k``, ``t``, ``times``, ``starts``, ``values``, ``source_row``, ``with_bars``, ``last_trade``,
    ``first_notice``, ``oi_column``, ``oi_events`` and ``row()`` are private."""

    def __init__(self, bars, table, *, open_interest=None):
        import pandas as pd
        self.contracts, self.last_trade, self.first_notice, self.root = _table(table)
        index_of = {c: i for i, c in enumerate(self.contracts)}
        df = bars if isinstance(bars, pd.DataFrame) else pd.DataFrame(bars)
        if "t" not in df.columns:
            df = df.set_axis(time_index(df.index))
            if not isinstance(df.index, pd.DatetimeIndex):
                raise KeyError("chain bars need a `t` column (each bar's start) or a DatetimeIndex")
            df = df.reset_index(names="t") if df.index.name != "t" else df.reset_index()
        for need in ("contract", *PRICES):
            if need not in df.columns:
                raise KeyError(f"chain bars need columns `t`, `contract`, `open`, `high`, `low`, `close` and "
                               f"`volume`; missing `{need}`")
        _one_column_each(df, ("t", "contract", *RAW, "open_interest"), "the table of the chain's bars")
        t = _instants(df["t"], "t")
        if np.isnan(t).any():
            raise ValueError(f"chain bars: row {int(np.argmax(np.isnan(t)))} has no time")
        names = [str(c) for c in df["contract"].tolist()]
        unknown = [i for i, c in enumerate(names) if c not in index_of]
        if unknown:
            i = unknown[0]
            raise ValueError(f"chain bars: row {i} is a bar of {names[i]!r}, which isn't in the contract table")
        k = np.array([index_of[c] for c in names], dtype=np.int64)
        late = np.flatnonzero(t >= self.last_trade[k])
        if len(late):
            i = int(late[0])
            raise ValueError(f"chain bars: row {i}, a bar of {names[i]!r} at {_iso(t[i])}, starts at or after the "
                             f"contract's last trade ({_iso(self.last_trade[k[i]])})")
        order = np.lexsort((k, t))
        ts, ks = t[order], k[order]
        dup = np.flatnonzero((ts[1:] == ts[:-1]) & (ks[1:] == ks[:-1]))
        if len(dup):
            i = int(order[dup[0] + 1])
            raise ValueError(f"chain bars: row {i} repeats the bar of {names[i]!r} at {_iso(t[i])}")
        cols = {c: (pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)[order]
                    if c in df.columns else np.full(len(df), np.nan))
                for c in (*RAW, "open_interest")}
        self.oi_column = "open_interest" in df.columns
        self.t, self.k, self.source_row = ts, ks, order
        self.values = cols
        self.times, starts = np.unique(ts, return_index=True)
        self.starts = np.r_[starts, len(ts)]
        self.with_bars = set(int(x) for x in np.unique(ks))
        self.oi_events = None
        if open_interest is not None:
            oi = open_interest if isinstance(open_interest, pd.DataFrame) else pd.DataFrame(open_interest)
            for need in ("contract", "known_at", "open_interest"):
                if need not in oi.columns:
                    raise KeyError(f"an open-interest table needs columns `contract`, `known_at` and "
                                   f"`open_interest`; missing `{need}`")
            _one_column_each(oi, ("contract", "known_at", "open_interest"), "the open-interest table")
            on = [str(c) for c in oi["contract"].tolist()]
            bad = [i for i, c in enumerate(on) if c not in index_of]
            if bad:
                raise ValueError(f"open-interest table: row {bad[0]} is for {on[bad[0]]!r}, which isn't in the "
                                 "contract table")
            known = _instants(oi["known_at"], "known_at")
            if np.isnan(known).any():
                raise ValueError(f"open-interest table: row {int(np.argmax(np.isnan(known)))} has no `known_at`")
            self.oi_events = (known, np.array([index_of[c] for c in on], dtype=np.int64),
                              pd.to_numeric(oi["open_interest"], errors="coerce").to_numpy(dtype=np.float64))

    def __len__(self) -> int:
        return len(self.times)

    def __repr__(self) -> str:
        return f"<Chain {len(self.t)} bars of {len(self.with_bars)} contracts, {len(self.contracts)} listed>"

    def row(self, i: int) -> dict:
        """The bars at the chain's ``i``-th time: ``{contract index: (open, high, low, close, volume)}``."""
        a, b = self.starts[i], self.starts[i + 1]
        v = self.values
        return {int(self.k[j]): (v["open"][j], v["high"][j], v["low"][j], v["close"][j], v["volume"][j])
                for j in range(a, b)}

    @classmethod
    def from_frames(cls, frames: dict, table, *, open_interest=None) -> "Chain":
        """A chain from one DataFrame per contract (``{"NQZ26": df, ...}``), each indexed by bar start or with a
        ``t`` column."""
        import pandas as pd
        parts = []
        for name, df in frames.items():
            d = df.copy()
            if "t" not in d.columns:
                d = d.reset_index(names="t") if d.index.name != "t" else d.reset_index()
            d["contract"] = name
            parts.append(d)
        return cls(pd.concat(parts, ignore_index=True), table, open_interest=open_interest)

    @classmethod
    def from_csv(cls, paths, table, *, open_interest=None) -> "Chain":
        """A chain from CSV files: one long file (with a ``contract`` column), or one file per contract named after
        it (``NQZ26.csv``), each with a ``t`` column or the time as its first column."""
        import pandas as pd
        if isinstance(paths, (str, os.PathLike)):
            paths = [paths]
        frames = {}
        long = []
        for p in paths:
            d = pd.read_csv(p)
            if "t" not in d.columns:
                d = d.rename(columns={d.columns[0]: "t"})
            if "contract" in d.columns:
                long.append(d)
            else:
                frames[os.path.splitext(os.path.basename(str(p)))[0]] = d
        parts = long + [d.assign(contract=n) for n, d in frames.items()]
        return cls(pd.concat(parts, ignore_index=True), table, open_interest=open_interest)


def _iso(us) -> str:
    import pandas as pd
    return str(pd.Timestamp(int(us), unit="us", tz="UTC"))


# --- the chain stage ---------------------------------------------------------------------------------------------
class _Sessions:
    """The calendar's sessions, loaded a year at a time: ``(open, close, label)`` sorted by label."""

    def __init__(self, cal):
        self.cal = cal
        self.years: set = set()
        self.opens: list = []
        self.closes: list = []
        self.labels: list = []
        self.breaks: dict = {}  # close -> its session's break, (start, end), if it has one

    def _load(self, year: int) -> None:
        if year in self.years:
            return
        self.years.add(year)
        new = self.cal.sessions(_dt.date(year, 1, 1), _dt.date(year, 12, 31))
        rows = sorted(set(zip(self.labels, self.opens, self.closes)) | {(s[4], s[0], s[1]) for s in new})
        self.labels = [r[0] for r in rows]
        self.opens = [r[1] for r in rows]
        self.closes = [r[2] for r in rows]
        self.breaks.update({s[1]: (s[2], s[3]) for s in new if s[2] is not None})

    def _around(self, us) -> None:
        y = (_dt.datetime(1970, 1, 1) + _dt.timedelta(microseconds=int(us))).year
        for k in (y - 1, y, y + 1):
            self._load(k)

    def first_closing_after(self, us) -> int:
        """The index of the first session whose close is after ``us``: the session holding ``us``, or the next."""
        self._around(us)
        i = bisect.bisect_right(self.closes, us)
        if i >= len(self.closes):
            self._load(max(self.years) + 1)
            i = bisect.bisect_right(self.closes, us)
        if i >= len(self.closes):
            raise ValueError(f"the calendar has no session after {_iso(us)}")
        return i

    def next_open(self, us: float) -> float:
        """``us`` itself inside a session, else when trading starts again after it: at the next session's open, or the
        end of the break. ``us`` too where the calendar has no later session."""
        try:
            i = self.first_closing_after(us)
        except ValueError:
            return us
        start, end = self.breaks.get(self.closes[i], (math.inf, -math.inf))
        return float(max(us, self.opens[i], end if start <= us else us))

    def first_closing_at_or_after(self, us) -> int:
        self._around(us)
        i = bisect.bisect_left(self.closes, us)
        if i >= len(self.closes):
            raise ValueError(f"the calendar has no session ending at or after {_iso(us)}")
        return i

    def label_index(self, day: _dt.date):
        from .calendars import days
        self._around(self._noon(day))
        d = days(day)
        i = bisect.bisect_left(self.labels, d)
        return i if i < len(self.labels) and self.labels[i] == d else None

    @staticmethod
    def _noon(day: _dt.date) -> int:
        return int((_dt.datetime(day.year, day.month, day.day, 12) - _dt.datetime(1970, 1, 1))
                   // _dt.timedelta(microseconds=1))

    def date_of(self, i: int) -> _dt.date:
        return _dt.date(1970, 1, 1) + _dt.timedelta(days=int(self.labels[i]))


class ChainStage:
    """The per-row state machine of design 0038, §3.2–§3.3: which contract is held, the roll rule's counters, a
    pending roll. ``update(t, bars)`` takes one row's contract bars (``{contract index: (open, high, low, close,
    volume)}``) and returns the program's inputs for the row, or None when neither the held nor the next
    contract has a bar there (the row doesn't reach the program). ``open_interest(known_at, k, value)`` gives it
    an open-interest value as it becomes known. The Python reference, which the Rust engine will mirror (phase
    3); a backtest steps it over a :class:`Chain`, and live will step it over each update's contract bars."""

    def __init__(self, futures: Futures, contracts, last_trade, first_notice, *, has_bars=None):
        from . import calendars as cals
        self.f, self.rule, self.bar = futures, futures.roll, futures.bar_us
        self.daily = futures.bar_us >= DAY_US  # a daily bar ends at its session's close, not 24 hours on
        self.last_t = None
        self.cal = futures.resolved_calendar()
        self.zone = cals.zone(self.cal.tz)
        self.sessions = _Sessions(self.cal)
        self.names = list(contracts)
        self.last_trade = np.asarray(last_trade, dtype=np.float64)
        self.first_notice = np.asarray(first_notice, dtype=np.float64)
        self.deadline = np.where(np.isnan(self.first_notice), self.last_trade, self.first_notice)
        self._cutoff: dict = {}
        self._instant: dict = {}
        self._near: dict = {}
        self.has_bars = has_bars  # a backtest's check that each contract held has bars (None: live, unchecked)
        n = len(self.names)
        self.oi = np.full(n, np.nan)       # the latest visible open interest of each contract
        self.oi_known = np.full(n, -np.inf)
        self.held = -1
        self.pending = None   # a decided roll: dict(r, row, t, known_at, forced, reason)
        self.wanted = False   # the rule fired, the decision waits for two positive closes (W0966)
        self.expire_next = False
        self.expired = False
        self.count = 0        # sessions in a row with next > held (volume, open interest)
        self.acc = None       # (session index, held sum, next sum, partial)
        self.row = -1
        self.rolls: list = []
        self.forced = self.deferred = self.carried = 0
        self.first_forced = self.first_deferred = self.first_carried = None

    # -- the table's instants ------------------------------------------------------------------------------------
    def cutoff(self, k: int) -> float:
        """The backstop's cutoff (§3.3): ``session_cutoff``, or the deadline when that is earlier (``exit_before=0``:
        the deadline's own session ends after it)."""
        return min(self.session_cutoff(k), float(self.deadline[k]))

    def session_cutoff(self, k: int) -> float:
        """The end of the session ``exit_before`` sessions before the session that holds the contract's deadline, as a
        saved program's file has it."""
        if k not in self._cutoff:
            i = self.sessions.first_closing_at_or_after(self.deadline[k])
            j = i - self.rule.exit_before
            if j < 0:
                raise ValueError(f"the calendar has no session {self.rule.exit_before} before {self.names[k]}'s "
                                 "deadline")
            self._cutoff[k] = float(self.sessions.closes[j])
        return self._cutoff[k]

    def roll_instant(self, k: int) -> float:
        """``before_expiry``'s instant for contract ``k`` (§3.3): ``at`` on the calendar date ``days`` before the
        last trade (in the calendar's zone), moved to the trading date before it if it isn't one;
        ``at="session_end"``: that date's session's close."""
        from . import calendars as cals
        if k not in self._instant:
            day = cals.local(int(self.last_trade[k]), self.zone).date() - _dt.timedelta(days=self.rule.days)
            i = None
            for _ in range(15):
                i = self.sessions.label_index(day)
                if i is not None:
                    break
                day -= _dt.timedelta(days=1)
            if i is None:
                raise ValueError(f"no trading date in the two weeks before {self.names[k]}'s roll date")
            if self.rule.at_us is None:
                self._instant[k] = float(self.sessions.closes[i])
            else:
                self._instant[k] = float(cals.instant(day, _dt.timedelta(microseconds=self.rule.at_us), self.zone))
        return self._instant[k]

    def later_open(self, t, k: int, ahead: int) -> float:
        """When the bar ``ahead`` bars after the one at ``t`` starts: 1, where a roll decided at this row's close fills;
        2, where one decided at the next close would. Bars start inside the calendar's sessions, so the night, the
        weekend or a holiday may come between two. Any time from contract ``k``'s deadline on may stand for a later
        one."""
        s = self.sessions
        for _ in range(ahead):
            if self.daily:
                i = s.first_closing_after(t)  # first: it may load more of the calendar
                t = float(s.closes[i])
            else:
                t = t + self.bar
            if t >= self.deadline[k]:
                break
            t = s.next_open(t)
        return t

    def far(self, t, k: int) -> bool:
        """Whether the row at ``t`` comes before the third session before the one that holds contract ``k``'s deadline.
        Then ``must_roll`` and ``last_chance`` need no look at the calendar on every row: two bars later, and at that
        bar's end, it is still before the deadline, as each of the three sessions between is at least a bar long.
        Never true for daily bars, or where a session between is shorter than a bar."""
        near = self._near.get(k)
        if near is None:
            near, s = -math.inf, self.sessions
            if not self.daily:
                try:
                    i = s.first_closing_at_or_after(self.deadline[k])
                except ValueError:   # the calendar ends before the deadline
                    i = 0
                if i >= 3 and all(s.closes[j] - s.opens[j] >= self.bar for j in range(i - 3, i)):
                    near = float(s.opens[i - 3])
            self._near[k] = near
        return bool(t < near)

    def must_roll(self, t, k: int) -> bool:
        """Whether the backstop decides the roll of contract ``k`` at this row's close (§3.3): the next bar would end
        after the cutoff, or, where the deadline comes between two sessions or at an open, a roll decided at the next
        close would fill too late."""
        cutoff, deadline = self.cutoff(k), self.deadline[k]
        if self.end(t, 1) > cutoff:
            return True
        if self.far(t, k):
            return False
        if cutoff < deadline:
            return bool(self.later_open(t, k, 2) >= deadline)
        return bool(self.end(self.later_open(t, k, 1)) > deadline)  # `exit_before=0`: the next bar, after a break too

    def last_chance(self, t, k: int, waiting: bool) -> bool:
        """Whether the bar after the row at ``t`` is the last on which contract ``k`` can be closed before its deadline
        (§3.3). ``waiting``: a roll's fill waits, or there is no next contract; then the bar after that one must also
        end by the deadline. Otherwise the backstop may still decide a roll at the next bar's close, if its fill, at
        the open after it, comes before the deadline."""
        if self.far(t, k):
            return False
        at = self.later_open(t, k, 2)
        return bool(at >= self.deadline[k] or (waiting and self.end(at) > self.deadline[k]))

    def _next(self, k: int):
        return k + 1 if k + 1 < len(self.names) else None

    def _check_bars(self, k: int, t) -> None:
        if self.has_bars is not None and k not in self.has_bars:
            raise ValueError(f"the chain has no bars of {self.names[k]}, which is the contract held from "
                             f"{_iso(t)} (row {self.row}): a gap in the chain")

    def _check_next(self, n: int, t) -> None:
        """A backtest's check that the contract to roll into has bars when a later one does (a gap in the chain);
        a chain whose data simply ends is not a gap."""
        if self.has_bars is not None and n not in self.has_bars and max(self.has_bars) > n:
            raise ValueError(f"the chain has no bars of {self.names[n]}, which is the contract held after "
                             f"{self.names[n - 1]} from {_iso(t)} (row {self.row}): a gap in the chain")

    # -- open interest ---------------------------------------------------------------------------------------------
    def open_interest(self, known_at: float, k: int, value: float) -> None:
        """An open-interest value of contract ``k`` that becomes known at ``known_at``; the stage reads it from the
        first row whose end reaches ``known_at``, and a later ``known_at`` replaces an earlier one."""
        if known_at >= self.oi_known[k]:
            self.oi_known[k], self.oi[k] = known_at, value

    def oi_known_at(self, t: float) -> float:
        """A per-row open-interest value's publication time (W0965): ``published`` on the trading date after the
        one whose session holds ``t``."""
        from . import calendars as cals
        i = self.sessions.first_closing_after(t)
        nxt = self.sessions.date_of(i + 1)
        return float(cals.instant(nxt, _dt.timedelta(microseconds=self.rule.published_us), self.zone))

    # -- one row -----------------------------------------------------------------------------------------------------
    def end(self, t: float, ahead: int = 0) -> float:
        """The end of the bar ``ahead`` bars after the one starting at ``t``: ``t + (ahead + 1) · bar``, or for
        daily bars the close of the session ``ahead`` sessions after the one holding ``t`` (a CME session is 23
        hours long, and the week has a gap, so a daily bar doesn't end 24 hours after it starts)."""
        if self.daily:
            self.sessions.first_closing_after(t + (ahead + 7) * DAY_US)  # loads the sessions after it
            i = self.sessions.first_closing_after(t)
            return float(self.sessions.closes[i + ahead])
        return t + (ahead + 1) * self.bar

    def check_spacing(self, prev: float, t: float, what: str) -> None:
        """Rows closer than ``bar`` (two in one session, for daily bars) would make the rules and the actions'
        ``known_at`` read a bar's end too late, a lookahead: refused, as design 0023 refuses them for event
        inputs."""
        if self.daily:
            self.check_daily(t, what)
            if t > prev and self.sessions.first_closing_after(prev) == self.sessions.first_closing_after(t):
                d = self.sessions.date_of(self.sessions.first_closing_after(t))
                raise ValueError(f"{what}: the daily bars at {_iso(prev)} and {_iso(t)} are both in the session of "
                                 f"trading date {d}, but bar={self.f.bar!r} declares one bar per session: a shorter "
                                 "bar would make the roll rules read a bar's end, and what is known then, too late "
                                 "(design 0038, §3.3)")
        elif t > prev and t - prev < self.bar:
            raise ValueError(f"{what}: bars at {_iso(prev)} and {_iso(t)} are {(t - prev) / 60e6:g} minutes apart, "
                             f"closer than the chain's bar={self.f.bar!r}: `bar=` must be the bars' length, or the "
                             "roll rules would read a bar's end, and what is known then, too late (design 0038, "
                             "§3.3)")

    def check_daily(self, t: float, what: str) -> None:
        """A daily bar must start inside a session of the calendar (or at its open): one that starts between two
        sessions, on a date the calendar has no session for (a vendor's bar on a day the calendar calls a
        holiday), has no session to end with, and reading it as the next session's would put two bars in it."""
        from . import calendars as cals
        i = self.sessions.first_closing_after(t)
        if t < self.sessions.opens[i]:
            day = cals.local(int(t), self.zone)
            raise ValueError(f"{what}: the daily bar at {_iso(t)} ({day:%Y-%m-%d %H:%M} in {self.cal.tz}) starts "
                             f"between two sessions of the calendar {self.cal.name!r}: it has no session from the "
                             f"close before it to the next open, {_iso(self.sessions.opens[i])} (trading date "
                             f"{self.sessions.date_of(i)}). If the exchange traded that day, give `Futures(..., "
                             "calendar=)` a calendar with that session; otherwise leave the bar out")

    def update(self, t: float, bars: dict):
        t = float(t)
        if self.held < 0:
            self.held = self._initial(t)
            self.row += 1
            self._check_bars(self.held, t)
            self.row -= 1
        h, n = self.held, self._next(self.held)
        hb, nb = bars.get(h), (bars.get(n) if n is not None else None)
        if hb is None and nb is None:
            return None
        if self.last_t is not None:
            self.check_spacing(self.last_t, t, "chain rows")
        elif self.daily:
            self.check_daily(t, "chain rows")
        self.last_t = t
        self.row += 1
        nan = math.nan
        roll, old_open = 1.0, nan
        after_expiry = False  # design 0038, phase 2: a fill after an expiry, flagged for the broker (`_expire` 2)
        filled = False
        # 1. the fill of a pending roll, at the first row where both contracts have an open (§3.2)
        if self.pending is not None:
            ho = hb[0] if hb is not None else nan
            no = nb[0] if nb is not None else nan
            if (not self.expired and math.isfinite(ho) and math.isfinite(no)) or (self.expired and math.isfinite(no)):
                p = self.pending
                if not p["known_at"] <= t:  # the roll must be known when it takes effect
                    raise ValueError(f"a roll decided at {_iso(p['t'])} is known at {_iso(p['known_at'])}, after "
                                     f"its fill bar at {_iso(t)}: the chain's bars are closer than bar={self.f.bar!r}")
                old_open = ho if not self.expired else nan
                after_expiry, filled = self.expired, True
                roll = p["r"]
                p.update(fill_row=self.row, fill_t=t, effective=t)
                self.rolls.append(p)
                self.pending = None
                self.expire_next = self.expired = False
                self.held = h = n
                n = self._next(h)
                hb, nb = nb, (bars.get(n) if n is not None else None)
                self.count, self.wanted = 0, False
                self.acc = (self.sessions.first_closing_after(t), 0.0, 0.0, True)  # this session: partial
                self._check_bars(h, t)
            else:
                self.carried += 1
                self.first_carried = self.row if self.first_carried is None else self.first_carried
                self.pending["carried"] += 1
        o, hi, lo, c, v = hb if hb is not None else (nan,) * 5
        nv = nb[4] if nb is not None else nan
        chain_volume = nan if (math.isnan(v) and math.isnan(nv)) else (0.0 if math.isnan(v) else v) + \
            (0.0 if math.isnan(nv) else nv)
        if t >= self.deadline[h] and not filled and not self.expired:
            self.expire_next = True  # rows missing up to the deadline: closed on the first one after them
        expire = 1.0 if self.expire_next else (2.0 if after_expiry else 0.0)
        if self.expire_next:
            self.expire_next, self.expired = False, True
        margin_close = c
        # 2. the decision, at the row's close (§3.3)
        if self.pending is None and n is not None:
            fired = self._rule(t, h, n, hb, nb)
            self.wanted = self.wanted or fired
            backstop = self.must_roll(t, h)
            if self.wanted or backstop:
                self._check_next(n, t)
                nc = nb[3] if nb is not None else nan
                if c > 0.0 and nc > 0.0 and math.isfinite(c) and math.isfinite(nc):
                    forced = backstop and not self.wanted
                    self._decide(t, nc / c, forced, "backstop" if forced else "rule")
                elif backstop:
                    self._decide(t, nan, True, "backstop, no factor")
                else:
                    self.deferred += 1
                    self.first_deferred = self.row if self.first_deferred is None else self.first_deferred
        # 3. a position that can't be rolled in time is closed at the next open (§3.3, `_expire`)
        if not self.expire_next and not self.expired and self.last_chance(t, h, self.pending is not None or n is None):
            self.expire_next = True
        return {"t": t, "open": o, "high": hi, "low": lo, "close": c, "volume": v, "chain_volume": chain_volume,
                "_roll": roll, "_roll_old_open": old_open, "_contract": float(h), "_margin_close": margin_close,
                "_expire": expire}

    # -- snapshots (design 0038, phase 3): Rust's `Stage::save`, byte for byte ----------------------------------------
    _REASONS = ("rule", "backstop", "backstop, no factor")

    def _save_roll(self, w, p, filled) -> None:
        if p is None:
            w.bool(False)
            return
        w.bool(True)
        w.f64(float(p["from"]))
        w.f64(float(p["r"]))
        w.f64(float(p["row"]))
        w.f64(float(p["t"]))
        w.f64(float(p["known_at"]))
        w.bool(bool(p["forced"]))
        w.u8(self._REASONS.index(p["reason"]))
        w.f64(float(p["carried"]))
        w.f64(float(p["fill_row"]) if filled else 0.0)
        w.f64(float(p["fill_t"]) if filled else math.nan)

    def save(self, w) -> None:
        w.f64(float(self.held))
        w.f64(float(self.row))
        w.f64(math.nan if self.last_t is None else float(self.last_t))
        w.bool(self.wanted)
        w.bool(self.expire_next)
        w.bool(self.expired)
        w.f64(float(self.count))
        if self.acc is None:
            w.bool(False)
        else:
            s, sh, sn, partial = self.acc
            w.bool(True)
            w.f64(float(self.sessions.closes[s]))
            w.f64(float(sh))
            w.f64(float(sn))
            w.bool(partial)
        for v in (self.forced, self.deferred, self.carried):
            w.f64(float(v))
        for v in (self.first_forced, self.first_deferred, self.first_carried):
            w.f64(-1.0 if v is None else float(v))
        self._save_roll(w, self.pending, False)
        self._save_roll(w, self.rolls[-1] if self.rolls else None, True)
        for o, k in zip(self.oi, self.oi_known):
            w.f64(float(o))
            w.f64(float(k))

    _STATE = ("last_t", "held", "wanted", "expire_next", "expired", "count", "acc", "row", "forced", "deferred",
              "carried", "first_forced", "first_deferred", "first_carried")

    def backup(self):
        """What a live row may change, for ``restore`` when the row is refused: a refused row leaves the stage as it
        was (Rust's `ChainLive` keeps a copy of its core the same way)."""
        return ({n: getattr(self, n) for n in self._STATE}, None if self.pending is None else dict(self.pending),
                list(self.rolls), self.rolls[-1].copy() if self.rolls else None, self.oi.copy(), self.oi_known.copy())

    def restore(self, b) -> None:
        state, pending, rolls, last, oi, known = b
        for n, v in state.items():
            setattr(self, n, v)
        self.pending, self.rolls, self.oi, self.oi_known = pending, rolls, oi, known
        if last is not None:
            rolls[-1] = last

    @staticmethod
    def _whole(v, lo, hi) -> bool:
        """Rust's `chain::whole`: a whole number in ``[lo, hi)`` as a snapshot writes one (never ``-0.0``)."""
        return v == math.floor(v) and lo <= v < hi and not (v == 0.0 and math.copysign(1.0, v) < 0)

    def _load_roll(self, r, filled):
        if not r.bool():
            return None
        f = r.f64()
        r.check(self._whole(f, 0, len(self.names) - 1), "a chain's roll out of range")
        p = {"from": int(f), "to": int(f) + 1, "r": r.f64(), "row": r.f64(), "t": r.f64(), "known_at": r.f64(),
             "forced": r.bool()}
        code = r.u8()
        r.check(code < 3, "a chain's roll reason out of range")
        p["reason"] = self._REASONS[code]
        p["carried"] = r.f64()
        fill_row, fill_t = r.f64(), r.f64()
        r.check(all(self._whole(v, 0, 2.0 ** 53) for v in (p["row"], p["carried"], fill_row)),
                "a chain's roll out of range")
        p["row"], p["carried"] = int(p["row"]), int(p["carried"])
        if filled:
            p.update(fill_row=int(fill_row), fill_t=fill_t, effective=fill_t)
        return p

    def load(self, r) -> None:
        held, row, last_t = r.f64(), r.f64(), r.f64()
        r.check(self._whole(held, -1, len(self.names)), "a chain's held contract out of range")
        r.check(self._whole(row, -1, 2.0 ** 53), "a chain's row out of range")
        self.held, self.row = int(held), int(row)
        self.last_t = None if math.isnan(last_t) else last_t
        self.wanted, self.expire_next, self.expired = r.bool(), r.bool(), r.bool()
        count = r.f64()
        r.check(self._whole(count, 0, 2.0 ** 53), "a chain's count out of range")
        self.count = int(count)
        if r.bool():
            close, sh, sn, partial = r.f64(), r.f64(), r.f64(), r.bool()
            try:  # a session's close (its identity), as Rust checks it
                s = self.sessions.first_closing_at_or_after(close) if math.isfinite(close) else None
                ok = s is not None and float(self.sessions.closes[s]) == close
            except (ValueError, IndexError, OverflowError):
                ok = False
            r.check(ok, "a chain's session isn't one of its calendar's")
            self.acc = (s, sh, sn, partial)
        else:
            self.acc = None
        counts = [r.f64() for _ in range(3)]
        r.check(all(self._whole(v, 0, 2.0 ** 53) for v in counts), "a chain's counter out of range")
        self.forced, self.deferred, self.carried = (int(v) for v in counts)
        firsts = [r.f64() for _ in range(3)]
        r.check(all(self._whole(v, -1, 2.0 ** 53) for v in firsts), "a chain's row out of range")
        self.first_forced, self.first_deferred, self.first_carried = (None if v < 0 else int(v) for v in firsts)
        self.pending = self._load_roll(r, False)
        last = self._load_roll(r, True)
        self.rolls = [] if last is None else [last]
        for k in range(len(self.names)):
            self.oi[k], self.oi_known[k] = r.f64(), r.f64()

    def _initial(self, t: float) -> int:
        """The contract held at the first row: the first of the table whose backstop cutoff is after the row's
        end."""
        for k in range(len(self.names)):
            if self.deadline[k] > t and self.cutoff(k) > self.end(t):
                return k
        raise ValueError(f"no contract of the table can be held at {_iso(t)}: every one's roll cutoff has passed")

    def _decide(self, t, r, forced, reason) -> None:
        self.pending = {"from": self.held, "to": self.held + 1, "r": r, "row": self.row, "t": t,
                        "known_at": self.end(t), "forced": forced, "reason": reason, "carried": 0}
        self.wanted = False
        if forced:
            self.forced += 1
            self.first_forced = self.row if self.first_forced is None else self.first_forced

    def _rule(self, t, h, n, hb, nb) -> bool:
        """Whether the rule fires at this row's close (before the positive-close check)."""
        rule = self.rule
        if rule.kind == "before_expiry":
            return self.end(t) >= self.roll_instant(h)
        fired = False
        s = self.sessions.first_closing_after(t)
        if self.acc is not None and self.acc[0] != s:
            fired = self._session_done(t) or fired
        if self.acc is None:
            self.acc = (s, 0.0, 0.0, False)
        hv = hb[4] if hb is not None else math.nan
        nv = nb[4] if nb is not None else math.nan
        _, sh, sn, partial = self.acc
        self.acc = (s, sh + (0.0 if math.isnan(hv) else hv), sn + (0.0 if math.isnan(nv) else nv), partial)
        if self.end(t) >= self.sessions.closes[s]:
            fired = self._session_done(t) or fired
        return fired

    def _session_done(self, t) -> bool:
        """A completed session (§3.3): compare next with held (volume summed over the session; the latest open
        interest known by this row's end), count sessions in a row, fire after ``confirm``."""
        _, sh, sn, partial = self.acc
        self.acc = None
        if partial:
            return False
        h, n = self.held, self.held + 1
        if self.rule.kind == "volume":
            up = sn > sh
        else:
            up = bool(self.oi[n] > self.oi[h])
        self.count = self.count + 1 if up else 0
        return self.count >= self.rule.confirm


# --- a backtest's run of the stage -------------------------------------------------------------------------------
class StageRun:
    """A chain stepped through the stage: ``frame`` (the program's inputs and the stage's other outputs, indexed
    by bar start), ``actions`` (the rolls as 0020 ``roll`` actions, in the ``actions`` event input's form),
    ``rolls`` (the schedule: one row per roll) and the warnings' counts.

    ``names``, ``oi_column``, ``first_forced``, ``first_deferred``, ``first_carried`` and ``first_expired`` are
    private."""

    def __init__(self, frame, actions, rolls, stage, oi_column):
        self.frame, self.actions, self.rolls = frame, actions, rolls
        self.forced, self.deferred, self.carried = stage.forced, stage.deferred, stage.carried
        self.first_forced, self.first_deferred = stage.first_forced, stage.first_deferred
        self.first_carried = stage.first_carried
        self.oi_column = oi_column
        self.names = list(stage.names)
        # a strategy's run (design 0038, phase 2): each roll leg the broker filled, the entries whose size rounded to
        # 0 contracts, and the positions closed at an expiry (W0967); empty for a signal
        self.fills = None
        self.zero_size = 0
        self.expired = 0

    def __repr__(self) -> str:
        return (f"<StageRun {len(self.frame)} rows, {len(self.rolls)} rolls ({self.forced} forced), "
                f"{self.deferred} bars deferred, {self.carried} carried>")


def check_grid(chain: Chain, spec: Spec) -> None:
    """The chain's prices on the spec's tick grid (0002 D8), each error naming the contract and the bar."""
    from .ticks import tick_counts
    for c in PRICES:
        v = chain.values[c]
        try:
            tick_counts(v, spec.tick, c)
        except ValueError as e:
            j = e.row
            raise _off_grid(c, chain.contracts[chain.k[j]], chain.t[j], float(v[j]), spec) from None


def _off_grid(c: str, name: str, t: float, v: float, spec: Spec) -> ValueError:
    """The refusal of a price off the tick grid, in a backtest and live."""
    return ValueError(f"chain bars: the {c} of {name} at {_iso(t)} is {v!r}, off {spec.root}'s tick grid "
                      f"({float(spec.tick)})")


def run(futures: Futures, chain: Chain, *, check: bool = True) -> StageRun:
    """Step ``chain`` through the chain stage (``ChainStage``), as a backtest does."""
    import pandas as pd
    stage, oi = _prepare(futures, chain, check)
    order = None if oi is None else np.argsort(oi[0], kind="stable")
    j = 0
    rows = []
    for i in range(len(chain)):
        t = float(chain.times[i])
        if oi is not None:
            while j < len(order) and oi[0][order[j]] <= stage.end(t):
                q = order[j]
                stage.open_interest(oi[0][q], int(oi[1][q]), oi[2][q])
                j += 1
        out = stage.update(t, chain.row(i))
        if out is not None:
            rows.append(out)
    cols = ["t", *RAW, "chain_volume", "_roll", "_roll_old_open", "_contract", "_margin_close", "_expire"]
    frame = pd.DataFrame({c: np.array([r[c] for r in rows], dtype=np.float64) for c in cols})
    return _stage_run(futures, chain, frame, [{**p, "from": p["from"], "to": p["to"]} for p in stage.rolls], stage,
                      oi)


def _prepare(futures: Futures, chain: Chain, check: bool = True):
    """The chain's checks (the root, the tick grid, each contract's bars at least `bar` apart), and the open
    interest a `Roll.open_interest` rule reads as ``(known_at, contract, value)``: the stage that would run it."""
    if not isinstance(chain, Chain):
        raise TypeError(f"a futures program runs on a `weir.futures.Chain`, not {type(chain).__name__}")
    if chain.root is not None and chain.root != futures.spec.root:
        raise ValueError(f"the chain's contract table is {chain.root}'s, but the program trades {futures.spec.root}")
    if check:
        check_grid(chain, futures.spec)
    stage = ChainStage(futures, chain.contracts, chain.last_trade, chain.first_notice,
                       has_bars=chain.with_bars if check else None)
    for k in chain.with_bars:  # each contract's own bars at least `bar` apart (one per session for daily bars)
        tk = chain.t[chain.k == k]
        if stage.daily and len(tk):
            stage.check_daily(float(tk[0]), f"chain bars of {chain.contracts[k]}")
        for a, b in zip(tk[:-1], tk[1:]):
            stage.check_spacing(float(a), float(b), f"chain bars of {chain.contracts[k]}")
    oi = None
    if futures.roll.kind == "open_interest":
        if chain.oi_events is not None:
            oi = chain.oi_events
        elif chain.oi_column:
            v = chain.values["open_interest"]
            have = np.flatnonzero(np.isfinite(v))
            known = np.array([stage.oi_known_at(chain.t[j]) for j in have], dtype=np.float64)
            oi = (known, chain.k[have], v[have])
        else:
            raise KeyError("`Roll.open_interest` needs open interest: an `open_interest` column in the chain's bars, "
                           "or `Chain(..., open_interest=table)` with `contract`, `known_at` and `open_interest`")
    return stage, oi


def _stage_run(futures, chain, frame, rolls, stage, oi) -> "StageRun":
    """A ``StageRun`` from the stage's rows (``frame``, a ``t`` column first) and its filled rolls (dicts with
    ``from``, ``to``, ``r``, ``row``, ``t``, ``known_at``, ``forced``, ``reason``, ``carried``, ``fill_row``,
    ``fill_t``)."""
    import pandas as pd
    frame = frame.copy()
    frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop("t").astype(np.int64), unit="us", utc=True), name="t")
    names = list(chain.contracts)
    table = pd.DataFrame([{"from": names[p["from"]], "to": names[p["to"]], "decided": _ts(p["t"]),
                           "filled": _ts(p["fill_t"]), "decided_row": p["row"], "filled_row": p["fill_row"],
                           "factor": p["r"], "forced": p["forced"], "reason": p["reason"],
                           "carried": p["carried"]} for p in rolls],
                         columns=["from", "to", "decided", "filled", "decided_row", "filled_row", "factor", "forced",
                                  "reason", "carried"])
    actions = pd.DataFrame({
        "known_at": np.array([p["known_at"] for p in rolls], dtype=np.int64),
        "effective": np.array([p["fill_t"] for p in rolls], dtype=np.float64),
        "split": np.ones(len(rolls)), "cash": np.zeros(len(rolls)),
        "roll": np.array([p["r"] for p in rolls], dtype=np.float64)})
    return StageRun(frame, actions, table, stage, oi is not None and chain.oi_events is None)


def table_key(table) -> tuple:
    """A contract table's identity, for a program's cache of engine programs (design 0038, phase 3)."""
    names, last, first = table_arrays(table) if not isinstance(table, tuple) else table
    return (tuple(names), np.asarray(last, dtype=np.float64).tobytes(), np.asarray(first, dtype=np.float64).tobytes())


def engine_program(program, engine, table):
    """``program``'s engine program (a Rust ``RustProgram``, or a ``PyProgram``) on contract table ``table``."""
    program._chain_table = table if isinstance(table, tuple) else table_arrays(table)
    try:
        return program._program(engine)
    finally:
        program._chain_table = None


def live_program(program, engine, table):
    """:func:`engine_program` for a live object. On the Rust engine the chain's rows go straight to the stream, so
    a program with calendar fields (``hour(t, tz)``, ``session_end``) runs on its saved form, whose tables the engine
    computes them from. Python can't feed them in there. Both forms have one fingerprint (LUC-119)."""
    if engine is None or not program.ir.derived:
        return engine_program(program, engine, table)
    key = (engine.__name__, "live", table_key(table))
    if key not in program._programs:
        program._programs[key] = engine.RustProgram(program.ir, program._calendar_saved_text(table_arrays(table)))
    return program._programs[key]


def run_rust(futures: Futures, chain: Chain, program) -> "StageRun":
    """The Rust engine's chain stage over ``chain`` (``Program::run_chain``), as a ``StageRun``: the same columns,
    rolls and counts as :func:`run`, bit for bit."""
    import types

    import pandas as pd

    from . import engine_rust as er
    _, oi = _prepare(futures, chain, True)
    prog = engine_program(program, er, chain)
    try:
        out = er.run_chain(prog, len(chain.contracts), chain.t, chain.k, [chain.values[c] for c in RAW], oi)
    except (ValueError, KeyError):
        run(futures, chain)  # the Python stage refuses the same chain, naming the contract and row as it always has
        raise
    cols = ["t", *RAW, "chain_volume", "_roll", "_roll_old_open", "_contract", "_margin_close", "_expire"]
    frame = pd.DataFrame({c: out["columns"][j] for j, c in enumerate(cols)})
    rolls = []
    for v in out["rolls"][:out["n_filled"]]:
        rolls.append({"from": int(v[0]), "to": int(v[1]), "r": float(v[2]), "row": int(v[3]), "t": float(v[4]),
                      "known_at": float(v[5]), "forced": bool(v[6]), "reason": er.ROLL_REASONS[int(v[7])],
                      "carried": int(v[8]), "fill_row": int(v[9]), "fill_t": float(v[10])})
    c = out["counts"]
    first = [None if math.isnan(x) else int(x) for x in c[3:6]]
    stage = types.SimpleNamespace(forced=int(c[0]), deferred=int(c[1]), carried=int(c[2]), first_forced=first[0],
                                  first_deferred=first[1], first_carried=first[2], names=list(chain.contracts))
    return _stage_run(futures, chain, frame, rolls, stage, oi)


def _ts(us):
    import pandas as pd
    return pd.Timestamp(int(us), unit="us", tz="UTC")


# --- the chain in the IR (design 0038, phase 3) -----------------------------------------------------------------
ROLL_KINDS = {"before_expiry": 0, "volume": 1, "open_interest": 2}
STAGE_OUTPUTS = ("t", *RAW, "chain_volume", "_roll", "_roll_old_open", "_contract", "_margin_close", "_expire",
                 "_roll_known")


def program_table(futures: Futures):
    """The program's own contract table (design 0038, phase 3, decision 2): the spec's listing over 2000 to 2035,
    clipped to its calendar's range, as ``(names, last_trade, first_notice)``. ``save()``, ``saved_ir()``,
    ``to_text()`` (so fingerprints and sweeps' keys) and ``live()`` use it; ``backtest(chain)`` uses the chain's own
    table. A contract whose expiry the calendar can't place (past its range) is left out."""
    import pandas as pd
    spec = futures.spec
    if spec.expiry is None:
        raise ValueError(f"spec {spec.root!r} has no `expiry` function, so it has no default contract table: "
                         "give one (`live(contracts=table)`, `save(path, contracts=table)`)")
    cal = futures.resolved_calendar()
    y0, m0 = max(LISTING_START, (cal.start.year, cal.start.month))
    y1, m1 = min(LISTING_END, (cal.end.year, cal.end.month))
    rows = []
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if (y, m) < (y0, m0) or (y, m) > (y1, m1) or MONTH_CODES[m - 1] not in spec.months:
                continue
            try:
                lt = int(spec.expiry(y, m, futures.calendar))
            except Exception:  # noqa: BLE001 -- an expiry the calendar can't place: not listed
                continue
            rows.append((spec.contract(y, m), lt, np.nan))
    if not rows:
        raise ValueError(f"{spec.root}'s calendar places no contract's expiry between 2000 and 2035")
    tb = pd.DataFrame(rows, columns=["contract", "last_trade", "first_notice"])
    tb = tb.sort_values("last_trade", kind="stable").reset_index(drop=True)
    tb.attrs["root"] = spec.root
    return tb


def table_arrays(table):
    """``(names, last_trade, first_notice)`` of a contract table (a DataFrame, a dict or a ``Chain``)."""
    if isinstance(table, tuple):
        return list(table[0]), np.asarray(table[1], dtype=np.float64), np.asarray(table[2], dtype=np.float64)
    if isinstance(table, Chain):
        return list(table.contracts), np.asarray(table.last_trade, dtype=np.float64), \
            np.asarray(table.first_notice, dtype=np.float64)
    names, last, first, _ = _table(table)
    return names, last, first


def _whole(v) -> str:
    return "nan" if not math.isfinite(v) else str(int(v))


def chain_lines(futures: Futures, names, last, first, calendar_id: int) -> list:
    """The IR's ``chain`` section (IR 26): the rule, the bar, the calendar table it reads, the spec's tick, and one
    ``contract`` line per contract of the table with every instant the stage needs worked out here, so the Rust
    engine does no time-zone arithmetic (as design 0037's flat-by tables)::

        chain <kind> <bar µs> <calendar id> <confirm> <exit_before> <published µs> <tick p> <tick q> <n>
        contract <k> <name> <last_trade> <first_notice|nan> <cutoff|nan> <roll instant|nan>

    ``kind`` is 0 ``before_expiry``, 1 ``volume``, 2 ``open_interest``. A cutoff or roll instant the calendar
    can't place is ``nan``: the stage raises if it ever needs it, as the Python stage does."""
    rule = futures.roll
    stage = ChainStage(futures, names, last, first)
    tick = futures.spec.tick
    out = [f"chain {ROLL_KINDS[rule.kind]} {int(futures.bar_us)} {calendar_id} {rule.confirm} {rule.exit_before} "
           f"{int(rule.published_us)} {tick.numerator} {tick.denominator} {len(names)}"]
    for k, name in enumerate(names):
        if any(ch.isspace() for ch in name) or not name:
            raise ValueError(f"a contract's name can't hold a space: {name!r}")
        try:
            cutoff = stage.session_cutoff(k)
        except ValueError:
            cutoff = math.nan
        inst = math.nan
        if rule.kind == "before_expiry":
            try:
                inst = stage.roll_instant(k)
            except ValueError:
                inst = math.nan
        out.append(f"contract {k} {name} {_whole(float(last[k]))} {_whole(float(first[k]))} {_whole(cutoff)} "
                   f"{_whole(inst)}")
    return out


def calendar_table(futures: Futures):
    """The ``"1D"`` table of the chain's calendar (its sessions), which the IR's ``chain`` section names."""
    from . import calendars as cals
    return cals.table_for(futures.resolved_calendar(), "1D", 0.0)


def warn_run(name: str, r: StageRun, held_nofactor: int = 0) -> None:
    """The stage's runtime warnings, once per backtest with the count and the first row (design 0038, §11). A
    strategy that held a position across a roll with no factor is told so in W0964 (``held_nofactor``): its broker
    rolled it with a factor of 1, so its average price and levels kept the old contract's values."""
    if r.forced:
        nofactor = int((r.rolls["reason"] == "backstop, no factor").sum()) if len(r.rolls) else 0
        why = (f"; {nofactor} with no factor (a non-positive or missing close at the backstop: the roll has no "
               "ratio, so the adjusted series is NaN from its fill)" if nofactor else "")
        if held_nofactor:
            why += (f"; a position was held across {held_nofactor} of them, and the broker rolled it with a factor "
                    "of 1: its average price, stop, target and waiting orders kept the old contract's values "
                    "against the new contract's prices")
        _warn(f"W0964: `{name}`: {r.forced} roll{'s' if r.forced > 1 else ''} forced by the backstop (the first "
              f"decided on row {r.first_forced}): the roll rule hadn't fired by the end of the session before the "
              f"contract's deadline{why}")
    if r.oi_column:
        _warn(f"W0965: `{name}`: open interest read from a per-row column, which has no publication time: each "
              "value is read as known at the start of the next trading date's regular hours, as the exchange "
              "publishes it; give `Chain(..., open_interest=table)` with real `known_at` times to change that")
    if r.deferred:
        _warn(f"W0966: `{name}`: a roll decision waited {r.deferred} bar{'s' if r.deferred > 1 else ''} (the first "
              f"on row {r.first_deferred}) for a positive close of both the held and the next contract, which "
              "the roll's factor needs")
    if r.carried:
        _warn(f"W0969: `{name}`: a roll's fill waited {r.carried} bar{'s' if r.carried > 1 else ''} (the first on "
              f"row {r.first_carried}) for an open of both contracts; the old contract stayed the one held")


def held_warning(name: str, what: str) -> str:
    """W0217 for a futures strategy (design 0038, phase 1): a position or a waiting order held across a roll."""
    return (f"W0217: `{name}` held a position, or had an order waiting, across {what}: the broker doesn't roll a "
            "futures position yet (design 0038's phase 2), so from the roll's fill bar the position keeps the old "
            "contract's average price, stop and target against the new contract's prices, and an order sized or "
            "priced before it fills in the new contract; flatten and cancel before the roll, or read the results "
            "as a stitched series'")


# --- a program on a chain ----------------------------------------------------------------------------------------
def backtest(program, data, engine, cols):
    """``program.backtest(chain)`` for a program declared with ``futures=`` (design 0038), or
    ``program.backtest(live.log)``, which takes the stage's logged columns as given."""
    from .compiler import _engine
    eng = _engine(engine, program.ir)
    if _is_log(data):
        if "actions" in cols:
            raise ValueError(f"`{program.name}` trades a futures chain, whose rolls are its only actions: leave "
                             "`actions=` out (the log's `_roll` and `_roll_known` give them)")
        return replay(program, data, cols, eng)
    if not isinstance(data, Chain):
        raise TypeError(f"`{program.name}` trades futures (`futures=`): pass a `weir.futures.Chain` (each "
                        f"contract's bars and the contract table), not {type(data).__name__}")
    if "actions" in cols:
        raise ValueError(f"`{program.name}` trades a futures chain, whose rolls are its only actions: leave "
                         "`actions=` out (the chain stage computes them)")
    r = run(program.futures, data) if eng is None else run_rust(program.futures, data, program)
    out = program_on(program, r.frame, r.actions, cols, eng, data)
    strategy = hasattr(out, "bars")
    held = 0
    if strategy:  # design 0038, phase 2: the trade table's roll columns, the roll legs, the zero sizes
        held = finish(program, out, r)
    warn_run(program.name, r, held)
    if strategy:
        warn_strategy(program.name, r)
    return out


STAGE_COLUMNS = ("_roll", "_roll_old_open", "_expire")


def fill_rows(frame) -> np.ndarray:
    """The rows where a roll fills: a factor other than 1, the old contract's open given, or (after an expiry) the
    next contract held from this row. A factor of exactly 1 (no carry) is a roll all the same."""
    r = frame["_roll"].to_numpy(dtype=np.float64)
    oo = frame["_roll_old_open"].to_numpy(dtype=np.float64)
    ex = frame["_expire"].to_numpy(dtype=np.float64)
    return np.flatnonzero((r != 1.0) | ~np.isnan(oo) | (ex == 2.0))
LOG_COLUMNS = ("_roll", "_roll_old_open", "_contract", "_margin_close", "_expire", "_roll_known")


def _is_log(data) -> bool:
    """Whether ``data`` is a futures live log: a DataFrame indexed by time with the stage's columns."""
    cols = getattr(data, "columns", None)
    return cols is not None and all(c in cols for c in LOG_COLUMNS)


def program_on(program, frame, actions, cols, eng=None, table=None):
    """Run ``program`` on the stage's rows (``frame``: the program's inputs and the stage's other outputs), taking
    every stage column as given: a backtest on a chain, and ``backtest(live.log)`` (design 0038, §3.2's log)."""
    rows, args = _stage_args(program, frame, actions, cols)
    program._on_chain = True
    if eng is not None and table is not None:  # the engine program on the chain's own table (decision 2)
        program._chain_table = table_arrays(table)
    try:
        return program.backtest(rows, engine="python" if eng is None else "rust", **args)
    finally:
        program._on_chain = False
        program._chain_table = None


def _takes_actions(program) -> bool:
    """Whether ``program`` reads the rolls' actions: it calls ``adjusted()``, even if nothing uses the result."""
    return any(decl.actions for _, decl in program.event_inputs)


def _stage_args(program, frame, actions, cols) -> tuple:
    """What ``program`` takes of the stage's rows: (the frame of its raw inputs, its other inputs by name)."""
    inputs = [n for n, _ in program.inputs]
    keep = [c for c in (*RAW, "chain_volume") if c in inputs]
    args = dict(cols)
    if _takes_actions(program):
        args["actions"] = RollActions(actions)
    if getattr(program, "splits", False):  # design 0020's split broker (bit 1): a chain has no splits, q = 1
        args["_split"] = np.ones(len(frame))
    for c in STAGE_COLUMNS + ("_margin_close",):
        if c in inputs:
            args[c] = frame[c].to_numpy(dtype=np.float64)
    return frame[keep], args


def rows_layout(program, res, frame, cols):
    """``program``'s layout on the stage's rows ``frame`` (``res.futures.frame``), for ``res.excursions(frame)``: the
    stage's columns as :func:`program_on` passed them, and the rolls' actions of the run ``res`` is of."""
    actions = getattr(getattr(res, "futures", None), "actions", None)
    if actions is None and _takes_actions(program):
        actions = _log_actions(frame)
    rows, args = _stage_args(program, frame, actions, cols)
    program._on_chain = True
    try:
        return program._prepare_single(rows, args)
    finally:
        program._on_chain = False


def sweep_layout(program, chain, cols, engine):
    """``weir.sweep``'s layout of a futures program on ``chain`` (design 0038, phase 3): the chain stage's rows and
    columns, laid out as :func:`program_on` passes them to the program, once per chain and rule."""
    from .compiler import _engine
    if not isinstance(chain, Chain):
        raise TypeError(f"`{program.name}` trades futures (`futures=`): sweep it on a `weir.futures.Chain`, not "
                        f"{type(chain).__name__}")
    if "actions" in cols:
        raise ValueError(f"`{program.name}` trades a futures chain, whose rolls are its only actions: leave "
                         "`actions=` out (the chain stage computes them)")
    eng = _engine(engine, program.ir)
    r = run(program.futures, chain) if eng is None else run_rust(program.futures, chain, program)
    inputs = [n for n, _ in program.inputs]
    keep = [c for c in (*RAW, "chain_volume") if c in inputs]
    args = dict(cols)
    if _takes_actions(program):
        args["actions"] = RollActions(r.actions)
    if getattr(program, "splits", False):
        args["_split"] = np.ones(len(r.frame))
    for c in STAGE_COLUMNS + ("_margin_close",):
        if c in inputs:
            args[c] = r.frame[c].to_numpy(dtype=np.float64)
    program._on_chain = True
    try:
        return program._prepare(r.frame[keep], args)
    finally:
        program._on_chain = False


def finish(program, res, r: StageRun) -> int:
    """A strategy's result on a chain: ``res.futures`` (the run, with each roll leg in ``fills``, the zero sizes and
    the expiries) and the trade table's ``rolls``, ``roll_costs``, ``entry_contract`` and ``exit_contract``
    (§4.2). Returns the rolls with no factor a position was held across (for W0964)."""
    import pandas as pd
    res.futures = r
    bars = res.bars
    frame = r.frame
    n = len(bars)
    old = bars["roll_old_price"].to_numpy(dtype=np.float64)
    new = bars["roll_new_price"].to_numpy(dtype=np.float64)
    cost = bars["roll_cost"].to_numpy(dtype=np.float64)
    pos = bars["position"].to_numpy(dtype=np.float64)
    units = bars["roll_qty"].to_numpy(dtype=np.float64) if "roll_qty" in bars else None
    contract = frame["_contract"].to_numpy(dtype=np.float64).astype(np.int64)
    rolled = ~np.isnan(old)
    prev = {int(i): int(contract[i - 1]) if i > 0 else int(contract[i]) for i in fill_rows(frame)}
    legs = []
    for i in np.flatnonzero(rolled):
        q = float(pos[i - 1]) if i > 0 else 0.0  # the position held into the bar: a roll keeps its count
        if units is not None:  # design 0036, phase 5: a part may have closed at the old contract's open first
            q = float(units[i])
        side = 1.0 if q > 0 else -1.0
        t = bars.index[i]
        legs.append({"t": t, "row": int(i), "contract": r.names[prev[int(i)]], "side": -side, "qty": abs(q),
                     "price": float(old[i]), "reason": "roll"})
        legs.append({"t": t, "row": int(i), "contract": r.names[int(contract[i])], "side": side, "qty": abs(q),
                     "price": float(new[i]), "reason": "roll"})
    r.fills = pd.DataFrame(legs, columns=["t", "row", "contract", "side", "qty", "price", "reason"])
    r.zero_size = int(np.nansum(bars["zero_size"].to_numpy(dtype=np.float64)))
    reasons = bars["exit_reason"].to_numpy(dtype=np.float64)
    r.expired = int((reasons == 11.0).sum())
    for k in ("exit2_reason", "exit3_reason", "exit4_reason"):
        if k in bars:
            r.expired += int((bars[k].to_numpy(dtype=np.float64) == 11.0).sum())
    r.first_expired = int(np.flatnonzero(reasons == 11.0)[0]) if (reasons == 11.0).any() else None
    tr = res.trades
    rolls_n, rcost, ec, xc = [], [], [], []
    for e, x in zip(tr["entry_bar"].to_numpy(), tr["exit_bar"].to_numpy()):
        e, x = int(e), int(x)
        rolls_n.append(int(rolled[e + 1:x + 1].sum()))
        rcost.append(float(np.nansum(cost[e + 1:x + 1])))
        ec.append(r.names[int(contract[e])])
        at_old = x > e and int(x) in prev and not rolled[x]  # closed at the old contract's open on a roll bar
        xc.append(r.names[prev[x]] if at_old else r.names[int(contract[x])])
    tr["rolls"] = np.array(rolls_n, dtype=np.int64)
    tr["roll_costs"] = np.array(rcost, dtype=np.float64)
    text = {} if len(tr) else {"dtype": panel.text_dtype()}
    tr["entry_contract"] = pd.Series(ec, index=tr.index, **text)
    tr["exit_contract"] = pd.Series(xc, index=tr.index, **text)
    if res.open_trade is not None:
        e = int(res.open_trade["entry_bar"])
        res.open_trade["rolls"] = int(rolled[e + 1:].sum())
        res.open_trade["roll_costs"] = float(np.nansum(cost[e + 1:]))
        res.open_trade["entry_contract"] = r.names[int(contract[e])]
    held = 0
    if len(r.rolls):
        for i, why in zip(r.rolls["filled_row"], r.rolls["reason"]):
            i = int(i)
            if why == "backstop, no factor" and 0 < i < n and rolled[i]:
                held += 1
    return held


def warn_strategy(name: str, r: StageRun) -> None:
    """W0967 (design 0038, §3.3): positions closed at an expiry, once per backtest with the count and the first row."""
    if r.expired:
        k = r.expired
        _warn(f"W0967: `{name}`: {k} position{'s' if k > 1 else ''} closed at expiry (the first on row "
              f"{r.first_expired}): the contract couldn't be rolled before its deadline (no next contract in the "
              "table, a roll's fill still waiting for an open, or no roll decided in time with `exit_before=0`), so the broker closed it at the open of the last "
              "bar that ends by the deadline, and no entry fills until the chain holds the next contract")


class RollActions:
    """The chain's rolls for 0020's ``actions`` event input. A roll with no factor (§3.4) has a NaN ratio, which a
    user's actions table may not hold: the kernel then makes the adjusted series NaN from its fill."""

    def __init__(self, frame):
        self.frame = frame


# --- live (design 0038, phase 2: §3.2's live, §4.2's intents) ---------------------------------------------------
class LiveChain:
    """A futures program live: ``update(t, bars={"NQZ26": {...}, "NQH27": {...}})`` takes one row's contract bars
    (``open``, ``high``, ``low``, ``close``, ``volume`` and, for ``Roll.open_interest``, ``open_interest``; a
    contract left out has no bar), runs them through the same chain stage a backtest does, then the program. It
    returns the program's output (a strategy's ``Step``, with ``roll``), or None for a row where neither the held
    nor the next contract has a bar (the program doesn't see it, as in a backtest).

    ``roll`` (``step.roll`` on a strategy, ``live.roll`` after every update) is None, or the roll decided or
    waiting: ``{"from", "to", "factor", "decided", "carried", "forced", "legs", "orders"}``. On a strategy each intent
    carries a ``contract`` key (§9.1, D18), and ``orders`` holds the orders that are good in one case only, listed again
    on each bar the fill waits (W0969): ``orders.FuturesStep`` names the cases. While a position is held into a roll's
    fill they hold its two legs (``legs`` too), or one spread order with ``roll_fill="spread"``. ``expected_fills`` on
    the fill bar lists both legs. A position whose contract trades its last bar
    next has a market close with reason ``"expiry"``; with no next contract no entry is listed from then on.

    ``log`` is every row the program saw: its inputs and the stage's columns (``_roll``, ``_roll_old_open``,
    ``_contract``, ``_margin_close``, ``_expire``, ``chain_volume`` and ``_roll_known``, the decision's end on a
    fill row), indexed by bar start; ``program.backtest(live.log)`` takes them as given and reproduces every
    output. ``chain`` is the contract bars received, as a ``Chain``, so ``weir.futures.run`` recomputes the
    log's columns. ``state_bytes()`` and ``save_state(file)`` take a snapshot (design 0038, phase 3), and
    ``weir.load_state(program, state, contracts=...)`` restores it on either engine; the log and the chain start
    empty after a restore.

    ``stage``, ``program``, ``save_chain()`` and ``load_chain()`` are private."""

    def __init__(self, program, inner, contracts=None, engine=None):
        import pandas as pd
        self.program, self._inner = program, inner
        f = program.futures
        table = live_table(program, contracts)
        if isinstance(table, dict):
            table = pd.DataFrame(table)
        table = table.copy()  # the caller may change theirs later
        self._table = table
        names, last, first, root = _table(table)
        if root is not None and root != f.spec.root:
            raise ValueError(f"the contract table is {root}'s, but `{program.name}` trades {f.spec.root}")
        self._index = {c: i for i, c in enumerate(names)}
        self._names = names
        self._table_arrays = (list(names), np.asarray(last, dtype=np.float64), np.asarray(first, dtype=np.float64))
        self.stage = ChainStage(f, names, last, first)  # on the Rust engine, only for its calendar's sessions
        self._rust = engine is not None
        self._n_rolls = 0
        self._max_bars = max(4, len(names))  # a row holds at most one bar per contract
        if self._rust:
            inner._stream.reserve_chain(self._max_bars, 1024)
        self._last_row = None        # the last row accepted, whether or not it reached the program
        self._stage_row = None       # the stage's columns of the last row that reached the program
        self._last_bar = {}          # contract index -> its last bar's start (each contract's own spacing)
        self._oi = []                # open interest not yet visible: (known_at, sequence, contract, value)
        self._oi_seq = 0
        self._bars = []              # every contract bar received, for `chain`
        self._oi_log = []            # open-interest events pushed with `open_interest(...)`
        self._rows = []              # what the program saw
        self._strategy = hasattr(program, "_broker_names")
        self._inputs = [n for n, _ in program.inputs]
        self._times = {n for n, ty in program.inputs if ty.is_time}
        self._actions = None
        if program.ir.adjusted:
            self._actions = [k for k, (n, d) in enumerate(program.event_inputs) if d.actions][0]
        inner._watch = False  # the chain's rolls are rolled by the broker: no W0217 (design 0038, phase 2)
        self.roll = None
        self._pending_legs = None

    # --- input --------------------------------------------------------------------------------------------------
    def open_interest(self, contract, *, known_at, value) -> None:
        """An open-interest value with its real publication time (``Roll.open_interest``), visible from the first
        row whose end reaches ``known_at``, as ``Chain(..., open_interest=table)`` makes it in a backtest."""
        from .clock import scalar_us
        if contract not in self._index:
            raise KeyError(f"{contract!r} isn't in the contract table")
        known = scalar_us(known_at, "known_at")
        if self._rust:
            self._room(1)
            self._inner._stream.open_interest(self._index[contract], known, float(value))
        else:
            self._queue_oi(known, self._index[contract], float(value))
        self._oi_log.append({"contract": contract, "known_at": known, "open_interest": float(value)})

    def _room(self, extra) -> None:
        """Room in the Rust stream's open-interest queue for ``extra`` more values: it grows as the Python engine's
        does, so both take the same pushes (the Rust stream refuses one past its reserve)."""
        stream = self._inner._stream
        st = stream.chain_state()
        need = st["queued"] + extra
        if need > st["capacity"]:  # at most the most either engine holds: a push past it is refused on both
            stream.reserve_chain(self._max_bars, min(max(need, 2 * st["capacity"]), MAX_OPEN_INTEREST))

    def _queue_oi(self, known, k, value) -> None:
        import bisect
        if len(self._oi) >= MAX_OPEN_INTEREST:  # Rust's `Refusal::OpenInterestFull`, at the same push
            raise ValueError(f"more than {MAX_OPEN_INTEREST} open-interest values waiting to become known")
        bisect.insort_right(self._oi, (known, self._oi_seq, k, value))
        self._oi_seq += 1

    def _parse(self, t, bars) -> dict:
        """The row's contract bars, checked before anything changes: each contract in the table, no bar at or
        after its last trade, prices on the spec's grid (a backtest checks a column at a time, so the first price
        off it is the first by column, then by contract)."""
        if not isinstance(bars, dict):
            raise TypeError("`bars=` takes {contract: {open, high, low, close, volume}} for the row")
        from .ticks import tick_count
        spec = self.program.futures.spec
        out = {}
        off = set()  # the prices off the grid, by column and contract
        for name, b in bars.items():
            if name not in self._index:
                raise KeyError(f"a bar of {name!r}, which isn't in the contract table")
            k = self._index[name]
            if t >= self.stage.last_trade[k]:
                raise ValueError(f"a bar of {name!r} at {_iso(t)} starts at or after its last trade "
                                 f"({_iso(self.stage.last_trade[k])})")
            try:
                vals = tuple(float(b[c]) if b.get(c) is not None else math.nan for c in RAW)
            except (TypeError, ValueError, AttributeError):
                raise TypeError(f"the bar of {name!r} needs numbers for {list(RAW)}") from None
            for c, v in zip(PRICES, vals[:4]):
                try:
                    tick_count(v, spec.tick, c)
                except ValueError:
                    off.add((PRICES.index(c), k))
            oi = b.get("open_interest")
            out[k] = (vals, None if oi is None else float(oi))
        if off:
            j, k = min(off)
            raise _off_grid(PRICES[j], self._names[k], t, out[k][0][j], spec)
        return out

    def _check_times(self, t, parsed) -> None:
        """Each contract's bars at least `bar` apart and, on a daily chain, its first bar inside a session, then the
        row after the last one: in a backtest's order and with its messages. The Rust stream makes the same checks
        in the same order itself."""
        for k in sorted(parsed):
            if k in self._last_bar:
                self.stage.check_spacing(self._last_bar[k], t, f"chain bars of {self._names[k]}")
            elif self.stage.daily:  # a contract's first bar, whether or not it reaches the stage
                self.stage.check_daily(t, f"chain bars of {self._names[k]}")
        # after the last row accepted, whether or not it reached the program (the stage's `last_t` is only those)
        if self._last_row is not None and t <= self._last_row:
            raise ValueError(f"row at {_iso(t)} doesn't come after the last one ({_iso(self._last_row)})")

    def update(self, t, *, bars):
        from .clock import scalar_us
        t = scalar_us(t, "t")
        parsed = self._parse(t, bars)
        if self._rust:
            return self._update_rust(t, parsed)
        self._check_times(t, parsed)
        put_back = self._undo()
        out, filled = self._run_stage(t, parsed)
        self._accept(t, parsed)
        if out is None:
            self.roll = self._roll_view(carried_only=True)
            return None
        seen = _Seen(self._inner._stream)
        try:
            if filled is not None and self._actions is not None:
                self._push_action(filled)
            out["_roll_known"] = filled["known_at"] if filled is not None else math.nan
            self._stage_row = [float(out[c]) for c in STAGE_OUTPUTS]
            res = self._through(seen, self._program_row(t, out))
        except BaseException:
            if seen.outs is None:  # the program refused the row (a calendar's range, say): nothing took it
                put_back()
            else:
                self._took(out, seen.outs)
            raise
        self._took_row(out)
        self.roll = self._roll_view()
        if self._strategy:
            return self._step(res, out, filled)
        return res

    def _program_row(self, t, out) -> dict:
        """The program's inputs for a row, by name, from the stage's columns ``out``."""
        named = {}
        for n in self._inputs:
            if n in self._times:
                named[n] = t
            elif n in out:
                named[n] = out[n]
            elif n == "_split":
                named[n] = 1.0
            else:
                raise KeyError(f"`{self.program.name}` has an input `{n}`, which a futures chain doesn't give")
        return named

    def _undo(self):
        """What puts this object back as it is now, on the Python engine, when the program refuses a row that the
        stage took (``Stream::update_chain`` does it on the Rust engine). The program's own stream refuses a row
        before it changes; only the roll pushed to it is taken back."""
        stage, oi, seq = self.stage.backup(), list(self._oi), self._oi_seq
        kept = {n: getattr(self, n) for n in ("_last_row", "_stage_row", "roll")}
        last_bar, n_bars = dict(self._last_bar), len(self._bars)
        events = None
        if self._actions is not None:
            src, ev, k = self._inner._stream.sources[self._actions], self._inner._stream.events, self._actions
            events = (src, ev, k, len(src.queue), src.last_known, ev.next_seq[k])

        def put_back():
            self.stage.restore(stage)
            self._oi, self._oi_seq, self._last_bar = oi, seq, last_bar
            del self._bars[n_bars:]
            for n, v in kept.items():
                setattr(self, n, v)
            if events is not None:
                src, ev, k, n, src.last_known, ev.next_seq[k] = events
                del src.queue[n:]
        return put_back

    def _took(self, out, outs) -> None:
        """A row the program took, but whose update raises after it (a warning turned into an error): it is in the
        log, and the next step starts from it."""
        self._took_row(out)
        self.roll = self._roll_view()
        if self._strategy:
            self._prev_position = float(outs[0])

    def _run_stage(self, t, parsed) -> tuple:
        """The Python stage's row (None if it doesn't reach the program) and the roll it filled, if any."""
        st = self.stage
        backup, seq = st.backup(), self._oi_seq
        try:  # a refused row changes nothing: the stage and the queue are restored, the rest kept once accepted
            for k, known, v in self._row_oi(t, parsed):
                self._queue_oi(known, k, v)
            end = st.end(t)
            visible = 0
            for known, _, k, v in self._oi:
                if known > end:
                    break
                st.open_interest(known, k, v)
                visible += 1
            fills_before = len(st.rolls)
            out = st.update(t, {k: vals for k, (vals, _) in parsed.items()})
        except BaseException:
            st.restore(backup)
            self._oi = [e for e in self._oi if e[1] < seq]
            self._oi_seq = seq
            raise
        del self._oi[:visible]
        return out, (st.rolls[-1] if len(st.rolls) > fills_before else None)

    def _update_rust(self, t, parsed):
        """One row on the Rust engine: the stage is `Stream::update_chain`'s, then the program's outputs go through
        the same Python live object as on the Python engine."""
        stream = self._inner._stream
        pushed = 0
        try:
            own = self._row_oi(t, parsed)
            if own:
                self._room(len(own))
            for k, known, v in own:
                stream.open_interest(k, known, v)
                pushed += 1
            ran, outs = stream.update_chain(t, [(k, vals) for k, (vals, _) in sorted(parsed.items())])
        except BaseException as e:  # a refused row changes nothing: its own open interest is taken back
            if pushed:
                stream.retract_open_interest(pushed)
            if isinstance(e, ValueError):
                raise self._python_refusal(t, parsed, e) from None
            raise
        self._accept(t, parsed)
        st = stream.chain_state()
        row = st["row"]
        self.roll = _roll_dict(self._names, st["pending"], carried_only=not ran)
        if not ran:
            return None
        out = dict(zip(STAGE_OUTPUTS, row))
        filled = None
        if st["filled_now"] and st["last"] is not None:
            v = st["last"]
            filled = {"from": int(v[0]), "to": int(v[1]), "r": v[2], "known_at": v[5]}
            self._n_rolls += 1
        try:
            res = self._through(_Given(outs, stream), self._program_row(t, out))
        except BaseException:
            self._took(out, outs)
            raise
        self._took_row(out)
        if self._strategy:
            return self._step(res, out, filled)
        return res

    def _python_refusal(self, t, parsed, error) -> Exception:
        """The Python engine's error for a row the Rust stream refused with ``error``: a backtest's exact message
        (LUC-156), where Rust's own text has contracts by index and times in µs. As :func:`run_rust` does for a
        backtest, the row is given to the Python stage, restored from this object's state; only a refusal pays
        for it. If the stage can't be rebuilt, ``error`` itself."""
        try:
            twin = load_state(self.program, self.state_bytes(), "python", None, self._table)
        except Exception:
            return error
        try:
            twin._check_times(t, parsed)
            twin._run_stage(t, parsed)
        except ValueError as e:
            return e
        return error

    def _row_oi(self, t, parsed) -> list:
        """The row's own open interest, ``(contract, known_at, value)``: a per-row column is known at ``published``
        on the next trading date (W0965). It goes in before the stage, as a backtest's does: a row whose end passes
        that instant reads it."""
        if self.program.futures.roll.kind != "open_interest":
            return []
        own = [(k, oi) for k, (_, oi) in sorted(parsed.items()) if oi is not None and math.isfinite(oi)]
        if not own:
            return []
        known = self.stage.oi_known_at(t)
        return [(k, known, oi) for k, oi in own]

    def _accept(self, t, parsed) -> None:
        """A row the stage accepted: each contract's last bar and the bars for ``chain``."""
        for k, (vals, oi) in sorted(parsed.items()):
            self._last_bar[k] = t
            self._bars.append({"t": t, "contract": self._names[k], **dict(zip(RAW, vals)),
                               "open_interest": math.nan if oi is None else oi})
        self._last_row = t

    def _through(self, stream, named):
        """The Python live object's update of one row with ``stream`` in place of its stream: ``_Given``, the outputs
        the Rust stream already gave, or ``_Seen``, which keeps those the Python stream gives."""
        inner = self._inner
        real = inner._stream
        inner._stream = stream
        try:
            return inner.update(**named)
        finally:
            inner._stream = real

    def _push_action(self, p) -> None:
        """The roll as 0020's action, straight into the adjust kernel's queue at its decision's end: due on this
        row (its fill), as a backtest's actions table makes it. Not a late event: the stage pushes it, not the
        user."""
        stream = self._inner._stream
        k = self._actions
        values = [float(p["effective"]), 1.0, 0.0, float(p["r"]), math.nan, math.nan, math.nan, math.nan]
        src = stream.sources[k]
        src.check(float(p["known_at"]), values, False)
        seq = stream.events.next_seq[k]
        src.queue.append([float(p["known_at"]) + src.delay, seq, float(p["known_at"]), values])
        src.last_known = float(p["known_at"])
        stream.events.next_seq[k] += 1

    # --- what to send -------------------------------------------------------------------------------------------
    def _roll_view(self, carried_only=False):
        if self._rust:
            return self.roll
        p = self.stage.pending
        if p is None:
            return None
        return {"from": self._names[p["from"]], "to": self._names[p["to"]], "factor": p["r"],
                "decided": _ts(p["t"]), "carried": int(p["carried"]), "forced": bool(p["forced"]),
                "legs": [], "orders": _roll_orders()}

    def _moved(self, side, r, brackets=None, entry=None) -> tuple:
        """A ``(stop, target)`` of a position on ``side``, or a resting entry's ``(limit, stop)``, in the contract a
        pending roll moves to, in prices: what the broker itself makes of them when the roll fills (``roll_brackets``,
        ``roll_entry``), with a factor of 1 for a roll that has none."""
        from . import engine_py
        from .ticks import count_to_price, tick_count

        params = next(n for n in self.program.ir.nodes if n.op == "broker").params
        tick = engine_py.broker_costs(params)["tick"]
        r = 1.0 if math.isnan(r) else r
        grid = self.program.futures.spec.tick
        given = [tick_count(x, grid, "level") if tick else x for x in (brackets or entry)]
        out = (engine_py.roll_brackets if brackets else engine_py.roll_entry)(
            side, *given, lambda x, up: engine_py.roll_level(x, r, up, tick))
        return tuple(count_to_price(x, *tick) if tick else x for x in out)

    def _moved_entry(self, it, r) -> dict:
        """A resting entry's intent with its levels in the contract a pending roll moves to."""
        if it["type"] == "market":
            return it
        kind, nan = it["type"], math.nan
        limit, stop = self._moved(it["side"], r, entry=(it["price"] if kind == "limit" else it.get("limit", nan),
                                                        nan if kind == "limit" else it["price"]))
        out = {**it, "price": limit if kind == "limit" else stop}
        if kind == "stop_limit":
            out["limit"] = limit
        return out

    def _after_roll(self, v, close, r, contract, left) -> list:
        """The protective orders of a position in the contract a pending roll moves it to, for the roll's own bar:
        its stop and target as the broker moves them, and the account rules' level moved by the distance between the
        two contracts at this close. That last one is an estimate: the real one depends on the prices and the costs
        the roll fills at. A roll with no factor has no distance to move it by, so its price is None: the order is
        still listed, and the opens give the price (the old level + the new open - the old open). ``left``: the units
        that roll, the position less a part that closes first (design 0036, phase 5). Each target leg moves as the
        target does."""
        from . import scaling
        side, qty = (1 if v["position"] > 0 else -1), left
        stop, target = self._moved(side, r, brackets=(v["stop"], v["target"]))
        base = {"side": -side, "qty": qty, "contract": contract}
        out = [{"type": kind, "price": x, "reason": why, **base}
               for kind, x, why in (("stop", stop, "stop"), ("limit", target, "target")) if not math.isnan(x)]
        legs = scaling.legs(v, left)
        if legs:
            out = [o for o in out if o["reason"] != "target"]
            out += [{"type": "limit", "price": self._moved(side, r, brackets=(math.nan, x))[1], "reason": "target",
                     **base, "qty": n, "leg": i} for i, x, n in legs]
        level = v.get("rule_level", math.nan)
        if not math.isnan(level):
            price = None
            if not math.isnan(r):
                from . import engine_py
                tick = self.program.futures.spec.tick
                p, d = tick.numerator, tick.denominator
                near = level if math.isnan(close) else close  # a row without a close: the level itself is near enough
                price = engine_py.ticks_to_price(engine_py.level_to_ticks(level + near * (r - 1.0), p, d, side > 0), p, d)
            out.append({"type": "stop", "price": price, "reason": "account", **base, "estimate": True})
        return out

    def _took_row(self, out) -> None:
        """A row the program took: in the log, and whether the held contract's last bar has now passed."""
        self._rows.append(out)
        if out["_expire"] == 1.0:
            self._gone = int(out["_contract"])

    def _due(self, out) -> bool:
        """Whether the row after this one (``out``, the stage's columns) is the last the held contract can trade, or
        that row has passed, with a roll still waiting, no next contract, or no time left to roll: the stage's own
        test (``last_chance``), a function of the row alone, so both engines and a restored object give the same."""
        k = int(out["_contract"])
        return self.stage.last_chance(out["t"], k, self.roll is not None or k + 1 == len(self._names))

    def _step(self, step, out, filled):
        from .engine_py import after_entry
        held = self._names[int(out["_contract"])]
        roll = self.roll
        v = step.values
        nxt = roll["to"] if roll is not None else held
        intents = []  # good whichever contract opens; the others go in `roll["orders"]`, so that no one sends both
        cases = roll["orders"] if roll is not None else {}
        replaced = v["next_exit"] == 1.0 or (v["next_entry"] != 0.0 and v["position"] != 0.0
                                             and math.isnan(v["entry_limit"]) and math.isnan(v["entry_stop"]))
        q = v["position"]
        scaled = "roll_qty" in v  # design 0036, phase 5: a part or an add doesn't replace the roll
        part = scaled and v["next_exit"] == 1.0 and not math.isnan(v["exit_size"])
        if part or any(it["reason"] == "add" for it in step.intents):
            replaced = False
        left = abs(q) - v["exit_size"] if part else abs(q)  # what the old contract still has once the part has filled
        flatten = any(it["reason"] == "account" and it["type"] == "market" for it in step.intents)
        held_on = q != 0.0 and not math.isnan(q)
        due, gone = self._due(out), self._gone == int(out["_contract"])
        given = step.intents
        # §3.3: on the held contract's last bar the broker closes the position at the open, unless it rolls there
        expiry = {"type": "market", "side": -1 if q > 0 else 1, "qty": abs(q), "reason": "expiry", "contract": held}
        if due and roll is None:  # no next contract, or no time to roll into it: nothing else to do for the position, and none to enter
            given = [{k: x for k, x in expiry.items() if k != "contract"}] if held_on and not flatten else [
                it for it in given if it["reason"] not in ("entry", "add")]
        # a roll of the position: its legs, its levels in the old contract until they fill, then in the new one
        rolls = roll is not None and held_on and not (replaced or flatten)
        for it in given:
            entry = it.get("reason") in ("entry", "add")
            if entry and roll is not None and q != 0.0 and it.get("type") == "market" and replaced:
                # a reversal replacing the roll (§4.1): the backtest closes the old contract at its open and opens
                # the new position in the next contract, so the runner gets the two orders, each in its contract
                intents.append({"type": "market", "side": -1 if q > 0 else 1, "qty": abs(q), "contract": held,
                                "reason": "reverse"})
            if entry and roll is not None:
                # it fills in the next contract at the first open of both (§3.2), or of that one alone once the old
                # one's last bar has passed; where only the old one opens, before its last bar, it still fills there
                moved = {**self._moved_entry(it, roll["factor"]), "contract": nxt}
                (intents if gone else cases["both_open"]).append(moved)
                if not due:
                    cases["only_old_open"].append({**it, "contract": held})
                continue
            it = {**it, "contract": held}
            if rolls and it["reason"] != "exit":  # a part (its trade rolls) fills at the old contract's open, before it
                it["valid"] = "until_roll"
            intents.append(it)
        if rolls:
            side = 1 if q > 0 else -1
            if self.program.roll_fill == "spread":
                legs = [{"type": "calendar_spread", "side": side, "qty": left, "contract": held, "to": roll["to"],
                         "reason": "roll"}]
            else:
                legs = [{"type": "market", "side": s, "qty": left, "contract": k, "reason": "roll"}
                        for s, k in ((-side, held), (side, roll["to"]))]
            roll["legs"] = legs
            cases["both_open"][:0] = [dict(x) for x in legs]
            cases["after_roll"] += self._after_roll(v, out["close"], roll["factor"], roll["to"], left)
            if due:
                cases["only_old_open"].append({**expiry, "qty": left})
        fills = []
        before = self._prev_position or 0.0
        expected = list(step.expected_fills)
        # a position held into the bar, and an entry on it: its exit came first (``orders.roll_fills``)
        first = (not scaled and before != 0.0 and len(expected) > 1 and expected[0]["kind"] == "entry"
                 and after_entry(v["exit_reason"]))
        if first:
            expected[:2] = expected[1], expected[0]
            if q == 0.0 and len(expected) == 2:  # the new position closed too, in an exit that no output shows
                expected.append({"kind": "unknown", "price": math.nan, "pnl": math.nan})
        rolled = filled is not None and not math.isnan(v["roll_old_price"])
        if rolled:  # §4.2: both legs, at the prices the broker filled them
            old, side = self._names[int(filled["from"])], (1 if before > 0 else -1)
            while scaled and expected and expected[0]["kind"] not in ("entry", "add") and before != v["roll_qty"]:
                f = expected.pop(0)  # closed at the old contract's open, before the rest rolled
                before = before + f["qty"]
                fills.append({**f, "contract": old})
            fills += [{"kind": "roll", "contract": old, "price": v["roll_old_price"], "qty": -side * abs(before)},
                      {"kind": "roll", "contract": held, "price": v["roll_new_price"], "qty": side * abs(before)}]
        # on a fill bar where the position wasn't rolled, its exit at the open was the old contract's (§4.1)
        at_old = filled is not None and not rolled and before != 0.0
        for f in expected:
            old = at_old and f["kind"] not in ("entry", "add")
            fills.append({**f, "contract": self._names[int(filled["from"])] if old else held})
            at_old = at_old and (old if scaled else not old)
        self._prev_position = q
        from .orders import FuturesStep
        return FuturesStep(step.values, intents, fills, step.on_close, step.unfilled, step.margin, step.evaluation,
                           roll=roll, contract=held)

    _prev_position = None
    _gone = None  # the held contract, once its last bar has passed with no roll filled (the stage's ``expired``)

    # --- the log ------------------------------------------------------------------------------------------------
    @property
    def log(self):
        import pandas as pd
        cols = [n for n in (*RAW, "chain_volume") if n in self._inputs or n == "chain_volume"]
        stage = ["_roll", "_roll_old_open", "_contract", "_margin_close", "_expire", "_roll_known"]
        data = {c: np.array([r[c] for r in self._rows], dtype=np.float64) for c in (*cols, *stage)}
        idx = pd.DatetimeIndex(pd.to_datetime(np.array([r["t"] for r in self._rows], dtype=np.int64), unit="us",
                                              utc=True), name="t")
        df = pd.DataFrame(data, index=idx)
        df.attrs["contracts"] = list(self._names)
        df.attrs["table"] = (list(self._names), self._table_arrays[1].tolist(), self._table_arrays[2].tolist())
        return df

    @property
    def chain(self) -> "Chain":
        import pandas as pd
        df = pd.DataFrame(self._bars, columns=["t", "contract", *RAW, "open_interest"])
        df["t"] = pd.to_datetime(df["t"].astype(np.int64), unit="us", utc=True)
        if self.program.futures.roll.kind != "open_interest" or self._oi_log or df["open_interest"].isna().all():
            df = df.drop(columns="open_interest")
        oi = None
        if self._oi_log:
            oi = pd.DataFrame(self._oi_log)
            oi["known_at"] = pd.to_datetime(oi["known_at"].astype(np.int64), unit="us", utc=True)
        return Chain(df, self._table, open_interest=oi)

    def warmup(self, chain: "Chain"):
        """Feed a ``Chain``'s rows one by one, as ``update`` does; returns the last row's output. The chain's
        contract table must agree with the one this live object runs on (W0243)."""
        if not isinstance(chain, Chain):
            raise TypeError(f"`warmup` takes a `weir.futures.Chain`, not {type(chain).__name__}")
        check_table(self.program.name, self._table_arrays, chain)
        if chain.oi_events is not None:
            if self._rust:
                self._room(len(chain.oi_events[0]))
            for known, k, v in zip(*chain.oi_events):
                self.open_interest(chain.contracts[int(k)], known_at=float(known), value=float(v))
        out = None
        for i in range(len(chain)):
            t = float(chain.times[i])
            a, b = chain.starts[i], chain.starts[i + 1]
            bars = {}
            for j in range(a, b):
                d = {c: float(chain.values[c][j]) for c in RAW}
                if chain.oi_column:
                    d["open_interest"] = float(chain.values["open_interest"][j])
                bars[chain.contracts[int(chain.k[j])]] = d
            out = self.update(t, bars=bars)
        return out

    def event(self, name, /, **kw) -> None:
        if name == "actions" and _takes_actions(self.program):
            raise ValueError(f"`{self.program.name}`'s actions are the chain's rolls: the stage pushes them")
        return self._inner.event(name, **kw)

    @property
    def event_log(self) -> dict:
        """``{input: DataFrame}``: the events of the program's own event inputs applied so far, so that
        ``backtest(live.log, **live.event_log)`` reproduces every output. The rolls are in ``log``."""
        own = self._inner.event_log
        if _takes_actions(self.program):
            own.pop("actions", None)
        return own

    def state_bytes(self) -> bytes:
        """The live state as bytes, a snapshot (design 0038, phase 3): the program's, then the chain stage's (its
        state, each contract's last bar, the open interest not yet known). The same bytes from either engine;
        ``weir.load_state(program, state, contracts=...)`` restores it on either. The log and ``chain`` aren't in
        it: a restored live object's start empty."""
        if not self._rust:
            self._inner._stream.chain = self
        return self._inner._stream.snapshot()

    def save_state(self, file) -> None:
        from .live import write_state
        write_state(file, self.state_bytes())

    # --- snapshots: the Python engine's chain state, as the Rust engine writes it ---------------------------------
    def save_chain(self, w) -> None:
        """Rust's `ChainLive::save` and the row after it: the tag, the stage, each contract's last bar, the open
        interest queue, the last row's stage columns."""
        from .engine_py import TAG_CHAIN
        w.u8(TAG_CHAIN)
        self.stage.save(w)
        for k in range(len(self._names)):
            w.f64(self._last_bar.get(k, math.nan))
        w.u64(self._oi_seq)
        w.u64(len(self._oi))
        for known, seq, k, v in self._oi:
            w.f64(known)
            w.u64(seq)
            w.u64(k)
            w.f64(v)
        w.f64(math.nan if self._last_row is None else float(self._last_row))
        w.f64(_nan(self._prev_position))
        for i in range(len(STAGE_OUTPUTS)):
            w.f64(math.nan if self._stage_row is None else _nan(self._stage_row[i]))

    def load_chain(self, r) -> None:
        from .engine_py import TAG_CHAIN
        r.check(r.u8() == TAG_CHAIN, "a chain's tag is missing")
        self.stage.load(r)
        self._last_bar = {}
        for k in range(len(self._names)):
            v = r.f64()
            r.check(_written_nan(v), "a chain's last bar isn't one a snapshot writes")
            if not math.isnan(v):
                self._last_bar[k] = v
        self._oi_seq = r.u64()
        m = r.u64()
        r.check(m <= 1 << 20, "a chain's open-interest queue is too long")
        self._oi = []
        for _ in range(m):
            known, seq, k, v = r.f64(), r.u64(), r.u64(), r.f64()
            r.check(k < len(self._names) and math.isfinite(known), "a chain's open interest out of range")
            self._oi.append((known, seq, int(k), v))
        last_row = r.f64()
        r.check(_written_nan(last_row) and not math.isinf(last_row), "a chain's last row out of range")
        self._last_row = None if math.isnan(last_row) else last_row
        position = r.f64()
        r.check(_written_nan(position), "a chain's position isn't one a snapshot writes")
        self._prev_position = None if math.isnan(position) else position
        row = [r.f64() for _ in STAGE_OUTPUTS]
        r.check(all(_written_nan(v) for v in row), "a chain's stage column isn't one a snapshot writes")
        self._stage_row = None if all(math.isnan(v) for v in row) else row

    def _restored(self) -> None:
        """After a restore: the roll waiting, as ``roll`` gives it."""
        if self._rust:
            st = self._inner._stream.chain_state()
            self.roll = _roll_dict(self._names, st["pending"])
            row = dict(zip(STAGE_OUTPUTS, st["row"]))
            self._last_row = None if math.isnan(st["last_row"]) else st["last_row"]
            self._prev_position = None if math.isnan(st["position"]) else st["position"]
            if self.roll is not None and not math.isnan(row["t"]) and self._due(row):
                # the last bar may have passed some rows ago, which the last row's columns don't say: the state does
                self._gone = load_state(self.program, self.state_bytes(), "python", None, self._table)._gone
        else:
            self.roll = self._roll_view()
            self._gone = self.stage.held if self.stage.expired else None

    def __repr__(self) -> str:
        n = self._n_rolls if self._rust else len(self.stage.rolls)
        return f"<live futures {self.program.name}: {len(self._rows)} rows, {n} rolls>"


_NAN_BITS = struct.pack("<d", math.nan)
MAX_OPEN_INTEREST = 1 << 20  # open-interest values waiting, on either engine (Rust's `MAX_OPEN_INTEREST`)


def _nan(v) -> float:
    """A NaN as a snapshot writes it (every NaN the same bits, as Rust's `canonical_nan`); None is NaN."""
    return math.nan if v is None or math.isnan(v) else float(v)


def _written_nan(v: float) -> bool:
    """Not a NaN a snapshot doesn't write: one with other bits would come back as another value's bytes."""
    return not math.isnan(v) or struct.pack("<d", v) == _NAN_BITS


class _Given:
    """A stream stand-in whose update returns outputs already computed (the Rust stream's `update_chain`)."""

    def __init__(self, outs, real):
        object.__setattr__(self, "_outs", outs)
        object.__setattr__(self, "_real", real)

    def __setattr__(self, name, value):  # e.g. the splits memo a live strategy writes: the real stream's
        setattr(self._real, name, value)

    def update(self, values):
        return self._outs[0]

    def update_all(self, values):
        return list(self._outs)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _Seen(_Given):
    """A stream stand-in that keeps what the real stream's update returned (``outs``; None if it refused the row)."""

    def __init__(self, real):
        super().__init__(None, real)

    @property
    def outs(self):
        return self._outs

    def update(self, values):
        out = self._real.update(values)
        object.__setattr__(self, "_outs", [out])
        return out

    def update_all(self, values):
        out = self._real.update_all(values)
        object.__setattr__(self, "_outs", out)
        return out


def _roll_orders() -> dict:
    """``roll["orders"]``: the orders good in one case only, by the case (``orders.FuturesStep``)."""
    return {"both_open": [], "only_old_open": [], "after_roll": []}


def _roll_dict(names, v, carried_only=False):
    """A pending roll from the Rust stream's chain state (``ROLL_FIELDS`` values), as ``LiveChain.roll`` gives it."""
    if v is None:
        return None
    return {"from": names[int(v[0])], "to": names[int(v[1])], "factor": v[2], "decided": _ts(v[4]),
            "carried": int(v[8]), "forced": bool(v[6]), "legs": [], "orders": _roll_orders()}


def check_table(name, table, chain) -> None:
    """W0243 (design 0038, phase 3): every contract of ``chain`` must be in the contract table ``table`` (``(names,
    last_trade, first_notice)``) with the same last trade and first notice; a program runs on its table, so a chain
    that disagrees with it would hold, roll and expire other contracts than the table says."""
    from .diagnostics import Diagnostic, WeirError
    names, last, first = table_arrays(table)
    index = {n: i for i, n in enumerate(names)}
    for k, c in enumerate(chain.contracts):
        i = index.get(c)
        if i is None:
            why = f"{c} isn't in it"
        elif last[i] != chain.last_trade[k] or not (first[i] == chain.first_notice[k]
                                                    or (math.isnan(first[i]) and math.isnan(chain.first_notice[k]))):
            why = (f"its {c} has last trade {_iso(last[i])} (first notice "
                   f"{'none' if math.isnan(first[i]) else _iso(first[i])}), the chain's {_iso(chain.last_trade[k])} "
                   f"({'none' if math.isnan(chain.first_notice[k]) else _iso(chain.first_notice[k])})")
        else:
            continue
        raise WeirError([Diagnostic(
            "W0243", f"`{name}` runs on a contract table the chain disagrees with: {why}", None, "contract table",
            ["the program decides its rolls and expiries from its own table (design 0038, D1): give it the chain's, "
             "`live(contracts=table)` or `save(path, contracts=table)`, or a chain made on the same table"])])


def live_table(program, contracts):
    """The contract table a live futures program runs on: ``contracts``, or the program's own (decision 2)."""
    if contracts is not None:
        return contracts
    try:
        return program_table(program.futures)
    except ValueError as e:
        raise ValueError(f"`{program.name}` live: the spec's default contract table can't be built on its calendar "
                         f"({e}); pass `live(contracts=table)`, e.g. "
                         f"`{program.futures.spec.root}.listing(start, end, calendar=...)`") from None


def live(program, engine, clock, contracts):
    """``program.live()`` for a futures program (design 0038): the Rust engine when it is built (or asked for),
    else the Python engine, each on the contract table ``contracts`` or the program's own."""
    from .compiler import _engine
    eng = _engine(engine, program.ir)
    table = live_table(program, contracts)
    prog = live_program(program, eng, table)
    return LiveChain(program, program._live_inner(clock, prog), table, eng)


def load_state(program, data, engine, clock, contracts):
    """``weir.load_state`` for a futures program (design 0038, phase 3): a ``LiveChain`` restored from a snapshot
    either engine wrote, on the contract table ``contracts`` (the one the snapshot's live object ran on)."""
    from . import engine_py
    from .compiler import _engine
    eng = _engine(engine, program.ir)
    table = live_table(program, contracts)
    prog = live_program(program, eng, table)
    lv = LiveChain(program, program._live_inner(clock, prog), table, eng)
    if eng is None:
        stream = engine_py.PyStream.restore(prog, data, chain=lv)
    else:
        stream = prog.restore(data)
    lv._inner._stream = stream
    lv._inner._row = int(stream.ticks)
    if eng is not None:
        stream.reserve_chain(lv._max_bars, 1024)
    lv._restored()
    return lv


def replay(program, frame, cols, eng=None):
    """``program.backtest(live.log)``: the stage's columns as given, the rolls' actions from them."""
    import pandas as pd
    fill, actions = fill_rows(frame), _log_actions(frame)
    names = frame.attrs.get("contracts")
    out = program_on(program, frame, actions, cols, eng, _log_table(frame, program) if eng is not None else None)
    if hasattr(out, "bars") and names is not None:  # the trade table's roll columns, from the log's own columns
        import types
        rolls = pd.DataFrame({"filled_row": fill, "reason": np.where(np.isnan(actions["roll"].to_numpy()),
                                                                     "backstop, no factor", "rule")})
        finish(program, out, types.SimpleNamespace(frame=frame, rolls=rolls, names=list(names), fills=None,
                                                   zero_size=0, expired=0))
    return out


def _log_actions(frame):
    """The rolls' actions, from a live log's columns."""
    import pandas as pd
    from .clock import to_us
    t = np.asarray(to_us(frame.index, "log"), dtype=np.float64)
    fill = fill_rows(frame)
    return pd.DataFrame({
        "known_at": frame["_roll_known"].to_numpy(dtype=np.float64)[fill].astype(np.int64),
        "effective": t[fill], "split": np.ones(len(fill)), "cash": np.zeros(len(fill)),
        "roll": frame["_roll"].to_numpy(dtype=np.float64)[fill]})


def _log_table(frame, program):
    """The contract table a live log was made on (``log.attrs["table"]``), else the program's own."""
    t = frame.attrs.get("table")
    if t is not None:
        return (list(t[0]), np.asarray(t[1], dtype=np.float64), np.asarray(t[2], dtype=np.float64))
    return table_arrays(program_table(program.futures))


# --- a stitched series ------------------------------------------------------------------------------------------
def check_continuous(series, spec: Spec, *, start=None, end=None, calendar=None, threshold: float = 5.0):
    """W0968: look for contract switches in a stitched front-month series (``NQ=F``) that the user says is
    futures data (design 0038, §5.2). ``series`` is a pandas Series of closes indexed by time. A switch shows as
    a return across a known expiry or roll date that is large next to the series' typical return: each row
    within three days of a contract's last trade or of its default roll date (``Roll.before_expiry()``) whose
    absolute return is above ``threshold`` times the median absolute return of the rows outside those windows
    is reported. A heuristic, not a type rule: a volatile bar near an expiry is reported too, and nothing calls
    it automatically (D11). Returns the rows found as a DataFrame (time, return, contract)."""
    import pandas as pd
    s = series.dropna()
    from .clock import as_index, to_us
    idx = as_index(s.index, "series")
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    t = np.asarray(to_us(idx, "series"), dtype=np.float64)
    c = s.to_numpy(dtype=np.float64)
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1.0]
    lo = idx[0].strftime("%Y-%m") if start is None else start
    hi = (idx[-1] + pd.Timedelta(days=100)).strftime("%Y-%m") if end is None else end
    table = spec.listing(lo, hi, calendar=calendar)
    f = Futures(spec, bar="1D", calendar=calendar)
    stage = ChainStage(f, table["contract"], table["last_trade"], table["first_notice"])
    win = 3 * 86_400_000_000
    near = np.zeros(len(t), dtype=bool)
    which = np.full(len(t), None, dtype=object)
    for k, name in enumerate(table["contract"]):
        for at in (float(table["last_trade"][k]), stage.roll_instant(k)):
            m = np.abs(t - at) <= win
            near |= m
            which[m] = name
    a = np.abs(ret)
    outside = a[~near & np.isfinite(a)]
    if not len(outside):
        return pd.DataFrame(columns=["t", "return", "contract"])
    hits = np.flatnonzero(near & np.isfinite(a) & (a > threshold * float(np.median(outside))) & (a > 0))
    found = pd.DataFrame({"t": idx[hits], "return": ret[hits], "contract": which[hits]})
    if len(found):
        first = found.iloc[0]
        _warn(f"W0968: {len(found)} bar{'s' if len(found) > 1 else ''} of the series move unusually near a known "
              f"{spec.root} expiry or roll date (the first at {first['t']}, {first['return']:+.2%}, near "
              f"{first['contract']}): it looks stitched from contracts, and a jump there is the price gap between "
              "two contracts, not a move anyone could trade; load each contract's bars as a `weir.futures.Chain`")
    return found


from .orders import Margin  # noqa: E402  (design 0038, D7: `weir.futures.Margin.per_contract(...)`)

__all__ = ["Futures", "Spec", "Roll", "Chain", "Margin", "NQ", "MNQ", "ES", "MES", "cme_equity_index_expiry",
           "check_continuous"]
