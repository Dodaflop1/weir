"""Corporate actions for adjusted prices (design 0020): one table of splits,
dividends and futures rolls, from which Weir derives the adjusted view of raw
prices, so the raw and adjusted views can't disagree.

The table has one row per action::

    actions = pd.DataFrame({
        "instrument": ["SXTC", "SOS", "SOS", "AAPL"],
        "effective":  ["2026-10-26", "2026-11-19", "2026-11-20", "2026-11-10"],  # a date: start of that day
        "kind":       ["split", "split", "split", "dividend"],
        "value":      [0.01, 0.05, 0.05, 0.26],  # split: new shares per old; dividend: cash per share; roll: new/old
        "announced":  [None, None, None, "2026-10-30"],                        # optional
    })

- ``events(table, tz=...)`` turns it into the ``actions`` event input (design
  0023) that a signal using ``adjusted()`` reads: ``known_at`` is the
  announcement, or the effective time when there is none, and the fields are
  ``effective``, ``split`` (q, default 1), ``cash`` (D, default 0) and ``roll``
  (default 1). ``backtest(..., actions=table)`` calls it for you when the table
  needs no time zone.
- ``unadjust(bars, actions, as_of=...)`` turns a vendor's adjusted bars back
  into the prices that traded, outside the signal.
- ``split_column(bars, actions)`` derives the broker's ``_split`` column (q on
  the bar where a split takes effect, 1 elsewhere): a strategy or portfolio
  whose broker splits (design 0020, phase 3) reads it.
- ``cash_column(bars, actions)`` derives the broker's ``_cash`` column the same way (the dividend per share on its
  ex-date's bar, 0 elsewhere): a strategy or portfolio with ``dividends="cash"`` (phase 4) reads it.
- ``from_factor(factor, kind=...)`` turns a per-bar cumulative factor column
  (CRSP's ``cfacpr``, Yahoo's ``adjclose / close``) into actions. Only its
  ratios are used, so it doesn't matter what date it is anchored to.

**Public** (design 0042): ``events``, ``unadjust``, ``split_column``, ``cash_column``
and ``from_factor``.
Everything else in this module is private and may change in any release.
"""

from __future__ import annotations

import datetime as _dt
import functools
import math
import re
import warnings

import numpy as np

from . import frames
from .diagnostics import WeirWarning
from .panel import named

__all__ = ["events", "unadjust", "split_column", "cash_column", "from_factor"]

KINDS = ("split", "dividend", "roll")
# the event input's fields an action doesn't set (a split's cash, a dividend's split, ...): no change
DEFAULTS = {"split": 1.0, "cash": 0.0, "roll": 1.0}
GAP_DEFAULT = {"gap": 0.0}  # phase 5: a difference roll's new - old, which only a back-adjusting program reads


def _columns(table) -> dict:
    kind = frames.frame_kind(table)
    if kind is not None:
        cols = frames.frame_columns(table, kind)
    elif isinstance(table, dict):
        cols = table
    elif hasattr(table, "columns"):
        cols = {c: table[c] for c in table.columns}
    else:
        raise TypeError(f"an actions table is a pandas or Polars DataFrame, a pyarrow Table or a dict of columns, not "
                        f"`{type(table).__name__}`")
    return frames.Columns(cols, "the actions table")


def _pandas_frame(cols):
    """An Arrow or Polars table's columns, or a dict's, as a pandas DataFrame: times keep their zone, and a repeated
    column, which nothing reads, is left out."""
    import pandas as pd

    from .events import _source_zone
    out = {}
    for name in cols:
        try:
            col = cols[name]
        except frames.NotOneColumn:
            continue
        zone = _source_zone(col)
        values = pd.Series(_values(frames.time_values(col)))
        out[name] = values if zone is None else values.dt.tz_localize("UTC").dt.tz_convert(zone)
    return pd.DataFrame(out)


def is_event_table(table) -> bool:
    """Whether ``table`` is already in the event input's form (``events()``'s output, or a live event log): it has
    ``known_at`` and ``effective`` and no ``kind``."""
    try:
        cols = _columns(table)
    except TypeError:
        return False
    return "known_at" in cols and "effective" in cols and "kind" not in cols


# A time of day in text, midnight too: "09:30", "20240103T0930", "9 am", "2024-01-03 09", "202401030930" and a last
# number of four or six digits after the year, "20240103 0930" or "3 Jan 2024 0930"
_TIME_OF_DAY = re.compile(r":|\dT\d|\d\s*[ap]m\b|\d{4}-\d\d?-\d\d? \d|^\d{10,14}$|\d{4}.*\s\d{4}(\d\d)?$",
                          re.IGNORECASE)


@functools.lru_cache(maxsize=4096)
def _is_date_text(text) -> bool:
    """Whether text names a day and no time of day: nothing in it looks like one, and pandas reads it as a midnight.
    Text that pandas can't read counts as a date: reading the column then raises pandas' own error."""
    import pandas as pd
    if _TIME_OF_DAY.search(text):
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # that it reads 13/02/2024 with the day first: said when the column is read
        try:
            t = pd.Timestamp(text)
        except (ValueError, OverflowError):
            return True
    return t is pd.NaT or t == t.normalize()


def _is_date(v) -> bool:
    """Whether one value is a date, not a time: a ``datetime.date``, a ``datetime64`` in days, or text with no
    time of day, such as ``"2024-01-03"`` or ``"1/3/2024"``."""
    if isinstance(v, np.datetime64):
        return np.datetime_data(v.dtype)[0] in ("D", "W", "M", "Y")
    if isinstance(v, str):
        return bool(v.strip()) and _is_date_text(v.strip())
    return isinstance(v, _dt.date) and not isinstance(v, _dt.datetime)


def _instants(values, tz, what, at) -> np.ndarray:
    """``values`` as float µs (NaN where missing), each read by its own type, so no row changes how another is read.
    Dates need ``tz``: ``at="start"`` reads a date as the start of that local day (an action's effective date:
    pre-market bars on the ex-date trade in new shares), ``at="end"`` as its end (an announcement date, as design 0023
    D2 reads a date). Naive times are UTC, or local times in ``tz`` when it is given; numbers are microseconds."""
    import pandas as pd

    from . import calendars as cals
    from .clock import dates_to_us, to_us
    given = _values(values)
    s = np.empty(len(given), dtype=object)
    for i, v in enumerate(given):  # one by one: a `datetime64` in days keeps its unit, and is a date
        s[i] = v
    s = pd.Series(s, dtype=object)
    missing = s.isna().to_numpy() | s.map(lambda v: isinstance(v, str) and not v.strip()).to_numpy(dtype=bool)
    out = np.full(len(s), np.nan)
    if missing.all():  # an empty table too
        return out
    kinds = np.array(["" if gone else
                      "number" if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) else
                      "date" if _is_date(v) else "text" if isinstance(v, str) else
                      "aware" if getattr(v, "tzinfo", None) is not None else "time"
                      for v, gone in zip(s, missing)], dtype=object)
    for i in np.flatnonzero((kinds == "date") | (kinds == "text")):
        if isinstance(s.iloc[i], str) and s.iloc[i].strip().lower() in ("nat", "nan"):
            raise ValueError(f"timestamp input `{what}` has missing values (NaT) at row {i}")
    rows = {k: np.flatnonzero(kinds == k) for k in ("number", "date", "text", "aware", "time")}
    if len(rows["number"]):  # microseconds, as Weir's engines take them
        out[rows["number"]] = np.asarray(s.iloc[rows["number"]].tolist(), dtype=np.float64)
    if len(rows["date"]):
        if tz is None:
            raise ValueError(f"`{what}` holds dates: say which time zone a date is in, "
                             f"`weir.actions.events(table, tz=\"America/New_York\")` (a date means the "
                             f"{'start' if at == 'start' else 'end'} of that local day)")
        text = [i for i in rows["date"] if isinstance(s.iloc[i], str)]
        if text and len(rows["text"]):
            raise ValueError(f"`{what}` is text that mixes dates (row {int(text[0])}: {s.iloc[text[0]]!r}) and times "
                             f"(row {int(rows['text'][0])}: {s.iloc[rows['text'][0]]!r}): a date means the "
                             f"{'start' if at == 'start' else 'end'} of its day, so give a time on every row, or "
                             "`datetime.date` and `datetime` objects, which can be told apart")
        days = np.empty(len(s), dtype="datetime64[D]")
        if text:  # together, so that they are read in one format, as pandas finds it from the first
            days[text] = pd.to_datetime([s.iloc[i].strip() for i in text]).to_numpy().astype("datetime64[D]")
        for i in set(rows["date"].tolist()) - set(text):
            days[i] = np.datetime64(s.iloc[i], "D")
        days = days[rows["date"]]
        if at == "end":
            out[rows["date"]] = dates_to_us(days, tz, at="end")
        else:
            z = cals.zone(tz)
            out[rows["date"]] = [float(cals.instant(d.astype(_dt.date), _dt.timedelta(0), z)) for d in days]
    for kind in ("text", "aware", "time"):
        if not len(rows[kind]):
            continue
        idx = pd.DatetimeIndex(pd.to_datetime(s.iloc[rows[kind]].tolist(), utc=kind == "aware"))
        if idx.tz is None:
            idx = idx.tz_localize(tz if tz is not None else "UTC", nonexistent="shift_forward", ambiguous="NaT")
        out[rows[kind]] = to_us(idx, what)
    return out


def validate(effective, split, cash, roll, where, gap=None) -> None:
    """The checks every action passes, in a backtest's table and in a live push alike (design 0020, §4.2):
    ``effective`` is a time (whole µs within 2^53, as the Rust engine takes it), ``split`` and ``roll`` are finite and positive, and ``cash`` is finite
    and at least 0 (0 is no dividend: a split's or a roll's cash); ``gap``, when given (a difference roll's new - old),
    is finite. Arrays (or floats) of one length; ``where(i)``
    names action ``i`` in the error. Raises ``ValueError`` at the first action that fails, before anything
    changes."""
    effective, split, cash, roll = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (effective, split, cash,
                                                                                             roll))
    bad = np.flatnonzero(np.isnan(effective))
    if len(bad):
        raise ValueError(f"{where(int(bad[0]))} needs `effective`, the time it takes effect")
    from .clock import MAX_US
    # whole microseconds within 2^53, however given (a datetime is converted unchecked): what the Rust engine takes
    bad = np.flatnonzero(~(np.isfinite(effective) & (effective == np.floor(effective)) & (np.abs(effective) <= MAX_US)))
    if len(bad):
        raise ValueError(f"`effective` of {where(int(bad[0]))} must be whole microseconds of at most 2^53 since the "
                         f"epoch (about the year 2255), not {float(effective[bad[0]])!r}")
    for f, v in (("split", split), ("roll", roll)):
        bad = np.flatnonzero(~(np.isfinite(v) & (v > 0.0)))
        if len(bad):
            raise ValueError(f"`{f}` of {where(int(bad[0]))} must be finite and positive, not {float(v[bad[0]])!r}")
    bad = np.flatnonzero(~(np.isfinite(cash) & (cash >= 0.0)))
    if len(bad):
        raise ValueError(f"`cash` of {where(int(bad[0]))} must be finite and at least 0, not {float(cash[bad[0]])!r}")
    if gap is not None:
        gap = np.atleast_1d(np.asarray(gap, dtype=np.float64))
        bad = np.flatnonzero(~np.isfinite(gap))
        if len(bad):
            raise ValueError(f"`gap` of {where(int(bad[0]))} must be finite, not {float(gap[bad[0]])!r}")


def only_gaps(split, cash, roll, where) -> None:
    """A program with back-adjusted prices (design 0020, phase 5) takes difference rolls only: a split, a dividend or a
    ratio roll raises ``ValueError`` at the first one."""
    split, cash, roll = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (split, cash, roll))
    bad = np.flatnonzero((split != 1.0) | (cash != 0.0) | (roll != 1.0))
    if len(bad):
        i = int(bad[0])
        what = "a split" if split[i] != 1.0 else "a dividend" if cash[i] != 0.0 else "a ratio roll (new / old)"
        raise ValueError(f"{where(i)} is {what}, but `adjusted(..., method=\"difference\")` takes difference rolls only: "
                         "a roll's gap `new - old`, with method \"difference\" in the actions table or `gap=` in a live "
                         "push")


def method_error(name: str) -> str:
    return (f"a difference roll (`gap`, new - old) for `{name}`, which adjusts by ratio: give the roll's new / old, or "
            "adjust with `adjusted(close, method=\"difference\")` (design 0020, phase 5)")


def for_program(ev, decl, name: str):
    """``events``' table as the ``actions`` input ``decl`` of the program ``name`` reads it: a program with
    back-adjusted prices takes difference rolls only (``gap``, 0 in a table without them), every other program none.
    ``ValueError`` otherwise."""
    import pandas as pd
    cols = _columns(ev)
    if not decl.gaps:
        if "gap" in cols and (np.asarray(_values(cols["gap"]), dtype=np.float64) != 0.0).any():
            raise ValueError(method_error(name))
        return ev
    only_gaps(*(np.asarray(_values(cols[f]), dtype=np.float64) for f in ("split", "cash", "roll")), _table_row)
    if "gap" in cols:
        return ev
    return pd.DataFrame({**{c: _values(v) for c, v in cols.items()}, "gap": np.zeros(len(_values(cols["effective"])))})


def late_warning(what: str) -> str:
    """W0911's message, for ``what`` ("an action of `actions` was", "3 actions (the first at row 2) were")."""
    return (f"W0911: {what} announced after taking effect: an action is applied on the first row at or after its "
            "announcement, as live trading could have applied it, not at its effective time")


def _table_row(i: int) -> str:
    return f"the action at row {i}"


def events(table, *, tz: str | None = None):
    """The actions table as the ``actions`` event input (design 0020, §4.2): a pandas DataFrame with
    ``instrument`` (if the table has one), ``known_at`` (integer µs), ``effective`` (µs), ``split``, ``cash`` and
    ``roll``, one row per action, in the table's order; and ``gap`` if the table has difference rolls: rolls whose
    ``method`` is ``"difference"`` instead of ``"ratio"`` (or empty), and whose value is the gap ``new - old`` in price,
    any finite number. Only a program with ``adjusted(..., method="difference")`` reads those.

    ``effective`` is a timestamp, or a date that means the start of that day in ``tz``; ``announced`` (optional)
    a timestamp, or a date that means the end of that day (design 0023, D2). ``known_at`` is ``announced``, or
    ``effective`` when there is none. Every other ``value`` is finite and positive. Each row is one action: two equal
    dividends on one date are both paid, and a row given twice applies twice. An action announced after its
    effective time warns W0911: it applies late, when it was known.

    A table already in the event input's form (or a live event log) is returned as it is, after the same checks
    (``validate``) and the same W0911; it must have every field (``KeyError`` otherwise). One that isn't a pandas
    DataFrame is returned as one, since every reader of this function's result takes that."""
    import pandas as pd
    if is_event_table(table):
        cols = _columns(table)
        missing = [f for f in ("split", "cash", "roll") if f not in cols]
        if missing:
            raise KeyError(f"an actions table in the event input's form needs columns `known_at`, `effective`, "
                           f"`split`, `cash` and `roll` (and `instrument` on a panel); missing `{missing[0]}`. A "
                           "table with `kind` and `value` columns instead is converted, with the other fields at "
                           f"their defaults {DEFAULTS}")
        known = _instants(_values(cols["known_at"]), tz, "known_at", "end")
        effective = _instants(_values(cols["effective"]), tz, "effective", "start")
        fields = [np.asarray(_values(cols[f]), dtype=np.float64) for f in ("split", "cash", "roll")]
        validate(effective, *fields, _table_row,
                 np.asarray(_values(cols["gap"]), dtype=np.float64) if "gap" in cols else None)
        _warn_late(known, effective)
        if "instrument" in cols:
            cols["instrument"]  # one column, or refused by name
        return table if isinstance(table, pd.DataFrame) else _pandas_frame(cols)
    cols = _columns(table)
    for need in ("effective", "kind", "value"):
        if need not in cols:
            raise KeyError(f"an actions table needs columns `effective`, `kind` and `value` (and optionally "
                           f"`instrument`, `announced`); missing `{need}`; columns: {sorted(map(str, cols))}")
    read = {c: cols[c] for c in cols  # one column each, or refused by name; the others aren't read
            if c in ("effective", "kind", "value", "announced", "instrument", "method")}
    frame = pd.DataFrame({c: v if isinstance(v, pd.Timestamp) else _values(v) for c, v in read.items()})
    kinds = frame["kind"].astype(str).tolist()
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise ValueError(f"unknown action kind {bad[0]!r}: one of {list(KINDS)}")
    diff = np.zeros(len(frame), dtype=bool)
    if "method" in frame:
        diff = (frame["method"].astype(str) == "difference").to_numpy(dtype=bool)
        other = np.flatnonzero(diff & (np.array(kinds, dtype=object) != "roll"))
        if len(other):
            raise ValueError(f"{_table_row(int(other[0]))} is a {kinds[int(other[0])]} with method \"difference\": only a "
                             "roll has one (its gap, new - old)")
        named = frame["method"]
        odd = np.flatnonzero(~diff & (np.array(kinds, dtype=object) == "roll") & named.notna().to_numpy()
                             & ~named.astype(str).isin(("ratio", "")).to_numpy())
        if len(odd):
            raise ValueError(f"unknown method {named.iloc[int(odd[0])]!r} of {_table_row(int(odd[0]))}: \"ratio\" (new / "
                             "old, the default) or \"difference\" (new - old)")
    value = pd.to_numeric(frame["value"], errors="coerce").to_numpy(dtype=np.float64)
    wrong = np.flatnonzero(~np.isfinite(value) | (value <= 0.0) & ~diff)
    if len(wrong):
        i = int(wrong[0])
        if diff[i]:
            raise ValueError(f"{_table_row(i)} has value {frame['value'].iloc[i]!r}: a difference roll's gap (new - old) "
                             "is a finite price difference")
        raise ValueError(f"{_table_row(i)} has value {frame['value'].iloc[i]!r}: every value is finite and positive "
                         "(a split's new shares per old, a dividend's cash per share, a roll's new / old)")
    effective = _instants(_values(cols["effective"], len(frame)), tz, "effective", "start")
    known = effective.copy()
    if "announced" in frame:
        announced = _instants(_values(cols["announced"], len(frame)), tz, "announced", "end")
        known = np.where(np.isnan(announced), effective, announced)
    out = {}
    if "instrument" in frame:
        out["instrument"] = frame["instrument"].to_numpy(dtype=object)
    out["known_at"] = known.astype(np.int64)
    out["effective"] = effective
    for field, kind in (("split", "split"), ("cash", "dividend"), ("roll", "roll")):
        out[field] = np.where((np.array(kinds) == kind) & ~diff, value, DEFAULTS[field])
    if diff.any():
        out["gap"] = np.where(diff, value, 0.0)
    validate(effective, out["split"], out["cash"], out["roll"], _table_row)
    _warn_late(known, effective)
    return pd.DataFrame(out)


def effective_us(ev, tz: str | None = None) -> np.ndarray:
    """The ``effective`` column of a table ``events`` has checked, as float µs: a column of datetimes in any unit
    or time zone is converted as the checks read it, never taken as its own unit's count."""
    import pandas as pd
    col = ev["effective"]
    if isinstance(getattr(col, "dtype", None), pd.DatetimeTZDtype) or np.asarray(_values(col)).dtype.kind == "M":
        return _instants(_values(col), tz, "effective", "start")
    return np.asarray(col, dtype=np.float64)


def _values(col, n=1):
    """A column's values, one value given for a whole column of ``n`` rows (a ``Timestamp``) included."""
    import pandas as pd
    if isinstance(col, pd.Timestamp):
        return [col] * n
    return col.to_numpy() if hasattr(col, "to_numpy") else list(col)


def _warn_late(known, effective) -> None:
    """W0911, once per table: the actions whose ``known_at`` is after ``effective``."""
    late = np.flatnonzero(np.asarray(known, dtype=np.float64) > np.asarray(effective, dtype=np.float64))
    if len(late):
        n = len(late)
        what = f"{n} actions (the first at row {int(late[0])}) were" if n > 1 else f"{_table_row(int(late[0]))} was"
        from .engine_py import _user_stacklevel
        warnings.warn(late_warning(what), WeirWarning, stacklevel=_user_stacklevel())


def of_one(ev, table: str = "event input `actions`", have: str = "this backtest has one",
           instead: str = "or run a panel") -> None:
    """Refuse a table (``events``' result) with several instruments for the bars of one, whose name isn't known: every
    row would count for it. An ``actions`` event input's words (``weir.events.prepare``)."""
    if "instrument" not in ev:
        return
    n = len(set(ev["instrument"].tolist()))
    if n > 1:
        raise ValueError(f"{table} has events for {n} instruments, but {have}: pass its events only, {instead}")


def of_many(ev, table: str = "event input `actions`") -> None:
    """Refuse a table that doesn't say whose its actions are, for a panel: each would count for every instrument. The
    words are an ``actions`` event input's (``Signal._lane_events``). A table without rows says nothing wrong."""
    if "instrument" not in ev and len(ev):
        raise KeyError(f"{table} is per instrument on a panel: its table needs an `instrument` column")


def strangers(ev, known, table: str = "event input `actions`", where: str = "in the panel",
              then: str = "they are never applied", level: int | None = None) -> None:
    """W0918, as an event input warns: the actions of instruments that aren't among ``known``."""
    if "instrument" not in ev:
        return
    known = set(known)
    others = [v for v in ev["instrument"].tolist() if v not in known]
    if not others:
        return
    names = sorted({str(v) for v in others})
    from .engine_py import _user_stacklevel
    warnings.warn(f"W0918: {table} has {len(others)} event(s) for instrument(s) with no rows {where} "
                  f"({', '.join(names[:5])}{', ...' if len(names) > 5 else ''}): {then}. Check the instrument labels",
                  WeirWarning, stacklevel=_user_stacklevel() if level is None else level)


def _whose(ev, long, single) -> None:
    """The three checks above, for the functions that read the actions table and the bars outside a backtest."""
    if single:
        of_one(ev, "`actions`", "the bars have one", "or bars indexed by (time, instrument)")
    else:
        of_many(ev, "`actions`")
        strangers(ev, long.index.get_level_values(1), "`actions`", "in the bars")


BY_TIME = " indexed by time, or by (time, instrument)"


def _long(bars, name="bars"):
    """``(frame, single)``: a long frame or Series indexed by (time, instrument), and whether it was one
    instrument."""
    import pandas as pd
    if isinstance(bars.index, pd.MultiIndex):
        if bars.index.nlevels == 2:
            from . import checks
            checks.index_way(bars.index, name)
        return bars, False
    out = bars.copy()
    out.index = pd.MultiIndex.from_arrays([bars.index, np.zeros(len(bars), dtype=object)])
    return out, True


def _times_us(index) -> np.ndarray:
    from .clock import times_us
    return times_us(index, "bars")


def _check_units(actions, long) -> None:
    """W0983, for the functions that read the actions table and the bars outside a backtest."""
    from . import checks
    cols = _columns(actions)
    if "effective" in cols:
        checks.time_unit("effective", cols["effective"], None, event=True)
    checks.time_unit("the index", long.index.levels[0], None)


def unadjust(bars, actions, as_of, *, prices=("open", "high", "low", "close"), volumes=(), tz: str | None = None):
    """A vendor's adjusted bars turned back into the prices that traded (design 0020, D4), outside the signal.

    ``bars``: a pandas DataFrame indexed by time (one instrument) or by (time, instrument), adjusted as of
    ``as_of`` (the date the vendor's data was fetched). ``actions``: the actions table (``events``' input; ``tz``
    reads its dates). Only actions effective at or before ``as_of`` are undone, each on the rows before its
    effective time, latest first. The prices are multiplied by a split's ``q`` (by 1/100 before a 1-for-100
    reverse split, where the vendor multiplied them by 100), divided by a roll's ratio, and divided by a
    dividend's factor ``1 - D / previous close``, with the previous close the raw one in the shares trading after
    the date's splits and rolls (as ``adjusted(close, dividends=True)`` computes it), so a split and a dividend on
    one date come back exactly. ``volumes`` names volume columns the vendor adjusted too (Yahoo's intraday volumes
    are not), which are divided by the splits' ``q``. Prices back-adjusted by difference (rolls with method
    ``"difference"``) are moved back by each later roll's gap, ``new - old``; such a table holds nothing else. A table
    with several instruments is refused for one instrument's bars, and one without an `instrument` column for a
    panel's. Returns a copy."""
    import pandas as pd

    from . import checks
    from .expr import dividend_factor
    frames.pandas_table(bars, "unadjust", "bars", BY_TIME)
    ev = events(actions, tz=tz)
    checks.timed(bars.index, "`unadjust` undoes the `actions`")
    long, single = _long(bars)
    _whose(ev, long, single)
    _check_units(actions, long)
    out = long.copy()
    gaps = "gap" in ev
    if gaps:
        only_gaps(ev["split"], ev["cash"], ev["roll"], _table_row)
    cutoff = float(_instants(pd.Series([as_of]), tz, "as_of", "end")[0])
    ev = ev[effective_us(ev, tz) <= cutoff]
    inst_level = long.index.get_level_values(1)
    close_all = out["close"].to_numpy(dtype=np.float64) if "close" in out else None
    for inst in pd.unique(inst_level):
        rows = np.flatnonzero(named(inst_level, inst))
        t = _times_us(long.index.get_level_values(0)[rows])
        order = np.argsort(t, kind="stable")
        rows, t = rows[order], t[order]
        mine = ev if single or "instrument" not in ev else ev[named(ev["instrument"].to_numpy(), inst)]
        if not len(mine):
            continue
        if gaps:  # a vendor's Panama series: each row is raw plus the gaps of the rolls after it
            eff, gap = effective_us(mine, tz), np.asarray(mine["gap"], dtype=np.float64)
            later = np.array([math.fsum(gap[eff > ti]) for ti in t])
            for c in prices:
                if c in out:
                    v = out[c].to_numpy(dtype=np.float64).copy()
                    v[rows] = v[rows] - later
                    out[c] = v
            continue
        k_price = np.ones(len(rows))  # what the vendor multiplied each row's prices by, for the actions done so far
        k_vol = np.ones(len(rows))
        eff = effective_us(mine, tz)
        close = None if close_all is None else close_all[rows]
        for e in sorted(set(eff.tolist()), reverse=True):
            g = mine[eff == e]
            q = float(np.prod(np.asarray(g["split"], dtype=np.float64)))
            roll = float(np.prod(np.asarray(g["roll"], dtype=np.float64)))
            d = float(np.sum(np.asarray(g["cash"], dtype=np.float64)))
            before = t < e
            if not before.any():
                continue
            factor = (1.0 / q) * roll
            if d != 0.0:
                if close is None:
                    raise ValueError("a dividend needs the bars' `close` column: its factor is 1 - D / previous close")
                seen = np.flatnonzero(before & np.isfinite(close))
                if not len(seen):
                    raise ValueError(f"a dividend of {inst!r} effective at {pd.Timestamp(int(e), unit='us', tz='UTC')} "
                                     "has no close before it: its factor is 1 - D / previous close")
                p = int(seen[-1])
                # the vendor's close there is raw / step - D (the dividend's factor times the split's, on the raw
                # close), once the later actions' factors are taken out: so the raw close is step x (that + D)
                step = q / roll
                raw_prev = step * (close[p] / k_price[p] + d)
                factor *= dividend_factor(d, raw_prev, step)
            k_price[before] *= factor
            k_vol[before] *= 1.0 / q
        for c in prices:
            if c in out:
                v = out[c].to_numpy(dtype=np.float64).copy()
                v[rows] = v[rows] / k_price
                out[c] = v
        for c in volumes:
            if c in out:
                v = out[c].to_numpy(dtype=np.float64).copy()
                v[rows] = v[rows] * k_vol
                out[c] = v
    if single:
        out.index = bars.index
    return out


def split_rows(t, effective, split) -> np.ndarray:
    """The broker's split on each of one lane's present rows (design 0020, §4.2 and D7): the product of the ``q``
    of the actions due on the row, those with ``effective`` after the lane's previous present row and at or before
    this one, announced or not; 1 on a row with none. An action on a missing bar is folded into the lane's next
    present row. Actions effective at or before the lane's first row are absorbed (its first row already trades in
    the shares after them, as the adjust kernel's anchor), and those after its last row never apply. Several on one
    row multiply in order of ``effective``, then in the table's order, with ``*`` only.

    ``t`` (the rows' times, increasing), ``effective`` and ``split`` are float arrays in µs and ratios."""
    t = np.asarray(t, dtype=np.float64)
    effective = np.asarray(effective, dtype=np.float64)
    split = np.asarray(split, dtype=np.float64)
    out = np.ones(len(t))
    if not len(t):
        return out
    at = np.searchsorted(t, effective, side="left")  # the first present row with t >= effective
    for j in np.argsort(effective, kind="stable"):
        i = int(at[j])
        if 0 < i < len(t) and split[j] != 1.0:
            out[i] = out[i] * split[j]
    return out


def splits_later(effective, split) -> list:
    """For actions due on one row, in the order they are folded (by ``effective``): the product of the ``q`` of those
    that take effect after each one, which a dividend per share of its own day is divided by to be per share trading on
    the row (design 0020, §11: the share basis), as the adjust kernel does it."""
    out = [1.0] * len(effective)
    later = at = 1.0  # the splits taking effect after the action, and those at its own time and after
    for i in range(len(effective) - 1, -1, -1):
        if i + 1 == len(effective) or effective[i] < effective[i + 1]:
            later = at
        at = at * split[i]
        out[i] = later
    return out


def cash_rows(t, effective, cash, split) -> np.ndarray:
    """The broker's cash dividend on each of one lane's present rows (design 0020, phase 4): the sum of the ``cash``
    (D, per share) of the actions due on the row, by ``split_rows``' rule: those with ``effective`` after the lane's
    previous present row and at or before this one, announced or not; 0 on a row with none. An action on a missing bar
    is folded into the lane's next present row; one effective at or before the lane's first row is absorbed, and one
    after its last row is never paid. Several on one row are added in order of ``effective``, then in the table's
    order, as the adjust kernel sums them. The sum is per share trading on the row: a D is first divided by the
    ``split`` of the actions due there that take effect after it, so it is paid on the shares of its own day."""
    t = np.asarray(t, dtype=np.float64)
    effective, cash, split = (np.asarray(v, dtype=np.float64) for v in (effective, cash, split))
    out = np.zeros(len(t))
    if not len(t):
        return out
    at = np.searchsorted(t, effective, side="left")  # the first present row with t >= effective
    due: dict = {}
    for j in np.argsort(effective, kind="stable"):
        if 0 < at[j] < len(t):
            due.setdefault(int(at[j]), []).append(j)
    for i, rows in due.items():
        for j, q in zip(rows, splits_later(effective[rows], split[rows])):
            if cash[j] != 0.0:
                out[i] = out[i] + cash[j] / q
    return out


def split_column(bars, actions, *, tz: str | None = None):
    """The broker's ``_split`` column derived from the actions table (design 0020, §4.2 and D7): a pandas Series
    aligned with ``bars`` (a frame indexed by time, or by (time, instrument)), ``q`` (new shares per old) on the
    bar where a split takes effect and 1.0 elsewhere, on each instrument's own rows (``split_rows``: an action on a
    missing bar is folded into the instrument's next present row). ``backtest(..., actions=)`` derives it this way
    for a strategy or portfolio whose broker splits; a ``_split`` column in the data wins over it. A table with
    several instruments is refused for one instrument's bars, and one without an `instrument` column for a panel's."""
    return _broker_column(bars, actions, tz, ("split",), split_rows, "_split")


def cash_column(bars, actions, *, tz: str | None = None):
    """The broker's ``_cash`` column derived from the actions table (design 0020, phase 4): a pandas Series aligned
    with ``bars`` (a frame indexed by time, or by (time, instrument)), the cash dividend per share on its ex-date's
    bar and 0.0 elsewhere, on each instrument's own rows (``cash_rows``: a dividend on a missing bar is paid on the
    instrument's next present row). ``backtest(..., actions=)`` derives it this way for a strategy or portfolio with
    ``dividends="cash"``; a ``_cash`` column in the data wins over it. Its table is checked as ``split_column``'s."""
    return _broker_column(bars, actions, tz, ("cash", "split"), cash_rows, "_cash")


def _broker_column(bars, actions, tz, fields, rows_of, name):
    """``fields`` of the actions table on each instrument's own rows of ``bars``, by ``rows_of``."""
    import pandas as pd

    from . import checks
    frames.pandas_table(bars, f"{name[1:]}_column", "bars", BY_TIME)
    ev = events(actions, tz=tz)
    checks.timed(bars.index, f"`{name[1:]}_column` derives `{name}` from `actions`")
    long, single = _long(bars)
    _whose(ev, long, single)
    _check_units(actions, long)
    out = np.zeros(len(long))
    inst_level = long.index.get_level_values(1)
    t_all = _times_us(long.index.get_level_values(0))
    eff_all = effective_us(ev, tz)
    values = [np.asarray(ev[f], dtype=np.float64) for f in fields]
    for inst in pd.unique(inst_level):
        rows = np.flatnonzero(named(inst_level, inst))
        order = np.argsort(t_all[rows], kind="stable")
        rows = rows[order]
        mine = (np.ones(len(ev), dtype=bool) if single or "instrument" not in ev
                else named(ev["instrument"].to_numpy(), inst))
        out[rows] = rows_of(t_all[rows], eff_all[mine], *(v[mine] for v in values))
    return pd.Series(out, index=bars.index, name=name)


def from_factor(factor, kind: str = "split", *, close=None, rtol: float = 1e-9):
    """Actions from a per-bar cumulative factor column (design 0020, D4): ``factor`` is the vendor's adjusted
    price over the raw one (Yahoo's ``adjclose / close``, CRSP's ``cfacpr`` inverted), a pandas Series indexed by
    time or by (time, instrument). Each change becomes one action, effective at the first row with the new
    value: for ``kind="split"`` its value is the ratio of the factors (new shares per old), for ``"roll"`` the
    inverse, and for ``"dividend"`` the cash per share, which needs the raw ``close`` (a Series like ``factor``).
    Only ratios are used, so the date the factor is anchored to doesn't matter. Changes within ``rtol`` are
    rounding, not actions. Returns the actions table (``events``' input)."""
    import pandas as pd
    if kind not in KINDS:
        raise ValueError(f"unknown action kind {kind!r}: one of {list(KINDS)}")
    if kind == "dividend" and close is None:
        raise ValueError("from_factor(kind=\"dividend\") needs `close=`, the raw close: D = previous close x "
                         "(1 - previous factor / factor)")
    for name, x in (("factor", factor), ("close", close)):
        if x is not None:
            frames.pandas_table(x, "from_factor", name, BY_TIME, series=True)
    f, single = _long(factor, "factor")
    c = None if close is None else _long(close, "close")[0]
    rows = []
    for inst in pd.unique(f.index.get_level_values(1)):
        s = f.xs(inst, level=1).sort_index()
        v = s.to_numpy(dtype=np.float64)
        if (~np.isfinite(v) | (v <= 0)).any():
            raise ValueError(f"the factor of {inst!r} must be finite and positive on every row")
        cc = None if c is None else c.xs(inst, level=1).reindex(s.index).to_numpy(dtype=np.float64)
        for i in range(1, len(v)):
            r = v[i] / v[i - 1]
            if abs(r - 1.0) <= rtol:
                continue
            if kind == "split":
                value = r
            elif kind == "roll":
                value = 1.0 / r
            else:
                value = cc[i - 1] * (1.0 - v[i - 1] / v[i])
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"the factor of {inst!r} changes at {s.index[i]} to a {kind} of {value!r}")
            rows.append((inst, s.index[i], kind, value))
    out = pd.DataFrame(rows, columns=["instrument", "effective", "kind", "value"])
    return out.drop(columns="instrument") if single else out


# --- runtime checks of an adjusting program (design 0020, phase 1): the same in a backtest and live ---------------
def bad_dividends(cash, step, prev) -> np.ndarray:
    """Where a dividend can't be applied (W0218): cash ``D`` due on the row whose factor (``expr.dividend_factor``,
    on the previous raw close ``prev`` and the row's ``step``) isn't finite and positive: ``D`` at or above the
    previous close in the row's shares, or no previous close. ``adjusted(..., dividends=True)`` leaves it out."""
    from .expr import dividend_factor
    cash, step, prev = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (cash, step, prev))
    with np.errstate(all="ignore"):
        f = dividend_factor(cash, prev, step)
    return (cash != 0.0) & ~((f > 0.0) & (f < np.inf))


def roll_steps(r_before, r_after) -> np.ndarray:
    """The step a broker that splits (design 0020, phase 3: flag bit 1) is still exposed to on a row: the rolls'
    alone, ``R`` before the row over ``R`` after it (1 when the product of the rolls didn't move). The broker
    rescales across a split on its bar (``_split``), so only a roll leaves a position in the old units (W0217).
    ``r_before`` and ``r_after`` are ``(R, G)`` pairs, ``G`` the sum of the difference rolls' gaps (phase 5): where it
    moved the step is NaN, which is not 1: a roll by difference has no ratio."""
    (r0, g0), (r1, g1) = ((np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in p) for p in (r_before, r_after))
    with np.errstate(all="ignore"):
        return np.where(g0 != g1, np.nan, np.where(r0 == r1, 1.0, r0 / r1))


def lane_roll_steps(r, g=None) -> np.ndarray:
    """``roll_steps`` over one lane's rows: ``R`` before the lane's first row is 1, and ``G`` 0 (always, without
    ``g``)."""
    r = np.asarray(r, dtype=np.float64)
    g = np.zeros(len(r)) if g is None else np.asarray(g, dtype=np.float64)
    return roll_steps((np.r_[1.0, r[:-1]], np.r_[0.0, g[:-1]]), (r, g))


def held_across(step, held) -> np.ndarray:
    """Where a split or roll takes effect on a position or a waiting order (W0217): the row's step (q / roll)
    isn't 1 and the exposure held into the row (``held``: the previous row's, NaN or 0 when there is none) isn't
    0."""
    step, held = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (step, held))
    return (step != 1.0) & (held != 0.0) & ~np.isnan(held)


def dividend_warning(name: str, what: str) -> str:
    """W0218's message, for ``what`` ("3 dividends (the first on row 12) were", "a dividend of `X` was")."""
    return (f"W0218: `{name}`: {what} at or above the previous close, or had no previous close: its factor "
            "1 - D / previous close isn't positive, so `adjusted(..., dividends=True)` leaves it out (the return "
            "over its row is off, the rows after it are not); check the actions table")


def split_warning(name: str, what: str) -> str:
    """W0217's message, for ``what`` ("2 splits or rolls (the first on row 40)", "a split or roll of `X`")."""
    return (f"W0217: `{name}` held a position, or had an order waiting, across {what}: the broker rescales "
            "across a split on its bar (design 0020), but not across a roll, so from that bar its P&L and levels "
            "are in the old contract's units, and an order sized or priced before it fills in them; flatten and "
            "cancel before the roll takes effect, or leave the instrument out")


def watch(memo, cash, step, close, exposed) -> tuple:
    """One row of the live checks of one lane (W0218 and W0217): ``(bad dividend, exposed across)`` from the
    adjust kernel's ``cash`` and ``step`` on the row, the row's raw close (None when the program applies no
    dividends, so W0218 doesn't apply) and
    whether the program is exposed after the row (a position or an order waiting; NaN if it holds none), the batch
    checks' values on that row. ``memo`` keeps the last raw close seen (carried over missing values, as the
    program's ``ffill``) and the exposure held into the row: the lane's ``AdjustState``, so a snapshot keeps it."""
    bad = close is not None and bool(bad_dividends(cash, step, memo.prev)[0])
    across = bool(held_across(step, memo.exposed)[0])
    if close is not None and close == close:
        memo.prev = close
    memo.exposed = exposed
    return bad, across


def lane_checks(cash, step, close, held) -> tuple:
    """The batch checks of one lane (W0218 and W0217): ``(bad dividend rows, exposed-across rows)`` as boolean
    arrays, from the adjust kernel's ``cash`` and ``step`` channels, the raw close (None when the program applies
    no dividends) and the exposure after each row (a position or an order waiting, non-zero; None for a program
    that holds none)."""
    n = len(step)
    bad = np.zeros(n, dtype=bool)
    if close is not None:
        c = np.asarray(close, dtype=np.float64)
        valid = np.where(~np.isnan(c), np.arange(n), -1)
        last = np.maximum.accumulate(valid) if n else valid
        filled = np.where(last >= 0, c[np.maximum(last, 0)], np.nan)
        prev = np.concatenate(([np.nan], filled[:-1])) if n else filled
        bad = bad_dividends(cash, step, prev) if n else bad
    across = np.zeros(n, dtype=bool)
    if held is not None and n:
        across = held_across(step, np.concatenate(([np.nan], np.asarray(held, dtype=np.float64)[:-1])))
    return bad, across
