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
- ``from_factor(factor, kind=...)`` turns a per-bar cumulative factor column
  (CRSP's ``cfacpr``, Yahoo's ``adjclose / close``) into actions. Only its
  ratios are used, so it doesn't matter what date it is anchored to.
"""

from __future__ import annotations

import datetime as _dt
import math
import warnings

import numpy as np

from .diagnostics import WeirWarning

KINDS = ("split", "dividend", "roll")
FIELDS = ("effective", "split", "cash", "roll")  # the event input's fields, in order (§4.2)
_DEFAULT = {"split": 1.0, "cash": 0.0, "roll": 1.0}


def _pd():
    import pandas as pd
    return pd


def _columns(table) -> dict:
    from . import frames
    kind = frames.frame_kind(table)
    if kind is not None:
        return dict(frames.frame_columns(table, kind))
    if isinstance(table, dict):
        return dict(table)
    if hasattr(table, "columns"):
        return {c: table[c] for c in table.columns}
    raise TypeError(f"an actions table is a pandas or Polars DataFrame, a pyarrow Table or a dict of columns, not "
                    f"`{type(table).__name__}`")


def is_event_table(table) -> bool:
    """Whether ``table`` is already in the event input's form (``events()``'s output, or a live event log)."""
    try:
        cols = _columns(table)
    except TypeError:
        return False
    return "known_at" in cols and "effective" in cols and "kind" not in cols


def _is_dates(values) -> bool:
    """A column of dates: ``datetime.date`` objects, ``datetime64[D]``, or strings with no time of day."""
    arr = np.asarray(values.to_numpy() if hasattr(values, "to_numpy") else list(values))
    if arr.dtype.kind == "M":
        return np.datetime_data(arr.dtype)[0] in ("D", "W", "M", "Y")
    present = [v for v in arr.tolist() if v is not None and not (isinstance(v, float) and v != v)]
    if not present:
        return False
    if all(isinstance(v, _dt.date) and not isinstance(v, _dt.datetime) for v in present):
        return True
    return all(isinstance(v, str) and len(v.strip()) == 10 for v in present)


def _instants(values, tz, what, at) -> np.ndarray:
    """``values`` as float µs (NaN where missing). Dates need ``tz``: ``at="start"`` reads a date as the start of
    that local day (an action's effective date: pre-market bars on the ex-date trade in new shares), ``at="end"``
    as its end (an announcement date, as design 0023 D2 reads a date). Naive times are UTC, or local times in
    ``tz`` when it is given."""
    from . import calendars as cals
    from .clock import dates_to_us, to_us
    pd = _pd()
    s = pd.Series(values.to_numpy() if hasattr(values, "to_numpy") else list(values), dtype=object)
    missing = s.isna().to_numpy() | s.map(lambda v: isinstance(v, str) and not v.strip()).to_numpy()
    out = np.full(len(s), np.nan)
    if missing.all():
        return out
    present = s[~missing]
    if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in present):
        out[~missing] = np.asarray(present.tolist(), dtype=np.float64)  # microseconds, as Weir's engines take them
        return out
    if _is_dates(present):
        if tz is None:
            raise ValueError(f"`{what}` holds dates: say which time zone a date is in, "
                             f"`weir.actions.events(table, tz=\"America/New_York\")` (a date means the "
                             f"{'start' if at == 'start' else 'end'} of that local day)")
        days = pd.to_datetime(present.astype(str)).to_numpy().astype("datetime64[D]")
        if at == "end":
            out[~missing] = dates_to_us(days, tz, at="end")
        else:
            z = cals.zone(tz)
            out[~missing] = [float(cals.instant(d.astype(_dt.date), _dt.timedelta(0), z)) for d in days]
        return out
    stamps = pd.to_datetime(present.tolist())
    idx = pd.DatetimeIndex(stamps)
    if idx.tz is None:
        idx = idx.tz_localize(tz if tz is not None else "UTC", nonexistent="shift_forward", ambiguous="NaT")
    out[~missing] = to_us(idx, what)
    return out


def events(table, *, tz: str | None = None):
    """The actions table as the ``actions`` event input (design 0020, §4.2): a pandas DataFrame with
    ``instrument`` (if the table has one), ``known_at`` (integer µs), ``effective`` (µs), ``split``, ``cash`` and
    ``roll``, one row per action, in the table's order.

    ``effective`` is a timestamp, or a date that means the start of that day in ``tz``; ``announced`` (optional)
    a timestamp, or a date that means the end of that day (design 0023, D2). ``known_at`` is ``announced``, or
    ``effective`` when there is none. Rows must be finite and positive; exact duplicates are dropped. An action
    announced after its effective time warns W0911: it applies late, when it was known. A table already in this
    form (or a live event log) is returned as it is."""
    pd = _pd()
    if is_event_table(table):
        return table
    cols = _columns(table)
    for need in ("effective", "kind", "value"):
        if need not in cols:
            raise KeyError(f"an actions table needs columns `effective`, `kind` and `value` (and optionally "
                           f"`instrument`, `announced`); missing `{need}`; columns: {sorted(map(str, cols))}")
    frame = pd.DataFrame({c: (cols[c].to_numpy() if hasattr(cols[c], "to_numpy") else list(cols[c]))
                          for c in cols})
    keys = [c for c in ("instrument", "effective", "kind", "value", "announced") if c in frame]
    frame = frame.loc[~frame[keys].astype(str).duplicated()].reset_index(drop=True)
    kinds = frame["kind"].astype(str).tolist()
    bad = [k for k in kinds if k not in KINDS]
    if bad:
        raise ValueError(f"unknown action kind {bad[0]!r}: one of {list(KINDS)}")
    if "method" in frame and (frame["method"].astype(str) == "difference").any():
        raise ValueError("a roll with method=\"difference\" (Panama back-adjustment) is additive: it needs "
                         "`BackAdjustedPrice`, design 0020's phase 5; give ratio rolls (new / old)")
    value = pd.to_numeric(frame["value"], errors="coerce").to_numpy(dtype=np.float64)
    wrong = np.flatnonzero(~np.isfinite(value) | (value <= 0.0))
    if len(wrong):
        i = int(wrong[0])
        raise ValueError(f"action at row {i} has value {frame['value'].iloc[i]!r}: every value is finite and positive "
                         "(a split's new shares per old, a dividend's cash per share, a roll's new / old)")
    effective = _instants(frame["effective"], tz, "effective", "start")
    if np.isnan(effective).any():
        raise ValueError(f"action at row {int(np.argmax(np.isnan(effective)))} has no `effective` time")
    known = effective.copy()
    if "announced" in frame:
        announced = _instants(frame["announced"], tz, "announced", "end")
        known = np.where(np.isnan(announced), effective, announced)
    late = np.flatnonzero(known > effective)
    if len(late):
        warnings.warn(f"W0911: {len(late)} action(s) announced after they took effect (first at row {int(late[0])}): "
                      "each is applied on the first row at or after its announcement, as live trading could have "
                      "applied it, not at its effective time", WeirWarning, stacklevel=_stacklevel())
    out = {}
    if "instrument" in frame:
        out["instrument"] = frame["instrument"].to_numpy(dtype=object)
    out["known_at"] = known.astype(np.int64)
    out["effective"] = effective
    for field, kind in (("split", "split"), ("cash", "dividend"), ("roll", "roll")):
        out[field] = np.where(np.array(kinds) == kind, value, _DEFAULT[field])
    return pd.DataFrame(out)


def _stacklevel() -> int:
    from .engine_py import _user_stacklevel
    return _user_stacklevel()


def session_dates(stamps, tz: str = "America/New_York", cutoff: str = "16:00"):
    """The local date a vendor's split stamp takes effect on: its date in ``tz``, or the next day for a stamp at
    or after ``cutoff`` (Yahoo stamps a split at the open, 13:30 or 14:30 UTC; a stamp at midnight UTC is 19:00 or
    20:00 in New York the evening before, and means the next day). The bull-flag study's rule (``Splits``), as
    ``datetime.date`` objects for ``events(..., tz=tz)``."""
    pd = _pd()
    h, m = (int(x) for x in cutoff.split(":"))
    shift = pd.Timedelta(hours=24 - h, minutes=-m)
    return list((pd.to_datetime(pd.Series(list(stamps)), utc=True).dt.tz_convert(tz) + shift).dt.date)


def _long(bars):
    """``(frame, single)``: a long frame indexed by (time, instrument), and whether it was one instrument."""
    pd = _pd()
    if isinstance(bars.index, pd.MultiIndex):
        return bars, False
    out = bars.copy()
    out.index = pd.MultiIndex.from_arrays([bars.index, np.zeros(len(bars), dtype=object)])
    return out, True


def _times_us(index) -> np.ndarray:
    from .clock import to_us
    pd = _pd()
    idx = pd.DatetimeIndex(index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    return np.asarray(to_us(idx, "bars"), dtype=np.float64)


def unadjust(bars, actions, as_of, *, prices=("open", "high", "low", "close"), volumes=(), tz: str | None = None):
    """A vendor's adjusted bars turned back into the prices that traded (design 0020, D4), outside the signal.

    ``bars``: a pandas DataFrame indexed by time (one instrument) or by (time, instrument), adjusted as of
    ``as_of`` (the date the vendor's data was fetched). ``actions``: the actions table (``events``' input; ``tz``
    reads its dates). Only actions effective at or before ``as_of`` are undone, each on the rows before its
    effective time: a split divides the prices by its ``q`` (1/100 before a 1-for-100 reverse split, as the
    vendor multiplied them by 100), a roll multiplies them by its ratio, and a dividend divides them by ``1 - D /
    previous raw close``. ``volumes`` names volume columns the vendor adjusted too (Yahoo's intraday volumes are
    not), which are multiplied back by the splits' ``q``. Returns a copy."""
    pd = _pd()
    ev = events(actions, tz=tz)
    long, single = _long(bars)
    out = long.copy()
    cutoff = float(_instants(pd.Series([as_of]), tz, "as_of", "end" if _is_dates([as_of]) else "start")[0])
    ev = ev[np.asarray(ev["effective"], dtype=np.float64) <= cutoff]
    inst_level = long.index.get_level_values(1)
    for inst in pd.unique(inst_level):
        mask = np.asarray(inst_level == inst)
        rows = np.flatnonzero(mask)
        t = _times_us(long.index.get_level_values(0)[rows])
        order = np.argsort(t, kind="stable")
        rows, t = rows[order], t[order]
        mine = ev if single or "instrument" not in ev else ev[ev["instrument"].to_numpy() == inst]
        if not len(mine):
            continue
        k_price = np.ones(len(rows))
        k_vol = np.ones(len(rows))
        eff = np.asarray(mine["effective"], dtype=np.float64)
        close = out["close"].to_numpy(dtype=np.float64)[rows] if "close" in out else None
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
                p = int(np.flatnonzero(before)[-1])
                raw_prev = close[p] / k_price[p]
                factor *= 1.0 - d / raw_prev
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


def from_factor(factor, kind: str = "split", *, close=None, rtol: float = 1e-9):
    """Actions from a per-bar cumulative factor column (design 0020, D4): ``factor`` is the vendor's adjusted
    price over the raw one (Yahoo's ``adjclose / close``, CRSP's ``cfacpr`` inverted), a pandas Series indexed by
    time or by (time, instrument). Each change becomes one action, effective at the first row with the new
    value: for ``kind="split"`` its value is the ratio of the factors (new shares per old), for ``"roll"`` the
    inverse, and for ``"dividend"`` the cash per share, which needs the raw ``close`` (a Series like ``factor``).
    Only ratios are used, so the date the factor is anchored to doesn't matter. Changes within ``rtol`` are
    rounding, not actions. Returns the actions table (``events``' input)."""
    pd = _pd()
    if kind not in KINDS:
        raise ValueError(f"unknown action kind {kind!r}: one of {list(KINDS)}")
    if kind == "dividend" and close is None:
        raise ValueError("from_factor(kind=\"dividend\") needs `close=`, the raw close: D = previous close x "
                         "(1 - previous factor / factor)")
    f = factor if isinstance(factor.index, pd.MultiIndex) else pd.Series(
        factor.to_numpy(), index=pd.MultiIndex.from_arrays([factor.index, np.zeros(len(factor), dtype=object)]))
    c = None
    if close is not None:
        c = close if isinstance(close.index, pd.MultiIndex) else pd.Series(
            close.to_numpy(), index=pd.MultiIndex.from_arrays([close.index, np.zeros(len(close), dtype=object)]))
    single = not isinstance(factor.index, pd.MultiIndex)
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
            value = r if kind == "split" else 1.0 / r if kind == "roll" else cc[i - 1] * (1.0 - v[i - 1] / v[i])
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"the factor of {inst!r} changes at {s.index[i]} to a {kind} of {value!r}")
            rows.append((inst, s.index[i], kind, value))
    out = pd.DataFrame(rows, columns=["instrument", "effective", "kind", "value"])
    return out.drop(columns="instrument") if single else out
