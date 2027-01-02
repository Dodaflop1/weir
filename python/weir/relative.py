"""Results against a benchmark (design 0025, phase 1).

``stats(benchmark=, rf=)`` adds beta, alpha, correlation, the tracking error,
the information ratio, capture and the benchmark's own numbers to a result's
``stats()``; ``by_year`` and ``by_month`` cut the result into calendar rows.
All of it is post-processing of ``res.equity``, on ``stats()``'s period grid.

**Alignment (§3.1, as built in design 0025 §14).** Each benchmark print is
paired with the strategy *as of* the print: its last bar at or before it,
never a later one. A print counts only if the strategy has a new bar since the
previous print; the others are merged into the next pair that counts, on both
sides (W0942). Each pair is filed under the strategy's period, on ``stats()``'s
grid, of the bar it was sampled from. Markets that close at different times
of day still share only part of each period's move, so their daily beta reads
low; a weekly ``freq`` narrows that. A strategy period with no pair
is merged into the next one (W0941); a stretch the benchmark doesn't cover is
dropped (W0940). Each return is annualised by the periods of ``stats()``'s
grid it covers. Timestamps are taken as given: a series stamped at the bar's open
and one stamped at its close are a bar apart, and Weir can't tell (W0943 flags
the commonest case, daily closes stamped at midnight).

**Ruin.** A ruined strategy counts up to its ruin, with -100% there, as in
``stats()``. A benchmark at or below zero is refused.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import ...``.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np

from .clock import time_index
from .sums import dot

Z = 1.96          # the two-sided 95% quantile stats() uses for every interval
FLAT = 1e-9       # a spread below this fraction of the returns' size is rounding, not a spread
MEASURES = ("beta", "beta_lo", "beta_hi", "alpha_pct", "alpha_pct_lo", "alpha_pct_hi", "correlation",
            "active_return_pct", "tracking_error_pct", "information_ratio", "information_ratio_lo",
            "information_ratio_hi", "up_capture_pct", "down_capture_pct")


class Returns:
    """A benchmark given as per-period returns (0.01 for 1%), compounded into
    a value from 1. Leading NaNs (``pct_change``'s first row) are the start,
    at 1; a NaN later, or a return at or below -1, is refused. Without a
    leading NaN, the first return has no earlier value to start from and is
    not compared (W0944). ``name`` defaults to the series' name."""

    def __init__(self, series, name=None):
        import pandas as pd
        if not isinstance(series, pd.Series):
            raise TypeError(f"Returns takes a pandas Series of returns, not {type(series).__name__}")
        r = series.astype(float)
        v = r.to_numpy()
        given = np.flatnonzero(~np.isnan(v))
        start = int(given[0]) if len(given) else len(v)
        gap = np.flatnonzero(np.isnan(v[start:]))
        if len(gap):
            raise ValueError(f"Returns: the return at {r.index[start + gap[0]]} is NaN; only leading NaNs (the "
                             "first row of pct_change) are allowed")
        low = np.flatnonzero(v[start:] <= -1.0)
        if len(low):
            k = start + low[0]
            raise ValueError(f"Returns: the return at {r.index[k]} is {v[k]:g}, at or below -1 (a loss of 100% "
                             "or more): the benchmark's value would reach zero")
        if start == 0 and len(v):
            _warn(f"W0944: the first return ({v[0]:g} at {r.index[0]}) has no earlier value to start from, so it "
                  "is not compared; start the series with NaN, as pct_change does, to mark where it begins")
        self.returns = r
        self.name = series.name if name is None else name

    def values(self):
        """The compounded value: 1 before the first return, times (1 + r) at each one."""
        return (1.0 + self.returns.fillna(0.0)).cumprod()

    def __repr__(self) -> str:
        return f"<weir Returns {self.name!r}: {len(self.returns)} periods>"


class Tables:
    """``by_year`` and ``by_month`` for ``Result``, ``PanelResult`` and ``PortfolioResult``, which give
    ``equity``, ``trades`` (with ``exit_time``) and ``capital``. Being one also makes a result a valid
    benchmark (D1)."""

    @property
    def events(self) -> dict:
        """For each event input (design 0023, §4), one row per event saying on which row it became visible:
        ``visible_on`` (the first row whose end reaches its ``known_at + delay``; an order decided there fills at
        the next open) and ``at_open_on`` (what ``at_open`` and ``exit_on_close`` read), with ``known_at``,
        ``effective_at`` and ``row`` (its row in the table passed). Empty without event inputs. See
        ``weir.events.visibility``."""
        if not hasattr(self, "_events"):
            later = getattr(self, "_events_later", None)
            self._events = later() if later is not None else {}
        return self._events

    def by_year(self, benchmark=None, periods=252, freq="B"):
        """One row per calendar year (in the equity's time zone), cut at the bars' own timestamps:
        ``return_pct`` (the year's last equity over the previous year's, over ``capital`` for the first year),
        ``sharpe`` with its interval and ``max_drawdown_pct`` (from the year's opening value), both on
        ``stats()``'s grid within the year, ``trades`` closed in the year, ``periods``, and ``partial`` (the
        sample starts or ends inside the year). With ``benchmark=``, ``compared_pct`` and ``benchmark_pct``,
        both over the periods the two share, and ``excess_pct``, their difference. A ruined account's rows
        stop at the ruin's year, which shows -100%. Design 0025, D8."""
        return _calendar(self, False, benchmark, periods, freq)

    def by_month(self, benchmark=None, periods=252, freq="B"):
        """``by_year`` by (year, month); ``.unstack()`` gives the year x month grid."""
        return _calendar(self, True, benchmark, periods, freq)


# --- the benchmark and the alignment ------------------------------------------------------------------------
def _benchmark(b):
    """D1: the benchmark's values (positive, NaN prints dropped) and its name."""
    import pandas as pd
    if isinstance(b, Returns):
        v, name = b.values(), b.name
    elif isinstance(b, Tables):
        owner = getattr(b, "strategy", None) or b.portfolio
        v, name = b.equity, owner.name
    elif isinstance(b, pd.Series):
        v, name = b, b.name
    else:
        raise TypeError(f"a benchmark is a pandas Series of values (a price, an index, a NAV), a Weir result, or "
                        f"weir.Returns(series) for returns, not {type(b).__name__}")
    v = v.set_axis(time_index(v.index)).astype(float).dropna()
    if not (v.index.is_unique and v.index.is_monotonic_increasing):
        raise ValueError("the benchmark's index must be increasing, with no repeated label")
    low = np.flatnonzero(v.to_numpy() <= 0.0)
    if len(low):
        k = low[0]
        hint = (" If these are returns, wrap them: weir.Returns(series)." if type(b) is pd.Series else "")
        raise ValueError(f"the benchmark is {v.iloc[k]:g} at {v.index[k]}: a benchmark must stay above zero (it is "
                         f"something to hold).{hint}")
    return v, name


def _counted(equity, ruined=...):
    """The equity that counts (LUC-69) and the ruin's label: all of the equity and None, or the equity up to the
    ruin, which counts as 0. ``ruined`` is ``stats()``'s when given; otherwise it is found by the same rule, the
    first bar at or below zero (``research.py``, which holds that rule too, can't be changed: a live shadow run
    hashes it)."""
    import pandas as pd
    eq = pd.Series(equity).astype(float)
    if ruined is ...:
        low = np.flatnonzero(eq.to_numpy() <= 0.0)
        ruined = eq.index[low[0]] if len(low) else None
    if ruined is None:
        return eq, None
    k = int(np.flatnonzero(eq.index == ruined)[0])
    live = eq.iloc[:k + 1].copy()
    live.iloc[k] = 0.0
    return live, ruined


def resampled(s, freq, how, origin=None):
    """``getattr(s.resample(freq), how)()``, also where pandas can't make its grid because a midnight it needs is
    skipped or repeated by the clocks: the data's first day (São Paulo and Havana, 4 November 2018), or a label. Where
    pandas can, the result is its own. Otherwise:

    - bins of hours, minutes and shorter count from the first instant of the first day, as pandas counts them from
      midnight;
    - bins of days and longer are made on the local clock, each time at least the one before (a repeated hour stays in
      its day), and a label moves to the first instant of its day.

    Every period of a result comes from here (``research.py`` can't be changed, as a live shadow run hashes it: see
    ``stats``).

    ``origin``, a naive UTC time: where bins that pandas counts from the data's first day count from instead (hours and
    shorter, days, and several weeks, months or other calendar units: with a time zone, from its local day), so a part
    of the data has the periods of the whole (design 0027)."""
    import pandas as pd
    if origin is not None:
        step = pd.tseries.frequencies.to_offset(freq)
        day, tz = isinstance(step, pd.offsets.Day), s.index.tz
        calendar = not isinstance(step, (pd.offsets.Tick, pd.offsets.Day))
        if step.n == 1 and (calendar or day and tz is not None):
            origin = None  # on the calendar: the same wherever the data starts
        elif calendar:
            return _from_first(s, step, freq, how, origin)
        elif day and tz is not None:
            return _local_days(s, step.n, how, origin)
        elif tz is not None:  # by the clock
            out = resampled(s.set_axis(s.index.tz_convert("UTC").tz_localize(None)), freq, how, origin)
            return out.set_axis(out.index.tz_localize("UTC").tz_convert(tz))
        elif day:  # the same bins: pandas 3.0 takes no origin with days (2 and 3.1 do)
            freq = pd.offsets.Hour(24 * step.n)
    try:
        return getattr(s.resample(freq, **({} if origin is None else {"origin": origin})), how)()
    except Exception as e:     # a ValueError, or pytz's own errors before pandas 3, which aren't
        text = f"{type(e).__name__} {e}".lower()
        if s.index.tz is None or not any(x in text for x in ("nonexistent", "ambiguous", "infer dst")):
            raise
    tz, step = s.index.tz, pd.tseries.frequencies.to_offset(freq)
    if isinstance(step, pd.offsets.Tick) and not isinstance(step, pd.offsets.Day):
        start = _day_start(s.index.min().tz_localize(None).normalize(), tz).tz_convert("UTC")
        out = getattr(s.set_axis(s.index.tz_convert("UTC")).resample(freq, origin=start), how)()
        return out.set_axis(out.index.tz_convert(tz))
    local = pd.DatetimeIndex(np.maximum.accumulate(s.index.tz_localize(None).to_numpy()), name=s.index.name)
    out = getattr(s.set_axis(local).resample(freq), how)()
    return out.set_axis(_day_start(out.index, tz))


def _from_first(s, step, freq, how, origin):
    """``resampled`` in bins of several calendar units (``"2W"``, ``"3ME"``), which pandas counts from the first row's
    day: the bins it makes of data that starts on ``origin``'s day, from the first one with a row in ``s``."""
    import pandas as pd
    tz = s.index.tz

    def row(day):  # an empty row, for pandas to count from
        at = _day_start(day, tz) if tz is not None else day
        return s.index.insert(0, at.as_unit(s.index.unit))

    def local(t):
        return (t if tz is None else t.tz_localize(None)).normalize()
    first = local(s.index.min())
    start = local(origin if tz is None else origin.tz_localize("UTC").tz_convert(tz))
    if first == start:
        return resampled(s, freq, how)
    if first < start:  # rows that came later, at the front: whole steps back from the first bin's edge
        start = local(resampled(pd.Series(0.0, index=row(start)[:1]), freq, "count").index[0])
        while start > first:
            start = (start - step).normalize()
    index = row(start)
    there = resampled(pd.Series(np.r_[np.nan, np.zeros(len(s))], index=index), freq, "count").to_numpy() > 0
    out = resampled(pd.Series(np.r_[np.nan, s.to_numpy(dtype=np.float64)], index=index, name=s.name), freq, how)
    return out.iloc[int(np.argmax(there)):]


def _local_days(s, n, how, origin):
    """``resampled`` in bins of ``n`` local days, counted from ``origin``'s. A row's day is the last one that had begun,
    each at its first instant, so it doesn't depend on the rows around it, nor on how long the days are."""
    import pandas as pd
    tz = s.index.tz
    first = origin.tz_localize("UTC").tz_convert(tz).tz_localize(None).normalize()
    around = pd.Timedelta(days=1)  # clocks set back over midnight: the local date is the day before's
    days = pd.date_range(s.index.min().tz_localize(None).normalize() - around,
                         s.index.max().tz_localize(None).normalize() + around, freq="D")
    day = days[np.searchsorted(_day_start(days, tz).as_unit("us").asi8, s.index.as_unit("us").asi8, side="right") - 1]
    out = resampled(s.set_axis(day.rename(s.index.name)), f"{n}D", how, first)
    return out.set_axis(_day_start(out.index, tz))


def _next_label(label, freq):
    """The label after ``label`` on ``resampled``'s grid: hours and shorter by the clock, days and longer on the local
    calendar, so that a midnight the clocks skip or repeat is its day's first instant here too."""
    import pandas as pd
    step = pd.tseries.frequencies.to_offset(freq)
    if label.tz is None or isinstance(step, pd.offsets.Tick) and not isinstance(step, pd.offsets.Day):
        return pd.date_range(label, periods=2, freq=freq)[-1]
    return _day_start(pd.date_range(label.tz_localize(None).normalize(), periods=2, freq=freq)[-1], label.tz)


def _day_start(day, tz):
    """The first instant of each local day: midnight, its first pass, or what follows a skipped one."""
    import pandas as pd
    first = True if isinstance(day, pd.Timestamp) else np.ones(len(day), dtype=bool)
    return day.tz_localize(tz, ambiguous=first, nonexistent="shift_forward")


def stats(equity, trade_pnl, capital, periods=252, freq="B") -> dict:
    """``weir.research.stats()``, with its periods from ``resampled``."""
    from .research import _stats
    return _stats(equity, trade_pnl, capital, periods, freq, last=lambda e: resampled(e, freq, "last"))


def _at_midnight(index) -> np.ndarray:
    """Which of ``index``'s times are their local day's first instant: midnight, or what follows a skipped one."""
    if index.tz is None:
        return np.asarray(index == index.normalize())
    local = index.tz_localize(None)
    day = local.normalize()
    first = _day_start(day, index.tz)
    return np.asarray((local == day) | (index == first))


def _grid(e, freq):
    """``stats()``'s periods: ``e`` resampled to ``freq`` with ``.last()`` (with a DatetimeIndex), forward-filled."""
    import pandas as pd
    if isinstance(e.index, pd.DatetimeIndex) and freq:
        e = resampled(e, freq, "last")
    return e.ffill().dropna()


def from_opening(base, equity, opening, freq, last=None) -> dict:
    """``base``, a ``weir.research.stats()`` dict of ``equity``, with ``max_drawdown_pct`` counted from ``opening``, the
    equity the bars began with (the capital; a later live warmup's own opening equity). ``research.stats`` starts it at
    the end of the first period, so it leaves out a loss made in that period (LUC-199), and that file can't be changed:
    a live shadow run hashes it. Everything else, the Sharpe ratio included, stays. A NaN ``opening`` (not known) and a
    ruined account (-100%) leave ``base`` as it is. ``last``: a sweep's cached ``resample(freq).last()``."""
    import pandas as pd
    if base["ruined"] is not None or not opening > 0.0:
        return base
    e = equity
    if isinstance(e.index, pd.DatetimeIndex) and freq:
        e = resampled(e, freq, "last") if last is None else last(e)
    e = e.dropna().to_numpy(dtype=float)
    if not len(e):
        return base
    v = np.r_[float(opening), e]
    return {**base, "max_drawdown_pct": float((v / np.maximum.accumulate(v) - 1).min() * 100)}


def _zoned(s, tz, what):
    """``s`` in time zone ``tz``; a naive index against an aware one is refused."""
    if (s.index.tz is None) != (tz is None):
        raise ValueError(f"{what} has {'a naive' if s.index.tz is None else 'an aware'} DatetimeIndex and the "
                         f"strategy's equity {'an aware' if tz is not None else 'a naive'} one; localize both, or "
                         "neither")
    return s if tz is None else s.tz_convert(tz)


def _asof(s, at, what):
    """``s``'s last value at or before each instant of ``at`` (NaN before its first): never a later one. Without
    a DatetimeIndex, the value at each label of ``at``, which must all be in ``s``."""
    import pandas as pd
    if isinstance(at, pd.DatetimeIndex):
        s = _zoned(s, at.tz, what)
        pos = s.index.searchsorted(at, side="right") - 1
        out = s.to_numpy()[np.maximum(pos, 0)]
        out[pos < 0] = np.nan
        return out
    missing = at.difference(s.index)
    if len(missing):
        raise ValueError(f"{what} has no DatetimeIndex, so its labels must match the strategy's exactly; "
                         f"{len(missing)} don't, the first {missing[0]!r}")
    return s.reindex(at).to_numpy()


def _bins(index, freq):
    """Each timestamp's period label under ``freq`` (``index`` sorted)."""
    import pandas as pd
    counts = resampled(pd.Series(1, index=index), freq, "count")
    return pd.DatetimeIndex(np.repeat(counts.index, counts.to_numpy()))


def _prints(equity, e, b, freq):
    """Every benchmark print, as a DataFrame with ``e`` (the strategy as of the print), ``b``, ``at`` (the
    print's instant), ``own`` (the strategy has a bar since the previous print), ``bar`` (the label of the bar
    ``e`` comes from, or of its period on the ``freq`` grid), ``label`` (the period the pair is filed under:
    ``bar`` with ``freq``, else the print's own label), ``printed`` (the print's own period) and ``period``
    (that period, numbered). Also the strategy's own periods (those with a bar), its grid (``stats()``'s
    periods, on which a return's span is counted), and the last ``printed`` a pair may have."""
    import pandas as pd
    if not isinstance(e.index, pd.DatetimeIndex):
        # labels match against all of the equity's; a ruin's 0 carries to the labels after it
        full = e.reindex(equity.index)
        values = _asof(full.ffill(), b.index, "the benchmark")
        own = full.reindex(b.index).notna().to_numpy()
        real = e.dropna()
        rows = pd.DataFrame({"e": values, "b": b.to_numpy(), "at": b.index, "own": own, "bar": b.index,
                             "label": b.index, "printed": b.index, "period": np.arange(len(b))}, index=b.index)
        return rows, real, real.index, real.index[-1] if len(real) else None
    pos = e.index.searchsorted(b.index, side="right") - 1
    values = np.where(pos >= 0, e.to_numpy()[np.maximum(pos, 0)], np.nan)
    own = (pos >= 0) & (pos > np.r_[-1, pos[:-1]])       # the first print after each new bar
    rows = pd.DataFrame({"e": values, "b": b.to_numpy(), "at": b.index, "own": own}, index=b.index)
    if not freq:
        rows = rows.assign(bar=e.index[np.maximum(pos, 0)], label=b.index, printed=b.index,
                           period=np.arange(len(b)))
        return rows, e, e.index, e.index[-1] if len(e) else None
    printed = _bins(b.index, freq)
    rows = rows.assign(bar=_bins(e.index, freq)[np.maximum(pos, 0)], printed=printed,
                       period=np.r_[0, np.cumsum(printed[1:] != printed[:-1])])
    rows["label"] = rows["bar"]
    real, grid = resampled(e, freq, "last").dropna(), _grid(e, freq).index
    # a print may come at most in the period after the strategy's last one (its last bar's close, say)
    limit = _next_label(real.index[-1], freq) if len(real) else None
    return rows, real, grid, limit


def _align(equity, ruined, b, freq):
    """§3.1: the strategy and the benchmark on their common periods P, as a DataFrame indexed by P's labels with
    ``e``, ``b``, ``at`` (the instant of the benchmark print each pair is taken at) and ``span`` (how many of
    ``stats()``'s periods each return covers: more than 1 where periods were merged). Warns W0940 to W0943."""
    import pandas as pd
    e, _ = _counted(equity, ruined)
    dated = isinstance(e.index, pd.DatetimeIndex)
    if dated != isinstance(b.index, pd.DatetimeIndex):
        raise TypeError("the strategy's equity and the benchmark must both have a DatetimeIndex, or neither")
    if dated:
        b = _zoned(b, e.index.tz, "the benchmark")
        e = e.dropna()
    rows, real, grid, limit = _prints(equity, e, b, freq)
    rows = rows[rows["e"].notna()]
    # a ruin counts at the first print at or after it, and nothing later does; without one, nothing after the
    # strategy counts either: a later print would compare the benchmark with a strategy that is over
    zero = np.flatnonzero(rows["e"].to_numpy() <= 0.0)
    if len(zero):
        rows = rows.iloc[:zero[0] + 1].copy()
        rows.iloc[-1, rows.columns.get_loc("own")] = True
    elif limit is not None:
        rows = rows[rows["printed"] <= limit]
    pair = rows[rows["own"]]
    if dated and not len(zero):
        # a print after the strategy's last bar stands in for its last period only when that has no pair of its own
        late = (pair["at"] > e.index[-1]).to_numpy() & pair["label"].duplicated(keep=False).to_numpy()
        pair = pair[~late]
    if len(pair):      # a period's last pair
        pair = pair[np.r_[pair["label"].to_numpy()[1:] != pair["label"].to_numpy()[:-1], True]]
    if not len(pair):
        raise ValueError(f"the strategy and the benchmark have no period in common (the strategy runs "
                         f"{_span(real)}, the benchmark {_span(b)})")
    used, period = pair["period"].to_numpy(), rows["period"].to_numpy()
    inside = np.unique(period[(period > used[0]) & (period < used[-1])])
    _report(real, pair.set_index("label"), b, len(np.setdiff1d(inside, used)), dated and not freq)
    if dated and _at_midnight(b.index).all() and not _at_midnight(e.index).all():
        _warn("W0943: every benchmark print is stamped at midnight, and the strategy has bars later in the day: "
              "daily closes stamped with their date are compared with the strategy's value at the start of that "
              "day. Stamp the benchmark at the time it was taken (its close)")
    # each return covers the grid periods since the previous pair's (at least 1)
    span = np.maximum(np.diff(grid.searchsorted(pd.Index(pair["bar"]), side="right")), 1)
    out = pair.set_index("label")[["e", "b", "at"]].assign(span=np.r_[0, span])
    out.index.name = None
    return out


def _report(real, pair, b, unused, by_print):
    """W0940 (the strategy's periods outside the benchmark's), W0941 (the strategy's periods no pair is filed
    under) and W0942 (the benchmark's periods none of whose prints is paired)."""
    # the strategy's periods before the one P starts from (its value at P's first print), and after P
    first = real.index[max(real.index.searchsorted(pair.index[0], side="right") - 1, 0)]
    before, after = real[real.index < first], real[real.index > pair.index[-1]]
    if len(before) or len(after):
        cut = [f"{_span(s)} ({len(s):,} period{'s' * (len(s) != 1)})" for s in (before, after) if len(s)]
        _warn(f"W0940: the benchmark covers {_span(b)}; the strategy's {' and '.join(cut)} "
              f"{'is' if len(cut) == 1 else 'are'} not compared")
    inside = len(real) - len(before) - len(after)
    common = len(pair) if by_print else int(real.index.isin(pair.index).sum())
    if inside > common:
        k = inside - common
        _warn(f"W0941: {k:,} of the strategy's {inside:,} periods {_have(k)} no benchmark print paired with "
              f"{'it' if k == 1 else 'them'} (another calendar, or prints at another time of day?); each was merged "
              f"into the next period with one, so the relative statistics use {len(pair):,} periods")
    if unused:
        _warn(f"W0942: {unused:,} of the benchmark's {unused + len(pair):,} periods {_have(unused)} none of "
              f"{'its' if unused == 1 else 'their'} prints in the comparison: each shared the strategy's bar, or its "
              f"period, with another print that was used (another calendar, gaps in the strategy's data, or prints "
              f"at another time of day?); each was merged into the next period with one, so the relative statistics "
              f"use {len(pair):,} periods")


def _have(n) -> str:
    return "has" if n == 1 else "have"


def _when(t) -> str:
    import pandas as pd
    if isinstance(t, pd.Timestamp) and _at_midnight(pd.DatetimeIndex([t]))[0]:
        return t.strftime("%Y-%m-%d")
    return str(t)


def _span(s) -> str:
    return f"{_when(s.index[0])} to {_when(s.index[-1])}" if len(s) else "nothing"


def _warn(text: str) -> None:
    """A WeirWarning pointed at the user's call: the first frame outside the weir package (as W0910 is)."""
    from .diagnostics import WeirWarning
    pkg, level, f = os.path.dirname(os.path.abspath(__file__)) + os.sep, 1, sys._getframe(0)
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
        f, level = f.f_back, level + 1
    warnings.warn(text, WeirWarning, stacklevel=level)


# --- the statistics ---------------------------------------------------------------------------------------
def extend(base: dict, equity, benchmark, periods, freq, rf) -> dict:
    """``base`` (a ``stats()`` dict) followed by the relative keys of §3.2; ``base`` itself without a
    benchmark. A merged return covers more than one of ``stats()``'s periods, so there are fewer returns a year
    than ``periods``: the relative statistics and the benchmark's own are annualised by ``periods`` times the
    returns over the periods they cover, and a merged return's risk-free rate is its whole span's."""
    import pandas as pd
    if not (isinstance(rf, pd.Series) or (isinstance(rf, (int, float, np.number)) and not isinstance(rf, bool))):
        raise TypeError(f"rf= takes an annual rate (0.04 for 4%) or a pandas Series of annual rates, not "
                        f"{type(rf).__name__}")
    if benchmark is None:
        if isinstance(rf, pd.Series) or rf != 0:
            raise ValueError("rf= only changes alpha, which needs benchmark=")
        return base
    b, name = _benchmark(benchmark)
    pair = _align(equity, base["ruined"], b, freq)
    e, bv, span = pair["e"].to_numpy(), pair["b"].to_numpy(), pair["span"].to_numpy()[1:]
    rp, rb = e[1:] / e[:-1] - 1.0, bv[1:] / bv[:-1] - 1.0
    per_year = periods * len(span) / span.sum() if span.sum() != len(span) else periods
    own = stats(pd.Series(bv, index=pair.index), [], bv[0], periods=per_year, freq=None)
    first, last = (int(x) if isinstance(x, np.integer) else x for x in (pair.index[0], pair.index[-1]))
    return {**base, **measures(rp, rb, _per_period(rf, pair, periods) * span, per_year),
            "benchmark_sharpe": own["sharpe"], "benchmark_sharpe_lo": own["sharpe_lo"],
            "benchmark_sharpe_hi": own["sharpe_hi"], "benchmark_return_pct": own["return_pct"],
            "benchmark_max_drawdown_pct": own["max_drawdown_pct"],
            "benchmark_periods": len(rp), "benchmark_first": first, "benchmark_last": last, "benchmark_name": name}


def _per_period(rf, pair, periods):
    """D7: the risk-free rate of one period, for each return: an annual rate over ``periods``, or a series of
    annual rates taken as of the print that opens each return (the rate known when it starts)."""
    import pandas as pd
    if not isinstance(rf, pd.Series):
        return np.full(len(pair) - 1, float(rf) / periods)
    at = pd.DatetimeIndex(pair["at"]) if isinstance(pair.index, pd.DatetimeIndex) else pair.index
    rates = _asof(rf.astype(float).dropna(), at, "rf")[:-1]
    if np.isnan(rates).any():
        raise ValueError(f"rf has no rate at or before {at[np.flatnonzero(np.isnan(rates))[0]]}")
    return rates / periods


def measures(rp, rb, f, periods) -> dict:
    """§3.2 on per-period returns ``rp`` (the strategy) and ``rb`` (the benchmark), with per-period risk-free
    rates ``f``: beta and alpha (OLS on excess returns) with their intervals, the correlation of the excess
    returns, the active return, the tracking error, the information ratio with Lo's interval, and capture.
    All NaN below 3 returns. A spread smaller than ``FLAT`` times the returns' size counts as none (NaN
    ratios, a tracking error of 0)."""
    n = len(rp)
    if n < 3:
        return dict.fromkeys(MEASURES, math.nan)
    nan = math.nan
    # a sum of squares below this is rounding
    floor = (FLAT * math.sqrt((dot(rp, rp) + dot(rb, rb)) / (2 * n))) ** 2 * n
    x, y = rb - f, rp - f
    mx, my = x.sum() / n, y.sum() / n
    dx, dy = x - mx, y - my
    sxx, syy = (v if v > floor else 0.0 for v in (dot(dx, dx), dot(dy, dy)))
    sxy = dot(dx, dy) if sxx and syy else 0.0        # signed: a covariance can be negative
    beta = sxy / sxx if sxx else nan
    alpha = my - beta * mx
    se_b = se_a = nan
    if sxx:
        resid = y - alpha - beta * x
        s = math.sqrt(dot(resid, resid) / (n - 2))
        se_b, se_a = s / math.sqrt(sxx), s * math.sqrt(1.0 / n + mx * mx / sxx)
    a = rp - rb
    ma = a.sum() / n
    ssa = dot(a - ma, a - ma)
    sa = math.sqrt(ssa / (n - 1)) if ssa > floor else 0.0
    ir = ma / sa if sa else nan
    se_ir = math.sqrt((1 + 0.5 * ir * ir) / n)
    year, root = periods * 100.0, math.sqrt(periods)
    values = (beta, beta - Z * se_b, beta + Z * se_b, alpha * year, (alpha - Z * se_a) * year,
              (alpha + Z * se_a) * year, sxy / math.sqrt(sxx * syy) if sxx and syy else nan, ma * year,
              sa * root * 100.0, ir * root, (ir - Z * se_ir) * root, (ir + Z * se_ir) * root,
              _capture(rp, rb, rb > 0), _capture(rp, rb, rb < 0))
    return dict(zip(MEASURES, map(float, values)))


def _capture(rp, rb, side) -> float:
    """Morningstar's capture: the strategy's geometric mean return over the periods ``side`` picks, over the
    benchmark's, times 100. NaN with no such period, or a benchmark geometric mean of 0."""
    k = int(side.sum())
    if not k:
        return math.nan
    gp = float(np.prod(1.0 + rp[side])) ** (1.0 / k) - 1.0
    gb = float(np.prod(1.0 + rb[side])) ** (1.0 / k) - 1.0
    return gp / gb * 100.0 if gb != 0 else math.nan


# --- the calendar tables (D8) -----------------------------------------------------------------------------
COLUMNS = ["return_pct", "sharpe", "sharpe_lo", "sharpe_hi", "max_drawdown_pct", "trades", "periods", "partial"]


def _calendar(res, monthly, benchmark, periods, freq):
    """D8: one row per calendar unit of the bars' own timestamps."""
    import pandas as pd
    e, ruined = _counted(res.equity)
    e = e.dropna()
    if not isinstance(e.index, pd.DatetimeIndex):
        raise TypeError(f"by_{'month' if monthly else 'year'}() needs equity indexed by timestamps")
    units = _unit(e.index, monthly)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]]) if len(units) else np.array([], dtype=int)
    keys = units[starts]
    rows = [_row(e, i, j, res.capital, periods, freq) for i, j in zip(starts, np.r_[starts[1:], len(units)])]
    table = pd.DataFrame(rows, index=_labels(keys, monthly), columns=COLUMNS[:5] + ["periods"])
    table.insert(5, "trades", _trades(res.trades, keys, monthly, ruined))
    table["partial"] = _partial(e.index, keys, monthly)
    if benchmark is None:
        return table
    return table.assign(**_compared(res.equity, ruined, benchmark, freq, keys, monthly))


def _row(e, i, j, capital, periods, freq) -> dict:
    """One unit's numbers from bars ``i`` to ``j``: ``stats()`` on its grid, opened by the previous unit's last
    value (``capital`` for the first)."""
    import pandas as pd

    from .diagnostics import WeirWarning
    start = e.iloc[i - 1] if i else capital
    grid = _grid(e.iloc[i:j], freq).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)     # a ruin's row shows it: -100%
        s = stats(pd.Series(np.r_[start, grid]), [], start, periods=periods, freq=None)
    return {**{k: s[k] for k in COLUMNS[:5]}, "periods": len(grid)}


def _trades(trades, keys, monthly, ruined) -> list:
    """The trades closed in each unit, by exit time; after a ruin, none."""
    import pandas as pd
    exits = pd.DatetimeIndex(trades.get("exit_time", []))     # an empty trade table may have no such column
    if ruined is not None and len(exits):
        exits = exits[exits <= ruined]
    closed = _unit(exits, monthly)
    return [int((closed == key).sum()) for key in keys]


def _partial(index, keys, monthly) -> list:
    """§3.3: whether the first row starts after its unit does, and the last row ends before its unit does.

    Daily or denser data (a median gap between bars' dates under 7 days) counts the unit's trading days before
    the sample's first bar and after its last, whole, by date. Trading days are the days of the week with at
    least half as many bar dates as the busiest one: weekdays for stocks, Sunday to Friday for FX, every day for
    crypto. A stray bar doesn't make a day one, and a long gap in the data doesn't unmake one. A row is partial
    when the missing trading days reach the data's typical spacing (its median gap between dates, in trading
    days, at least 1), and at least 2 when the data doesn't trade every day of the week: without an exchange
    calendar, one missing day can't be told from a holiday.

    Sparser data asks whether a bar one median gap before the first, or after the last, would still fall in the
    unit: counted in whole months for monthly or sparser data (a median gap of 28 days or more), so bars dated
    at each period's start and bars dated at its end both work, and in calendar days for weekly data, with the
    same rule as daily data at the 7-day boundary. A sample within one day is partial, whatever its number of bars."""
    out = [False] * len(keys)
    if not len(keys):
        return out
    days = np.unique((index.tz_localize(None) if index.tz is not None else index).normalize()
                     .to_numpy().astype("datetime64[D]"))
    if len(days) < 2:
        return [True] * len(keys)
    start = np.datetime64(_bounds(keys[0], monthly)[0].date())
    end = np.datetime64(_bounds(keys[-1], monthly)[1].date())
    gap = float(np.median(np.diff(days).astype(np.int64)))
    if gap >= 28:      # monthly or sparser: in whole months, whether bars are dated at the start or the end
        step = max(1, round(gap / 30.4375))
        first, last, begin, stop = (int(d.astype("datetime64[M]").astype(np.int64))
                                    for d in (days[0], days[-1], start, end))
        out[0] = first - step >= begin
        out[-1] = out[-1] or last + step < stop
        return out
    if gap >= 7:       # weekly: in calendar days
        out[0] = int((days[0] - start).astype(np.int64)) >= gap
        out[-1] = out[-1] or int((end - days[-1]).astype(np.int64)) - 1 >= gap
        return out
    weekday = (days.astype(np.int64) + 3) % 7                        # 1970-01-01 was a Thursday; Monday is 0
    count = np.bincount(weekday, minlength=7)
    mask = [int(c >= 0.5 * count.max()) for c in count]
    spacing = max(1, math.ceil(np.median(np.busday_count(days[:-1], days[1:], weekmask=mask))))
    allowed = spacing if all(mask) else max(2, spacing)
    out[0] = int(np.busday_count(start, days[0], weekmask=mask)) >= allowed
    after = int(np.busday_count(days[-1] + np.timedelta64(1, "D"), end, weekmask=mask))
    out[-1] = out[-1] or after >= allowed
    return out


def _compared(equity, ruined, benchmark, freq, keys, monthly) -> dict:
    """D8's benchmark columns: each side's return over the common periods whose closing print is in the unit."""
    import pandas as pd
    b, _ = _benchmark(benchmark)
    pair = _align(equity, ruined, b, freq)
    units = _unit(pd.DatetimeIndex(pair["at"]), monthly)
    pe, pb = pair["e"].to_numpy(), pair["b"].to_numpy()
    compared, bench = np.full(len(keys), np.nan), np.full(len(keys), np.nan)
    for row, key in enumerate(keys):
        inside = np.flatnonzero(units == key)
        if len(inside):
            o, z = max(inside[0] - 1, 0), inside[-1]
            compared[row], bench[row] = (pe[z] / pe[o] - 1) * 100, (pb[z] / pb[o] - 1) * 100
    return {"compared_pct": compared, "benchmark_pct": bench, "excess_pct": compared - bench}


def _unit(index, monthly):
    """Each timestamp's calendar unit as one integer: its year, or year * 100 + month."""
    return np.asarray(index.year * 100 + index.month if monthly else index.year, dtype=np.int64)


def _labels(keys, monthly):
    import pandas as pd
    if monthly:
        return pd.MultiIndex.from_arrays([keys // 100, keys % 100], names=["year", "month"])
    return pd.Index(keys, name="year")


def _bounds(key, monthly):
    """The first instant of the unit ``key`` and of the next one."""
    import pandas as pd
    y, m = (key // 100, key % 100) if monthly else (key, 1)
    start = pd.Timestamp(year=int(y), month=int(m), day=1)
    return start, start + (pd.DateOffset(months=1) if monthly else pd.DateOffset(years=1))
