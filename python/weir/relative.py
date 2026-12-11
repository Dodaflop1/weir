"""Results against a benchmark (design 0025, phase 1).

``stats(benchmark=, rf=)`` adds beta, alpha, correlation, the tracking error,
the information ratio, capture and the benchmark's own numbers to a result's
``stats()``; ``by_year`` and ``by_month`` cut the result into calendar rows.
All of it is post-processing of ``res.equity``, on ``stats()``'s period grid.

**Alignment (§3.1).** The strategy is sampled *as of* each benchmark print: its
last value at or before the print, never a later one. Both series are then
resampled to ``freq`` with ``.last()``, and the periods where both have a print
of their own are compared. A period only one side has is merged into the next
common one (W0941 when the benchmark lacks it, W0942 when the strategy does);
a stretch of the strategy the benchmark doesn't cover is dropped (W0940).
Timestamps are taken as given: a series stamped at the bar's open and one
stamped at its close are a bar apart, and Weir can't tell (W0943 flags the
commonest case, daily closes stamped at midnight).

**Ruin.** A ruined strategy counts up to its ruin, with -100% there, as in
``stats()``. A benchmark at or below zero is refused.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np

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
    v = v.astype(float).dropna()
    if not (v.index.is_unique and v.index.is_monotonic_increasing):
        raise ValueError("the benchmark's index must be increasing, with no repeated label")
    low = np.flatnonzero(v.to_numpy() <= 0.0)
    if len(low):
        k = low[0]
        hint = (" If these are returns, wrap them: weir.Returns(series)." if type(b) is pd.Series else "")
        raise ValueError(f"the benchmark is {v.iloc[k]:g} at {v.index[k]}: a benchmark must stay above zero (it is "
                         f"something to hold).{hint}")
    return v, name


def _ruined(equity):
    """LUC-69's ruin, as ``stats()`` finds it: the label of the first bar at or below zero, or None."""
    import pandas as pd
    eq = pd.Series(equity).astype(float)
    low = np.flatnonzero(eq.to_numpy() <= 0.0)
    return eq.index[low[0]] if len(low) else None


def _counted(equity, ruined):
    """The equity that counts (LUC-69): all of it, or up to the ``ruined`` bar, which counts as 0."""
    import pandas as pd
    eq = pd.Series(equity).astype(float)
    if ruined is None:
        return eq
    k = int(np.flatnonzero(eq.index == ruined)[0])
    live = eq.iloc[:k + 1].copy()
    live.iloc[k] = 0.0
    return live


def _grid(e, freq):
    """``stats()``'s periods: ``e`` resampled to ``freq`` with ``.last()`` (with a DatetimeIndex), forward-filled."""
    import pandas as pd
    if isinstance(e.index, pd.DatetimeIndex) and freq:
        e = e.resample(freq).last()
    return e.ffill().dropna()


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


def _candidates(equity, e, b, freq):
    """Every benchmark period, as a DataFrame with ``e`` (the strategy as of the period's last print), ``b``,
    ``at`` (that print's instant) and ``own`` (the strategy has a bar of its own in the period, at or before the
    print), and the strategy's own periods (those with a bar)."""
    import pandas as pd
    at = pd.Series(b.index, index=b.index)
    if not isinstance(e.index, pd.DatetimeIndex):
        # labels match against all of the equity's; a ruin's 0 carries to the labels after it
        full = e.reindex(equity.index)
        values = _asof(full.ffill(), b.index, "the benchmark")
        own = full.reindex(b.index).notna().to_numpy()
        return pd.DataFrame({"e": values, "b": b.to_numpy(), "at": at, "own": own}, index=b.index), e.dropna()
    pos = e.index.searchsorted(b.index, side="right") - 1
    values = np.where(pos >= 0, e.to_numpy()[np.maximum(pos, 0)], np.nan)
    if not freq:   # each print is a period: the strategy has its own bar since the previous print
        own = (pos >= 0) & (pos > np.r_[-1, pos[:-1]])
        return pd.DataFrame({"e": values, "b": b.to_numpy(), "at": at, "own": own}, index=b.index), e
    pair = pd.DataFrame({"e": values, "b": b.to_numpy(), "at": at}, index=b.index).resample(freq).last()
    first_bar = pd.Series(e.index, index=e.index).resample(freq).first().reindex(pair.index)
    pair["own"] = (first_bar.notna() & (first_bar <= pair["at"])).to_numpy()
    return pair, e.resample(freq).last().dropna()


def _align(equity, ruined, b, freq):
    """§3.1: the strategy and the benchmark on their common periods P, as a DataFrame indexed by P's labels with
    ``e``, ``b`` and ``at`` (the instant of the benchmark's print that closes each period). Warns W0940 to
    W0943."""
    import pandas as pd
    e = _counted(equity, ruined)
    dated = isinstance(e.index, pd.DatetimeIndex)
    if dated != isinstance(b.index, pd.DatetimeIndex):
        raise TypeError("the strategy's equity and the benchmark must both have a DatetimeIndex, or neither")
    if dated:
        b = _zoned(b, e.index.tz, "the benchmark")
        e = e.dropna()
    pair, real = _candidates(equity, e, b, freq)
    pair = pair[pair["e"].notna() & pair["b"].notna()]
    # P ends at the strategy's last period: a later print would compare the benchmark with a strategy that no
    # longer moves. A ruin counts at the first print at or after it, which may fall in the period after.
    zero = np.flatnonzero(pair["e"].to_numpy() <= 0.0)
    if len(zero):
        pair = pair.iloc[:zero[0] + 1].copy()
        pair.iloc[-1, pair.columns.get_loc("own")] = True
    elif len(real):
        pair = pair[pair.index <= real.index[-1]]
    lacking = int((~pair["own"]).sum())
    pair = pair[pair["own"]].drop(columns="own")
    if not len(pair):
        raise ValueError(f"the strategy and the benchmark have no period in common (the strategy runs "
                         f"{_span(real)}, the benchmark {_span(b)})")
    _report(real, pair, b, lacking, dated and not freq)
    if dated and (b.index == b.index.normalize()).all() and (e.index != e.index.normalize()).any():
        _warn("W0943: every benchmark print is stamped at midnight, and the strategy has bars later in the day: "
              "daily closes stamped with their date are compared with the strategy's value at the start of that "
              "day. Stamp the benchmark at the time it was taken (its close)")
    return pair


def _report(real, pair, b, lacking, by_print):
    """W0940 (the strategy's periods outside the benchmark's), W0941 (the strategy's periods with no benchmark
    print) and W0942 (benchmark periods with no bar of the strategy's own)."""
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
        _warn(f"W0941: the benchmark has no print in {inside - common:,} of the strategy's {inside:,} periods "
              f"(another calendar?); each was merged into the next print, so the relative statistics use "
              f"{len(pair):,} periods")
    if lacking:
        _warn(f"W0942: the strategy has no bar of its own in {lacking:,} of the benchmark's {lacking + len(pair):,} "
              f"periods (another calendar, or gaps in its data?); each was merged into the next period where both "
              f"have one, so the relative statistics use {len(pair):,} periods")


def _when(t) -> str:
    import pandas as pd
    if isinstance(t, pd.Timestamp) and t == t.normalize():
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
    benchmark."""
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
    e, bv = pair["e"].to_numpy(), pair["b"].to_numpy()
    rp, rb = e[1:] / e[:-1] - 1.0, bv[1:] / bv[:-1] - 1.0
    from .research import stats
    own = stats(pd.Series(bv, index=pair.index), [], bv[0], periods=periods, freq=None)
    first, last = (int(x) if isinstance(x, np.integer) else x for x in (pair.index[0], pair.index[-1]))
    return {**base, **measures(rp, rb, _per_period(rf, pair, periods), periods),
            "benchmark_sharpe": own["sharpe"], "benchmark_sharpe_lo": own["sharpe_lo"],
            "benchmark_sharpe_hi": own["sharpe_hi"], "benchmark_return_pct": own["return_pct"],
            "benchmark_max_drawdown_pct": own["max_drawdown_pct"],
            "benchmark_periods": len(rp), "benchmark_first": first, "benchmark_last": last, "benchmark_name": name}


def _per_period(rf, pair, periods):
    """D7: the risk-free rate of each return, per period: an annual rate over ``periods``, or a series of annual
    rates taken as of the print that opens each period (the rate known when the period starts)."""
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
    rates ``f``: beta and alpha (OLS on excess returns) with their intervals, correlation, the active return,
    the tracking error, the information ratio with Lo's interval, and capture. All NaN below 3 returns. A
    spread smaller than ``FLAT`` times the returns' size counts as none (NaN ratios, a tracking error of 0)."""
    n = len(rp)
    if n < 3:
        return dict.fromkeys(MEASURES, math.nan)
    nan = math.nan
    floor = (FLAT * math.sqrt((rp @ rp + rb @ rb) / (2 * n))) ** 2 * n   # a sum of squares below this is rounding
    x, y = rb - f, rp - f
    mx, my = x.sum() / n, y.sum() / n
    dx, dy = x - mx, y - my
    sxx, sxy, syy = (v if v > floor else 0.0 for v in (dx @ dx, dx @ dy, dy @ dy))
    beta = sxy / sxx if sxx else nan
    alpha = my - beta * mx
    se_b = se_a = nan
    if sxx:
        resid = y - alpha - beta * x
        s = math.sqrt(resid @ resid / (n - 2))
        se_b, se_a = s / math.sqrt(sxx), s * math.sqrt(1.0 / n + mx * mx / sxx)
    a = rp - rb
    ma = a.sum() / n
    ssa = (a - ma) @ (a - ma)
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
    ruined = _ruined(res.equity)
    e = _counted(res.equity, ruined).dropna()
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
    from .research import stats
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
    """§3.3: the first row is partial when the sample's first bar comes later in its unit than the sample's
    widest gap between bars, the last when its last bar comes earlier than that before the unit's end. Gaps the
    data always has (weekends, holidays) don't make a row partial; a sample of one bar is partial."""
    out = [False] * len(keys)
    if not len(keys):
        return out
    gap = (index[1:] - index[:-1]).max() if len(index) > 1 else None
    out[0] = gap is None or index[0] - _bounds(keys[0], monthly, index.tz)[0] >= gap
    out[-1] = out[-1] or gap is None or _bounds(keys[-1], monthly, index.tz)[1] - index[-1] > gap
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


def _bounds(key, monthly, tz):
    """The first instant of the unit ``key`` and of the next one."""
    import pandas as pd
    y, m = (key // 100, key % 100) if monthly else (key, 1)
    start = pd.Timestamp(year=int(y), month=int(m), day=1, tz=tz)
    return start, start + (pd.DateOffset(months=1) if monthly else pd.DateOffset(years=1))
