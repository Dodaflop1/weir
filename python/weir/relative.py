"""Results against a benchmark (design 0025, phase 1).

``stats(benchmark=, rf=)`` adds beta, alpha, correlation, the tracking error,
the information ratio, capture and the benchmark's own numbers to a result's
``stats()``; ``by_year`` and ``by_month`` cut the result into calendar rows.
All of it is post-processing of ``res.equity``, on ``stats()``'s period grid.

**Alignment (§3.1).** The strategy is sampled *as of* each benchmark print: its
last value at or before the print, never a later one. Both series are then
resampled to ``freq`` with ``.last()``, and the periods where both have a value
are compared. A period with no benchmark print is merged into the next one
(W0941); a stretch of the strategy the benchmark doesn't cover is dropped
(W0940). Timestamps are taken as given: a series stamped at the bar's open
and one stamped at its close are a bar apart, and Weir can't tell.

**Ruin.** A ruined strategy counts up to its ruin, with -100% there, as in
``stats()``. A benchmark at or below zero is refused.
"""

from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np

Z = 1.96   # the two-sided 95% quantile stats() uses for every interval


class Returns:
    """A benchmark given as per-period returns (0.01 for 1%), compounded into
    a value from 1. Leading NaNs (``pct_change``'s first row) are the start,
    at 1; a NaN later, or a return at or below -1, is refused. ``name``
    defaults to the series' name."""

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
        self.returns = r
        self.name = series.name if name is None else name

    def values(self):
        """The compounded value: 1 before the first return, times (1 + r) at each one."""
        return (1.0 + self.returns.fillna(0.0)).cumprod()

    def __repr__(self) -> str:
        return f"<weir Returns {self.name!r}: {len(self.returns)} periods>"


class Tables:
    """``by_year`` and ``by_month`` for ``Result``, ``PanelResult`` and ``PortfolioResult``, which give
    ``equity``, ``trades`` (with ``exit_time``), ``capital`` and ``stats()``. Being one also makes a result a
    valid benchmark (D1)."""

    def by_year(self, benchmark=None, periods=252, freq="B"):
        """One row per calendar year (in the equity's time zone), on ``stats()``'s grid: ``return_pct`` (the
        year's last equity over the previous year's, over ``capital`` for the first year), ``sharpe`` with its
        interval, ``max_drawdown_pct`` within the year (from its opening value), ``trades`` closed in the
        year, ``periods``, and ``partial`` (the sample starts or ends inside the year). With ``benchmark=``,
        ``compared_pct`` and ``benchmark_pct``, both over the periods the two share, and ``excess_pct``, their
        difference. A ruined account's rows stop at the ruin's year, which shows -100%. Design 0025, D8."""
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


def _counted(equity, ruined):
    """The equity that counts (LUC-69): all of it, or up to ``stats()``'s ``ruined`` bar, which counts as 0."""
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


def _when(t) -> str:
    import pandas as pd
    if isinstance(t, pd.Timestamp) and t == t.normalize():
        return t.strftime("%Y-%m-%d")
    return str(t)


def _align(equity, ruined, b, freq):
    """§3.1: the strategy and the benchmark on their common periods P, as a DataFrame indexed by P's labels with
    ``e``, ``b`` and ``at`` (the instant of the benchmark's print that closes each period). Warns W0940 and
    W0941."""
    import pandas as pd
    e = _counted(equity, ruined).dropna()
    dated = isinstance(e.index, pd.DatetimeIndex)
    if dated != isinstance(b.index, pd.DatetimeIndex):
        raise TypeError("the strategy's equity and the benchmark must both have a DatetimeIndex, or neither")
    if dated:
        b = _zoned(b, e.index.tz, "the benchmark")
    grid = _grid(e, freq)
    at = pd.Series(b.index, index=b.index)
    # labels match against all of the equity's, though those after a ruin or with no value have nothing to pair
    source = e if dated else e.reindex(equity.index)
    pair = pd.DataFrame({"e": _asof(source, b.index, "the benchmark"), "b": b.to_numpy(), "at": at}, index=b.index)
    if dated and freq:
        pair = pair.resample(freq).last()
    pair = pair[pair["e"].notna() & pair["b"].notna()]
    # P ends at the strategy's last period: a later print would compare the benchmark with a strategy that no
    # longer moves. A ruin counts at the first print at or after it, which may fall in the period after.
    zero = np.flatnonzero(pair["e"].to_numpy() <= 0.0)
    if len(zero):
        pair = pair.iloc[:zero[0] + 1]
    elif len(grid):
        pair = pair[pair.index <= grid.index[-1]]
    if not len(pair):
        raise ValueError(f"the strategy and the benchmark have no period in common (the strategy runs "
                         f"{_span(grid)}, the benchmark {_span(b)})")
    # the strategy's periods before the one P starts from (the strategy's value at P's first print), and after P
    first = grid.index[max(grid.index.searchsorted(pair.index[0], side="right") - 1, 0)]
    before, after = grid[grid.index < first], grid[grid.index > pair.index[-1]]
    if len(before) or len(after):
        cut = [f"{_span(s)} ({len(s):,} period{'s' * (len(s) != 1)})" for s in (before, after) if len(s)]
        _warn(f"W0940: the benchmark covers {_span(b)}; the strategy's {' and '.join(cut)} "
              f"{'is' if len(cut) == 1 else 'are'} not compared")
    inside = len(grid) - len(before) - len(after)
    if inside > len(pair):
        _warn(f"W0941: the benchmark has no print in {inside - len(pair):,} of {inside:,} periods (another "
              f"calendar?); each was merged into the next print, so the relative statistics use {len(pair):,} "
              "periods")
    return pair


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
    rates taken as of the benchmark print that closes each period."""
    import pandas as pd
    if not isinstance(rf, pd.Series):
        return np.full(len(pair) - 1, float(rf) / periods)
    at = pd.DatetimeIndex(pair["at"]) if isinstance(pair.index, pd.DatetimeIndex) else pair.index
    rates = _asof(rf.astype(float).dropna(), at, "rf")[1:]
    if np.isnan(rates).any():
        raise ValueError(f"rf has no rate at or before {at[1 + np.flatnonzero(np.isnan(rates))[0]]}")
    return rates / periods


def measures(rp, rb, f, periods) -> dict:
    """§3.2 on per-period returns ``rp`` (the strategy) and ``rb`` (the benchmark), with per-period risk-free
    rates ``f``: beta and alpha (OLS on excess returns) with their intervals, correlation, the active return,
    the tracking error, the information ratio with Lo's interval, and capture."""
    n = len(rp)
    nan = math.nan
    if n == 0:
        return dict.fromkeys(("beta", "beta_lo", "beta_hi", "alpha_pct", "alpha_pct_lo", "alpha_pct_hi",
                             "correlation", "active_return_pct", "tracking_error_pct", "information_ratio",
                             "information_ratio_lo", "information_ratio_hi", "up_capture_pct",
                             "down_capture_pct"), nan)
    x, y = rb - f, rp - f
    mx, my = x.sum() / n, y.sum() / n
    dx, dy = x - mx, y - my
    sxx, sxy, syy = dx @ dx, dx @ dy, dy @ dy
    beta = sxy / sxx if sxx > 0 else nan
    alpha = my - beta * mx
    se_b = se_a = nan
    if n >= 3 and sxx > 0:
        resid = y - alpha - beta * x
        s = math.sqrt(resid @ resid / (n - 2))
        se_b, se_a = s / math.sqrt(sxx), s * math.sqrt(1.0 / n + mx * mx / sxx)
    a = rp - rb
    ma = a.sum() / n
    sa = math.sqrt(((a - ma) @ (a - ma)) / (n - 1)) if n > 1 else nan
    ir = ma / sa if sa > 0 else nan
    se_ir = math.sqrt((1 + 0.5 * ir * ir) / n) if n >= 3 else nan
    year, root = periods * 100.0, math.sqrt(periods)
    return {
        "beta": float(beta), "beta_lo": float(beta - Z * se_b), "beta_hi": float(beta + Z * se_b),
        "alpha_pct": float(alpha * year), "alpha_pct_lo": float((alpha - Z * se_a) * year),
        "alpha_pct_hi": float((alpha + Z * se_a) * year),
        "correlation": float(sxy / math.sqrt(sxx * syy)) if sxx > 0 and syy > 0 else nan,
        "active_return_pct": float(ma * year), "tracking_error_pct": float(sa * root * 100.0),
        "information_ratio": float(ir * root), "information_ratio_lo": float((ir - Z * se_ir) * root),
        "information_ratio_hi": float((ir + Z * se_ir) * root),
        "up_capture_pct": _capture(rp, rb, rb > 0), "down_capture_pct": _capture(rp, rb, rb < 0),
    }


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
def _calendar(res, monthly, benchmark, periods, freq):
    import pandas as pd
    ruined = res.stats(periods=periods, freq=freq)["ruined"]
    e = _counted(res.equity, ruined)
    if not isinstance(e.index, pd.DatetimeIndex):
        raise TypeError(f"by_{'month' if monthly else 'year'}() needs equity indexed by timestamps")
    grid = _grid(e, freq)
    keys = _unit(grid.index, monthly)
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if len(keys) else np.array([], dtype=int)
    ends = np.r_[starts[1:], len(keys)]
    v = grid.to_numpy()
    exits = pd.DatetimeIndex(res.trades["exit_time"]) if len(res.trades) else pd.DatetimeIndex([], tz=e.index.tz)
    if ruined is not None:
        exits = exits[exits <= ruined]
    exit_keys = _unit(exits, monthly)
    rows = []
    for i, j in zip(starts, ends):
        open_ = v[i - 1] if i else res.capital
        path = np.r_[open_, v[i:j]]
        r = path[1:] / path[:-1] - 1.0
        sd = r.std(ddof=1) if len(r) > 1 else 0.0
        sr = r.mean() / sd if sd > 0 else math.nan
        se = math.sqrt((1 + 0.5 * sr ** 2) / max(1, len(r)))
        root = math.sqrt(periods)
        rows.append({
            "return_pct": float((path[-1] / open_ - 1) * 100),
            "sharpe": float(sr * root), "sharpe_lo": float((sr - Z * se) * root),
            "sharpe_hi": float((sr + Z * se) * root),
            "max_drawdown_pct": float((path / np.maximum.accumulate(path) - 1).min() * 100),
            "trades": int((exit_keys == keys[i]).sum()), "periods": int(j - i),
            "partial": bool((i == 0 and _starts_inside(grid.index[0], keys[i], monthly, freq))
                            or (j == len(keys) and _ends_inside(grid.index[-1], keys[i], monthly, freq))),
        })
    index = _labels(keys[starts], monthly)
    table = pd.DataFrame(rows, index=index, columns=["return_pct", "sharpe", "sharpe_lo", "sharpe_hi",
                                                     "max_drawdown_pct", "trades", "periods", "partial"])
    if benchmark is None:
        return table
    b, _ = _benchmark(benchmark)
    pair = _align(res.equity, ruined, b, freq)
    pk = _unit(pair.index, monthly)
    pe, pb = pair["e"].to_numpy(), pair["b"].to_numpy()
    compared, bench = np.full(len(table), np.nan), np.full(len(table), np.nan)
    for row, key in enumerate(keys[starts]):
        inside = np.flatnonzero(pk == key)
        if not len(inside):
            continue
        o, z = max(inside[0] - 1, 0), inside[-1]
        compared[row], bench[row] = (pe[z] / pe[o] - 1) * 100, (pb[z] / pb[o] - 1) * 100
    return table.assign(compared_pct=compared, benchmark_pct=bench, excess_pct=compared - bench)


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


def _periods_of(key, monthly, tz, freq):
    import pandas as pd
    start, end = _bounds(key, monthly, tz)
    return pd.date_range(start, end - pd.Timedelta(1, "ns"), freq=freq)


def _starts_inside(first, key, monthly, freq) -> bool:
    """The sample's first period comes after the unit's first one (any bar after its start, without ``freq``)."""
    if not freq:
        return first > _bounds(key, monthly, first.tz)[0]
    own = _periods_of(key, monthly, first.tz, freq)
    return bool(len(own)) and first > own[0]


def _ends_inside(last, key, monthly, freq) -> bool:
    """The sample's last period comes before the unit's last one (always, without ``freq``: a bar can't tell)."""
    if not freq:
        return True
    own = _periods_of(key, monthly, last.tz, freq)
    return bool(len(own)) and last < own[-1]
